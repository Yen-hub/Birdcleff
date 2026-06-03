#!/usr/bin/env python3
"""Build high-confidence pseudo labels from a non-anchor teacher (+ optional SED branch).

Supports full train-grid expansion when predictions cover ~11k windows and joins
Tucker file-level waveform cache metadata for trainable coverage.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pseudo_sed_common import (
    assign_soundscape_fold,
    load_branch,
    load_label_cols,
    load_truth,
    parse_row_id,
)


def load_cache_join(path: Path, source: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if source == "window":
        return df[["filename", "start_sec", "cache_file"]].drop_duplicates()
    if source == "file":
        return df[["filename", "cache_file"]].drop_duplicates().rename(columns={"cache_file": "file_cache_file"})
    raise ValueError(f"unknown cache source {source}")


def fit_label_calibration(
    teacher: pd.DataFrame,
    truth: pd.DataFrame,
    label_cols: list[str],
    *,
    min_pos: int = 3,
) -> dict[str, tuple[float, float]]:
    """Simple per-label affine calibration on labeled rows: p' = clip(a*p + b, 0, 1)."""
    common = teacher.index.intersection(truth.index)
    cal: dict[str, tuple[float, float]] = {}
    for label in label_cols:
        y = truth.loc[common, label].to_numpy(dtype=np.float64)
        if int(y.sum()) < min_pos:
            continue
        x = teacher.loc[common, label].to_numpy(dtype=np.float64)
        if x.std() < 1e-6:
            continue
        a, b = np.polyfit(x, y, 1)
        cal[label] = (float(a), float(b))
    return cal


def apply_calibration(probs: pd.DataFrame, cal: dict[str, tuple[float, float]]) -> pd.DataFrame:
    out = probs.copy()
    for label, (a, b) in cal.items():
        if label in out.columns:
            out[label] = (a * out[label] + b).clip(0.0, 1.0)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Non-anchor teacher prediction CSV")
    parser.add_argument("--sed", type=Path, default=None, help="Optional SED branch for soft targets")
    parser.add_argument("--proto", type=Path, default=None, help="Optional anchor proto branch (for sed_target fallback)")
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--teacher-weight", default=1.0, type=float)
    parser.add_argument("--sed-weight", default=0.0, type=float)
    parser.add_argument("--min-teacher-prob", default=0.35, type=float)
    parser.add_argument("--min-teacher-rank", default=0.90, type=float)
    parser.add_argument("--min-sed-prob", default=0.0, type=float)
    parser.add_argument("--top-k", default=120, type=int)
    parser.add_argument("--calibrate-on-truth", action="store_true")
    parser.add_argument("--cache-meta", type=Path, default=None)
    parser.add_argument("--file-meta", type=Path, default=None)
    parser.add_argument("--cache-source", choices=["none", "window", "file"], default="file")
    parser.add_argument("--rule-name", default="teacher_highconf_v1", type=str)
    parser.add_argument("--out", default=Path("reports/pseudo_sed/iterative_pseudo_manifest.csv"), type=Path)
    parser.add_argument("--n-folds", default=5, type=int)
    args = parser.parse_args()

    label_cols = load_label_cols(args.sample)
    teacher = load_branch(args.teacher, label_cols)
    sed = load_branch(args.sed, label_cols) if args.sed else None
    proto = load_branch(args.proto, label_cols) if args.proto else None
    truth = load_truth(args.sample, args.labels)

    teacher_probs = teacher
    if args.calibrate_on_truth:
        cal = fit_label_calibration(teacher, truth, label_cols)
        teacher_probs = apply_calibration(teacher, cal)
    else:
        cal = {}

    if sed is not None and args.sed_weight > 0:
        common_rank = teacher_probs.index.intersection(sed.index)
        teacher_rank = teacher_probs.loc[common_rank].rank(axis=0, method="average", pct=True).astype(np.float32)
        sed_rank = sed.loc[common_rank].rank(axis=0, method="average", pct=True).astype(np.float32)
        w_t = float(args.teacher_weight)
        w_s = float(args.sed_weight)
        selection_rank = (w_t * teacher_rank + w_s * sed_rank).clip(0.0, 1.0)
    else:
        selection_rank = teacher_probs.rank(axis=0, method="average", pct=True).astype(np.float32)

    common = selection_rank.index
    if sed is not None:
        common = common.intersection(sed.index)
    if proto is not None:
        common = common.intersection(proto.index)

    cache_join = None
    if args.cache_source != "none":
        cache_path = args.cache_meta if args.cache_source == "window" else args.file_meta
        if cache_path is None:
            raise ValueError(f"--cache-source={args.cache_source} requires matching meta path")
        cache_join = load_cache_join(cache_path, args.cache_source)

    rows: list[dict[str, object]] = []
    for row_id in common:
        rank_row = selection_rank.loc[row_id]
        teacher_row = teacher_probs.loc[row_id]
        sed_row = sed.loc[row_id] if sed is not None else None
        proto_row = proto.loc[row_id] if proto is not None else None
        order = rank_row.sort_values(ascending=False)
        meta = parse_row_id(row_id)
        fold = assign_soundscape_fold(row_id, args.n_folds)
        is_true = int(row_id in truth.index)
        picked = 0
        for label, rank_val in order.items():
            if picked >= args.top_k:
                break
            if rank_val < args.min_teacher_rank:
                break
            t_prob = float(teacher_row[label])
            if t_prob < args.min_teacher_prob:
                continue
            if sed_row is not None:
                s_prob = float(sed_row[label])
                if s_prob < args.min_sed_prob:
                    continue
                sed_target = float(s_prob)
            elif proto_row is not None:
                sed_target = float(proto_row[label] if label in proto_row.index else 0.0)
            else:
                sed_target = t_prob
            rows.append(
                {
                    **meta,
                    "label": label,
                    "teacher_prob": t_prob,
                    "teacher_rank": float(rank_val),
                    "sed_prob": float(sed_row[label]) if sed_row is not None else np.nan,
                    "sed_target": sed_target,
                    "pseudo_rule": args.rule_name,
                    "is_true": is_true,
                    "fold": fold,
                }
            )
            picked += 1

    out_df = pd.DataFrame(rows)
    if cache_join is not None and len(out_df):
        out_df["start_sec"] = (out_df["end_sec"].astype(int) - 5).clip(lower=0)
        if args.cache_source == "window":
            out_df = out_df.merge(cache_join, on=["filename", "start_sec"], how="inner")
        else:
            out_df = out_df.merge(cache_join, on="filename", how="inner")
            out_df["cache_file"] = out_df["file_cache_file"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    summary = {
        "rows": int(len(out_df)),
        "windows": int(out_df["row_id"].nunique()) if len(out_df) else 0,
        "labels": int(out_df["label"].nunique()) if len(out_df) else 0,
        "true_rows": int(out_df["is_true"].sum()) if len(out_df) else 0,
        "cache_source": args.cache_source,
        "calibrated_labels": len(cal),
        "teacher_path": str(args.teacher),
        "out": str(args.out),
    }
    (args.out.parent / f"{args.out.stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
