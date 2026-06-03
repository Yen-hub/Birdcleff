#!/usr/bin/env python3
"""Build pseudo manifest from teacher-vs-reference disagreement on the full train grid.

Used when external teachers fail the grouped OOF gate but an in-stack branch
(e.g. ProtoSSM) beats the rank anchor / SED reference on hard taxa.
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

HARD_LABELS = ["undtin1", "magant1", "517063", "1491113", "1595929", "25073"]


def load_cache_join(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    return df[["filename", "cache_file"]].drop_duplicates().rename(columns={"cache_file": "file_cache_file"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--teacher", required=True, type=Path, help="Higher-confidence branch (e.g. ProtoSSM full grid)")
    parser.add_argument("--reference", required=True, type=Path, help="Reference branch to beat (e.g. SED or rank anchor)")
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--file-meta", default=Path("data/external/tucker_waveform_cache_meta/soundscape_file_meta.csv"), type=Path)
    parser.add_argument("--min-delta", default=0.02, type=float, help="Min teacher_prob - reference_prob")
    parser.add_argument("--min-teacher-prob", default=0.25, type=float)
    parser.add_argument("--min-teacher-rank", default=0.85, type=float)
    parser.add_argument("--hard-label-only", action="store_true", help="Only emit disagreement on hard taxa")
    parser.add_argument("--hard-min-delta", default=0.005, type=float, help="Lower delta threshold for hard taxa")
    parser.add_argument("--top-k", default=80, type=int)
    parser.add_argument("--rule-name", default="proto_vs_sed_disagreement_v1", type=str)
    parser.add_argument("--out", default=Path("reports/pseudo_sed/iterative_disagreement_manifest.csv"), type=Path)
    parser.add_argument("--n-folds", default=5, type=int)
    args = parser.parse_args()

    label_cols = load_label_cols(args.sample)
    teacher = load_branch(args.teacher, label_cols)
    reference = load_branch(args.reference, label_cols)
    truth = load_truth(args.sample, args.labels)
    cache_join = load_cache_join(args.file_meta)

    common = teacher.index.intersection(reference.index)
    teacher_rank = teacher.loc[common].rank(axis=0, method="average", pct=True).astype(np.float32)
    delta = (teacher.loc[common] - reference.loc[common]).astype(np.float32)

    rows: list[dict[str, object]] = []
    for row_id in common:
        t_row = teacher.loc[row_id]
        r_row = reference.loc[row_id]
        d_row = delta.loc[row_id]
        rank_row = teacher_rank.loc[row_id]
        meta = parse_row_id(row_id)
        fold = assign_soundscape_fold(row_id, args.n_folds)
        is_true = int(row_id in truth.index)

        candidates: list[tuple[str, float, float, float]] = []
        for label in label_cols:
            t_prob = float(t_row[label])
            r_prob = float(r_row[label])
            d_prob = float(d_row[label])
            rank_val = float(rank_row[label])
            min_d = args.hard_min_delta if label in HARD_LABELS else args.min_delta
            if args.hard_label_only and label not in HARD_LABELS:
                continue
            if d_prob < min_d:
                continue
            if t_prob < args.min_teacher_prob:
                continue
            if rank_val < args.min_teacher_rank:
                continue
            candidates.append((label, t_prob, r_prob, rank_val))

        candidates.sort(key=lambda x: x[3], reverse=True)
        for label, t_prob, r_prob, rank_val in candidates[: args.top_k]:
            rows.append(
                {
                    **meta,
                    "label": label,
                    "teacher_prob": t_prob,
                    "teacher_rank": rank_val,
                    "reference_prob": r_prob,
                    "delta_prob": t_prob - r_prob,
                    "sed_target": t_prob,
                    "pseudo_rule": args.rule_name,
                    "is_true": is_true,
                    "fold": fold,
                }
            )

    out_df = pd.DataFrame(rows)
    if len(out_df):
        out_df["start_sec"] = (out_df["end_sec"].astype(int) - 5).clip(lower=0)
        out_df = out_df.merge(cache_join, on="filename", how="inner")
        out_df["cache_file"] = out_df["file_cache_file"]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)

    hard_rows = out_df[out_df["label"].isin(HARD_LABELS)] if len(out_df) else out_df
    summary = {
        "rows": int(len(out_df)),
        "windows": int(out_df["row_id"].nunique()) if len(out_df) else 0,
        "labels": int(out_df["label"].nunique()) if len(out_df) else 0,
        "hard_rows": int(len(hard_rows)),
        "hard_windows": int(hard_rows["row_id"].nunique()) if len(hard_rows) else 0,
        "true_rows": int(out_df["is_true"].sum()) if len(out_df) else 0,
        "teacher_path": str(args.teacher),
        "reference_path": str(args.reference),
        "rule_name": args.rule_name,
        "out": str(args.out),
    }
    (args.out.parent / f"{args.out.stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
