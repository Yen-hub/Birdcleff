#!/usr/bin/env python3
"""Tune PCEN sidecar rank-blend gates on labeled train soundscape windows."""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from validate_soundscape_predictions import (
    auc_score,
    build_truth,
    cmap_score,
    row_metadata,
    slice_scores,
)


def load_prediction(path: Path, label_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "row_id" not in df.columns:
        raise ValueError(f"{path}: missing row_id")
    df["row_id"] = df["row_id"].astype(str)
    if df["row_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate row_id")
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing label columns {missing[:5]}")
    out = df.set_index("row_id")[label_cols]
    values = out.to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite values")
    return out


def rank_cols(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=0, method="average", pct=True).astype(np.float32)


def topk_mask(values: np.ndarray, k: int) -> np.ndarray:
    if k <= 0 or k >= values.shape[1]:
        return np.ones_like(values, dtype=bool)
    idx = np.argpartition(values, -k, axis=1)[:, -k:]
    mask = np.zeros_like(values, dtype=bool)
    rows = np.arange(values.shape[0])[:, None]
    mask[rows, idx] = True
    return mask


def topk_overlap(a: np.ndarray, b: np.ndarray, k: int) -> float:
    if k <= 0:
        return 1.0
    k = min(k, a.shape[1])
    ia = np.argpartition(a, -k, axis=1)[:, -k:]
    ib = np.argpartition(b, -k, axis=1)[:, -k:]
    return float(np.mean([len(set(x).intersection(set(y))) / k for x, y in zip(ia, ib)]))


def blend_rank_sidecar(
    anchor: pd.DataFrame,
    sidecar: pd.DataFrame,
    *,
    weight_cap: float,
    anchor_topk: int,
    side_topk: int,
    tau: float,
    d_budget: float,
    max_active_fraction: float,
    min_top3_overlap: float,
    min_top10_overlap: float,
) -> tuple[pd.DataFrame | None, dict[str, float | int | bool]]:
    a_rank = rank_cols(anchor).to_numpy(np.float32)
    s_rank = rank_cols(sidecar).to_numpy(np.float32)
    mask = topk_mask(a_rank, anchor_topk) | (topk_mask(s_rank, side_topk) & (a_rank >= float(tau)))
    e = float(np.mean(mask * np.abs(s_rank - a_rank)))
    w_budget = 0.0 if e <= 1e-12 else float(d_budget) / e
    weight = min(float(weight_cap), w_budget)

    blended = a_rank.copy()
    if mask.any() and weight > 0:
        blended[mask] = a_rank[mask] + weight * (s_rank[mask] - a_rank[mask])

    d = float(np.mean(np.abs(blended - a_rank)))
    active = float(mask.mean())
    top3 = topk_overlap(a_rank, blended, 3)
    top10 = topk_overlap(a_rank, blended, 10)
    ok = d > 0 and active <= max_active_fraction and top3 >= min_top3_overlap and top10 >= min_top10_overlap
    info = {
        "weight_cap": float(weight_cap),
        "effective_weight": float(weight),
        "anchor_topk": int(anchor_topk),
        "side_topk": int(side_topk),
        "tau": float(tau),
        "d_budget": float(d_budget),
        "E": e,
        "D": d,
        "active_fraction": active,
        "top3_overlap": top3,
        "top10_overlap": top10,
        "ok": bool(ok),
    }
    if not ok:
        return None, info
    out = pd.DataFrame(blended, index=anchor.index, columns=anchor.columns)
    out.index.name = "row_id"
    return out, info


def parse_floats(value: str) -> list[float]:
    return [float(x) for x in value.split(",") if x.strip()]


def parse_ints(value: str) -> list[int]:
    return [int(x) for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--taxonomy", default=Path("data/raw/taxonomy.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("reports/pcen_sidecar_oof"), type=Path)
    parser.add_argument("--weight-caps", default="0.01,0.02,0.03,0.04,0.055")
    parser.add_argument("--anchor-topks", default="20,35,50,80")
    parser.add_argument("--side-topks", default="12,20,35,50")
    parser.add_argument("--taus", default="0.20,0.35,0.50,0.65")
    parser.add_argument("--d-budgets", default="0.002,0.004,0.006,0.008,0.010")
    parser.add_argument("--max-active-fraction", default=0.45, type=float)
    parser.add_argument("--min-top3-overlap", default=0.97, type=float)
    parser.add_argument("--min-top10-overlap", default=0.94, type=float)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    truth = build_truth(args.labels, label_cols)
    taxonomy = pd.read_csv(args.taxonomy)
    meta = row_metadata(pd.Series(truth.index))

    anchor = load_prediction(args.anchor, label_cols)
    sidecar = load_prediction(args.sidecar, label_cols)
    common = truth.index.intersection(anchor.index).intersection(sidecar.index)
    if len(common) == 0:
        raise ValueError("anchor, sidecar, and truth share no row_ids")
    truth = truth.loc[common, label_cols]
    anchor = anchor.loc[common, label_cols]
    sidecar = sidecar.loc[common, label_cols]

    y_true = truth.to_numpy(np.uint8)
    anchor_auc, anchor_auc_labels = auc_score(y_true, anchor.to_numpy(np.float32))
    side_auc, side_auc_labels = auc_score(y_true, sidecar.to_numpy(np.float32))
    anchor_score, anchor_labels = cmap_score(y_true, anchor.to_numpy(np.float32))
    side_score, side_labels = cmap_score(y_true, sidecar.to_numpy(np.float32))

    results: list[dict[str, object]] = []
    slice_rows: list[dict[str, object]] = []
    best_blend: pd.DataFrame | None = None
    best_name = ""
    best_delta = -math.inf

    grid = itertools.product(
        parse_floats(args.weight_caps),
        parse_ints(args.anchor_topks),
        parse_ints(args.side_topks),
        parse_floats(args.taus),
        parse_floats(args.d_budgets),
    )
    for weight_cap, anchor_topk, side_topk, tau, d_budget in grid:
        blend, info = blend_rank_sidecar(
            anchor,
            sidecar,
            weight_cap=weight_cap,
            anchor_topk=anchor_topk,
            side_topk=side_topk,
            tau=tau,
            d_budget=d_budget,
            max_active_fraction=args.max_active_fraction,
            min_top3_overlap=args.min_top3_overlap,
            min_top10_overlap=args.min_top10_overlap,
        )
        row = dict(info)
        row["rows"] = int(len(common))
        row["anchor_auc"] = float(anchor_auc)
        row["sidecar_auc"] = float(side_auc)
        row["anchor_cmap"] = float(anchor_score)
        row["sidecar_cmap"] = float(side_score)
        row["labels_with_pos"] = int(anchor_labels)
        row["labels_with_auc"] = int(anchor_auc_labels)
        if blend is None:
            row["blend_auc"] = math.nan
            row["delta_auc_vs_anchor"] = math.nan
            row["blend_cmap"] = math.nan
            row["delta_cmap_vs_anchor"] = math.nan
            results.append(row)
            continue
        auc, auc_labels = auc_score(y_true, blend.to_numpy(np.float32))
        score, labels_with_pos = cmap_score(y_true, blend.to_numpy(np.float32))
        delta_auc = float(auc - anchor_auc)
        delta_cmap = float(score - anchor_score)
        row["blend_auc"] = float(auc)
        row["delta_auc_vs_anchor"] = delta_auc
        row["blend_cmap"] = float(score)
        row["delta_cmap_vs_anchor"] = delta_cmap
        row["labels_with_pos"] = int(labels_with_pos)
        row["labels_with_auc"] = int(auc_labels)
        name = (
            f"pcen_w{weight_cap:g}_a{anchor_topk}_s{side_topk}_"
            f"tau{tau:g}_d{d_budget:g}"
        )
        row["candidate"] = name
        results.append(row)
        if delta_auc > best_delta:
            best_delta = delta_auc
            best_blend = blend.copy()
            best_name = name

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results_df = pd.DataFrame(results).sort_values(
        ["delta_auc_vs_anchor", "blend_auc", "delta_cmap_vs_anchor"], ascending=[False, False, False], na_position="last"
    )
    results_df.to_csv(args.out_dir / "pcen_gate_grid.csv", index=False)

    anchor.to_csv(args.out_dir / "anchor_aligned.csv")
    sidecar.to_csv(args.out_dir / "pcen_sidecar_aligned.csv")
    if best_blend is not None:
        best_blend.to_csv(args.out_dir / "best_pcen_rank_blend.csv")
        slice_rows.extend(slice_scores("anchor", anchor, truth, meta, label_cols, taxonomy))
        slice_rows.extend(slice_scores("sidecar", sidecar, truth, meta, label_cols, taxonomy))
        slice_rows.extend(slice_scores(best_name, best_blend, truth, meta, label_cols, taxonomy))
        pd.DataFrame(slice_rows).to_csv(args.out_dir / "best_slice_scores.csv", index=False)

    print(
        {
            "rows": int(len(common)),
            "anchor_auc": float(anchor_auc),
            "sidecar_auc": float(side_auc),
            "anchor_cmap": float(anchor_score),
            "sidecar_cmap": float(side_score),
            "best_candidate": best_name,
            "best_delta_auc_vs_anchor": float(best_delta),
            "out_dir": str(args.out_dir),
        }
    )


if __name__ == "__main__":
    main()
