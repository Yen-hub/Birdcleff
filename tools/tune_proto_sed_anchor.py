#!/usr/bin/env python3
"""Tune ProtoSSM/SED rank blend weights on labeled train soundscape rows."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from validate_soundscape_predictions import build_truth, cmap_score, row_metadata


def load_prediction(path: Path, label_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "row_id" not in df.columns:
        raise ValueError(f"{path}: missing row_id")
    df["row_id"] = df["row_id"].astype(str)
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing[:5]}")
    out = df.set_index("row_id")[label_cols]
    values = out.to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite predictions")
    return out


def average_rank(df: pd.DataFrame) -> pd.DataFrame:
    return df.rank(axis=0, method="average", pct=True).astype(np.float32)


def score_slices(
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    meta: pd.DataFrame,
    label_cols: list[str],
) -> dict[str, float]:
    common = truth.index.intersection(pred.index)
    y_true_all = truth.loc[common, label_cols]
    y_score_all = pred.loc[common, label_cols]
    aligned_meta = meta.set_index("row_id").loc[common]
    out: dict[str, float] = {}

    for group_col in ["site", "date", "hour_bin", "soundscape"]:
        vals = []
        for _, idx in aligned_meta.groupby(group_col, dropna=True).groups.items():
            if len(idx) < 3:
                continue
            score, n_labels = cmap_score(
                y_true_all.loc[idx].to_numpy(np.uint8),
                y_score_all.loc[idx].to_numpy(np.float32),
            )
            if n_labels and not math.isnan(score):
                vals.append(score)
        if vals:
            out[f"{group_col}_mean"] = float(np.mean(vals))
            out[f"{group_col}_p10"] = float(np.quantile(vals, 0.10))
            out[f"{group_col}_min"] = float(np.min(vals))
    return out


def parse_weights(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proto", required=True, type=Path)
    parser.add_argument("--sed", required=True, type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--weights", default="0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0")
    parser.add_argument("--out-dir", default=Path("reports/proto_sed_anchor_tuning"), type=Path)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    truth = build_truth(args.labels, label_cols)
    proto = load_prediction(args.proto, label_cols)
    sed = load_prediction(args.sed, label_cols)
    common = truth.index.intersection(proto.index).intersection(sed.index)
    if len(common) == 0:
        raise ValueError("truth, proto, and sed share no row_ids")

    truth = truth.loc[common, label_cols]
    proto = proto.loc[common, label_cols]
    sed = sed.loc[common, label_cols]
    meta = row_metadata(pd.Series(common))
    proto_rank = average_rank(proto)
    sed_rank = average_rank(sed)
    y_true = truth.to_numpy(np.uint8)

    rows: list[dict[str, object]] = []
    best_pred: pd.DataFrame | None = None
    best_score = -math.inf
    best_weight = None
    for weight in parse_weights(args.weights):
        pred = (float(weight) * proto_rank + (1.0 - float(weight)) * sed_rank).astype(np.float32)
        score, n_labels = cmap_score(y_true, pred.to_numpy(np.float32))
        row: dict[str, object] = {
            "proto_weight": float(weight),
            "sed_weight": float(1.0 - weight),
            "rows": int(len(common)),
            "labels_with_pos": int(n_labels),
            "cmap": float(score),
        }
        row.update(score_slices(pred, truth, meta, label_cols))
        rows.append(row)
        if score > best_score:
            best_score = float(score)
            best_weight = float(weight)
            best_pred = pred.copy()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows).sort_values("cmap", ascending=False)
    result.to_csv(args.out_dir / "proto_sed_weight_grid.csv", index=False)
    if best_pred is not None:
        best_pred.index.name = "row_id"
        best_pred.to_csv(args.out_dir / "best_proto_sed_rank_anchor.csv")
    print(
        {
            "rows": int(len(common)),
            "best_proto_weight": best_weight,
            "best_cmap": best_score,
            "current_060_cmap": float(result.loc[result["proto_weight"].eq(0.6), "cmap"].iloc[0])
            if result["proto_weight"].eq(0.6).any()
            else None,
            "out_dir": str(args.out_dir),
        }
    )


if __name__ == "__main__":
    main()
