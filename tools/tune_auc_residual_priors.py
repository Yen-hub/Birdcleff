#!/usr/bin/env python3
"""Tune grouped residual priors against macro ROC-AUC.

This is intentionally OOF by soundscape: each fold learns label-specific
site/hour prevalence shifts from other soundscapes only, then applies them to
held-out soundscapes. The goal is to test whether a metadata residual can
improve competition-aligned AUC without simply memorizing train rows.
"""

from __future__ import annotations

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
import pandas as pd

from validate_soundscape_predictions import auc_score, build_truth, cmap_score, load_prediction, row_metadata


def logit(values: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    values = np.clip(values.astype(np.float64), eps, 1.0 - eps)
    return np.log(values / (1.0 - values))


def sigmoid(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(values, -50, 50)))


def fold_by_soundscape(meta: pd.DataFrame, n_folds: int) -> pd.Series:
    soundscapes = sorted(meta["soundscape"].dropna().unique().tolist())
    fold_map = {soundscape: idx % n_folds for idx, soundscape in enumerate(soundscapes)}
    return meta["soundscape"].map(fold_map).fillna(0).astype(int)


def add_feature_columns(meta: pd.DataFrame) -> pd.DataFrame:
    out = meta.copy()
    out["site_hour"] = out["site"].astype(str) + "|" + out["hour_bin"].astype(str)
    out["site_date"] = out["site"].astype(str) + "|" + out["date"].astype(str)
    return out


def build_lift_table(
    truth: pd.DataFrame,
    meta: pd.DataFrame,
    label_cols: list[str],
    feature_cols: list[str],
    smoothing: float,
    clip: float,
) -> dict[tuple[str, str], np.ndarray]:
    y = truth[label_cols].to_numpy(np.float64)
    global_rate = (y.sum(axis=0) + smoothing) / (len(y) + 2.0 * smoothing)
    global_logit = logit(global_rate)
    table: dict[tuple[str, str], np.ndarray] = {}

    for feature in feature_cols:
        values = meta[feature].astype(str)
        for value, idx in values.groupby(values, dropna=False).groups.items():
            if len(idx) == 0:
                continue
            sub = truth.loc[idx, label_cols].to_numpy(np.float64)
            rate = (sub.sum(axis=0) + smoothing) / (len(sub) + 2.0 * smoothing)
            lift = np.clip(logit(rate) - global_logit, -clip, clip)
            table[(feature, str(value))] = lift.astype(np.float32)
    return table


def apply_lifts(
    anchor: pd.DataFrame,
    meta: pd.DataFrame,
    table: dict[tuple[str, str], np.ndarray],
    feature_cols: list[str],
    alpha: float,
) -> pd.DataFrame:
    base = logit(anchor.to_numpy(np.float32))
    residual = np.zeros_like(base, dtype=np.float64)
    for feature in feature_cols:
        values = meta[feature].astype(str).tolist()
        for row_idx, value in enumerate(values):
            lift = table.get((feature, value))
            if lift is not None:
                residual[row_idx] += lift
    if feature_cols:
        residual /= float(len(feature_cols))
    pred = sigmoid(base + float(alpha) * residual).astype(np.float32)
    return pd.DataFrame(pred, index=anchor.index, columns=anchor.columns)


def parse_csv(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchor", default=Path("reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv"), type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("reports/auc_residual_priors"), type=Path)
    parser.add_argument("--feature-sets", default="site;hour_bin;site_hour;site,hour_bin;site,hour_bin,site_hour")
    parser.add_argument("--alphas", default="0,0.005,0.01,0.02,0.04,0.08,0.12,0.16,0.24")
    parser.add_argument("--smoothings", default="1,3,10,30")
    parser.add_argument("--clips", default="1,2,3")
    parser.add_argument("--folds", default=5, type=int)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    truth = build_truth(args.labels, label_cols)
    anchor = load_prediction(args.anchor, label_cols)
    common = truth.index.intersection(anchor.index)
    if len(common) == 0:
        raise ValueError("anchor and truth share no row_ids")
    truth = truth.loc[common, label_cols]
    anchor = anchor.loc[common, label_cols]
    meta = add_feature_columns(row_metadata(pd.Series(common)).set_index("row_id").loc[common])
    folds = fold_by_soundscape(meta.reset_index(), args.folds).to_numpy()

    y_true = truth.to_numpy(np.uint8)
    anchor_auc, anchor_auc_labels = auc_score(y_true, anchor.to_numpy(np.float32))
    anchor_cmap, anchor_cmap_labels = cmap_score(y_true, anchor.to_numpy(np.float32))

    feature_sets = [parse_csv(part) for part in args.feature_sets.split(";") if part.strip()]
    rows: list[dict[str, object]] = []
    best_pred: pd.DataFrame | None = None
    best_auc_delta = -math.inf
    best_name = ""

    for feature_cols, alpha, smoothing, clip in itertools.product(
        feature_sets,
        parse_floats(args.alphas),
        parse_floats(args.smoothings),
        parse_floats(args.clips),
    ):
        oof = pd.DataFrame(index=anchor.index, columns=label_cols, dtype=np.float32)
        for fold in range(args.folds):
            train_idx = folds != fold
            valid_idx = folds == fold
            if not valid_idx.any() or not train_idx.any():
                continue
            train_rows = anchor.index[train_idx]
            valid_rows = anchor.index[valid_idx]
            table = build_lift_table(
                truth.loc[train_rows],
                meta.loc[train_rows],
                label_cols,
                feature_cols,
                smoothing=float(smoothing),
                clip=float(clip),
            )
            oof.loc[valid_rows, label_cols] = apply_lifts(
                anchor.loc[valid_rows],
                meta.loc[valid_rows],
                table,
                feature_cols,
                alpha=float(alpha),
            )
        values = oof[label_cols].to_numpy(np.float32)
        auc, auc_labels = auc_score(y_true, values)
        cmap, cmap_labels = cmap_score(y_true, values)
        auc_delta = float(auc - anchor_auc)
        row = {
            "features": ",".join(feature_cols),
            "alpha": float(alpha),
            "smoothing": float(smoothing),
            "clip": float(clip),
            "rows": int(len(common)),
            "labels_with_auc": int(auc_labels),
            "labels_with_pos": int(cmap_labels),
            "auc": float(auc),
            "delta_auc_vs_anchor": auc_delta,
            "cmap": float(cmap),
            "delta_cmap_vs_anchor": float(cmap - anchor_cmap),
        }
        rows.append(row)
        if auc_delta > best_auc_delta:
            best_auc_delta = auc_delta
            best_pred = oof.copy()
            best_name = f"{row['features']}_a{alpha:g}_s{smoothing:g}_c{clip:g}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows).sort_values(["delta_auc_vs_anchor", "auc"], ascending=[False, False])
    results.to_csv(args.out_dir / "residual_prior_grid.csv", index=False)
    anchor.to_csv(args.out_dir / "anchor_aligned.csv")
    if best_pred is not None:
        best_pred.index.name = "row_id"
        best_pred.to_csv(args.out_dir / "best_residual_prior_oof.csv")
    print(
        {
            "rows": int(len(common)),
            "anchor_auc": float(anchor_auc),
            "anchor_auc_labels": int(anchor_auc_labels),
            "anchor_cmap": float(anchor_cmap),
            "anchor_cmap_labels": int(anchor_cmap_labels),
            "best_candidate": best_name,
            "best_delta_auc_vs_anchor": float(best_auc_delta),
            "out_dir": str(args.out_dir),
        }
    )


if __name__ == "__main__":
    main()
