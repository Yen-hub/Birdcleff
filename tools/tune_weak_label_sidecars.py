#!/usr/bin/env python3
"""Tune tiny label-specific sidecar overlays with soundscape-grouped OOF scoring."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from validate_soundscape_predictions import auc_score, binary_auc, build_truth, cmap_score, load_prediction, row_metadata


def parse_named_paths(values: list[str]) -> dict[str, Path]:
    out: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise ValueError(f"Expected NAME=PATH, got {value!r}")
        name, path = value.split("=", 1)
        out[name.strip()] = Path(path.strip())
    return out


def parse_csv(text: str) -> list[str]:
    return [x.strip() for x in text.split(",") if x.strip()]


def parse_floats(text: str) -> list[float]:
    return [float(x) for x in text.split(",") if x.strip()]


def fold_by_soundscape(row_ids: pd.Index, folds: int) -> np.ndarray:
    meta = row_metadata(pd.Series(row_ids)).set_index("row_id").loc[row_ids]
    soundscapes = sorted(meta["soundscape"].dropna().unique().tolist())
    fold_map = {soundscape: idx % folds for idx, soundscape in enumerate(soundscapes)}
    return meta["soundscape"].map(fold_map).fillna(0).astype(int).to_numpy()


def rank_values(values: pd.Series) -> np.ndarray:
    return values.rank(method="average", pct=True).to_numpy(np.float32)


def choose_label_overlay(
    y: np.ndarray,
    anchor: pd.Series,
    sidecars: dict[str, pd.Series],
    train_mask: np.ndarray,
    weights: list[float],
    min_train_delta: float,
) -> tuple[str, float, float]:
    anchor_train_rank = rank_values(anchor.iloc[train_mask])
    base_auc = binary_auc(y[train_mask], anchor_train_rank)
    best_source = "anchor"
    best_weight = 0.0
    best_delta = 0.0
    if math.isnan(base_auc):
        return best_source, best_weight, best_delta

    for name, values in sidecars.items():
        side_train_rank = rank_values(values.iloc[train_mask])
        for weight in weights:
            blend = (1.0 - weight) * anchor_train_rank + weight * side_train_rank
            auc = binary_auc(y[train_mask], blend)
            if math.isnan(auc):
                continue
            delta = float(auc - base_auc)
            if delta > best_delta:
                best_source = name
                best_weight = float(weight)
                best_delta = delta
    if best_delta < min_train_delta:
        return "anchor", 0.0, 0.0
    return best_source, best_weight, best_delta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", default=Path("reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv"), type=Path)
    parser.add_argument("--sidecar", action="append", default=[], help="NAME=PATH")
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--target-labels", default="undtin1,517063,magant1,trsowl,strher2,116570,fusfly1,22973,24279,redjun,compau,purjay1")
    parser.add_argument("--weights", default="0.001,0.002,0.005,0.01,0.02,0.05,0.1,0.2,0.4")
    parser.add_argument("--min-train-deltas", default="0,0.0001,0.00025,0.0005,0.001,0.002")
    parser.add_argument("--folds", default=5, type=int)
    parser.add_argument("--out-dir", default=Path("reports/weak_label_overlay"), type=Path)
    args = parser.parse_args()

    sidecar_paths = parse_named_paths(args.sidecar)
    if not sidecar_paths:
        raise ValueError("At least one --sidecar NAME=PATH is required")
    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    target_labels = [c for c in parse_csv(args.target_labels) if c in label_cols]
    weights = parse_floats(args.weights)
    min_train_deltas = parse_floats(args.min_train_deltas)

    truth = build_truth(args.labels, label_cols)
    anchor = load_prediction(args.anchor, label_cols)
    sidecars = {name: load_prediction(path, label_cols) for name, path in sidecar_paths.items()}
    common = truth.index.intersection(anchor.index)
    for pred in sidecars.values():
        common = common.intersection(pred.index)
    if len(common) == 0:
        raise ValueError("No shared row_ids across truth, anchor, and sidecars")

    truth = truth.loc[common, label_cols]
    anchor = anchor.loc[common, label_cols]
    sidecars = {name: pred.loc[common, label_cols] for name, pred in sidecars.items()}
    folds = fold_by_soundscape(common, args.folds)
    y_true = truth.to_numpy(np.uint8)
    anchor_auc, anchor_auc_labels = auc_score(y_true, anchor.to_numpy(np.float32))
    anchor_cmap, anchor_cmap_labels = cmap_score(y_true, anchor.to_numpy(np.float32))

    rows: list[dict[str, object]] = []
    best_oof: pd.DataFrame | None = None
    best_delta = -math.inf
    best_min_delta = 0.0
    best_decisions: list[dict[str, object]] = []

    for min_train_delta in min_train_deltas:
        oof = anchor.copy()
        decisions: list[dict[str, object]] = []
        for fold in range(args.folds):
            train_mask = folds != fold
            valid_mask = folds == fold
            valid_rows = common[valid_mask]
            if not train_mask.any() or not valid_mask.any():
                continue
            for label in target_labels:
                y = truth[label].to_numpy(np.uint8)
                source, weight, train_delta = choose_label_overlay(
                    y,
                    anchor[label],
                    {name: pred[label] for name, pred in sidecars.items()},
                    train_mask,
                    weights,
                    min_train_delta,
                )
                if source != "anchor":
                    anchor_valid_rank = pd.Series(anchor.loc[valid_rows, label]).rank(method="average", pct=True).to_numpy(np.float32)
                    side_valid_rank = pd.Series(sidecars[source].loc[valid_rows, label]).rank(method="average", pct=True).to_numpy(np.float32)
                    oof.loc[valid_rows, label] = (1.0 - weight) * anchor_valid_rank + weight * side_valid_rank
                decisions.append(
                    {
                        "min_train_delta": float(min_train_delta),
                        "fold": int(fold),
                        "label": label,
                        "source": source,
                        "weight": float(weight),
                        "train_delta": float(train_delta),
                    }
                )

        auc, auc_labels = auc_score(y_true, oof.to_numpy(np.float32))
        cmap, cmap_labels = cmap_score(y_true, oof.to_numpy(np.float32))
        delta_auc = float(auc - anchor_auc)
        row = {
            "min_train_delta": float(min_train_delta),
            "rows": int(len(common)),
            "anchor_auc": float(anchor_auc),
            "auc": float(auc),
            "delta_auc_vs_anchor": delta_auc,
            "labels_with_auc": int(auc_labels),
            "anchor_cmap": float(anchor_cmap),
            "cmap": float(cmap),
            "delta_cmap_vs_anchor": float(cmap - anchor_cmap),
            "labels_with_pos": int(cmap_labels),
            "active_fold_labels": int(sum(1 for d in decisions if d["source"] != "anchor")),
        }
        rows.append(row)
        if delta_auc > best_delta:
            best_delta = delta_auc
            best_min_delta = float(min_train_delta)
            best_oof = oof.copy()
            best_decisions = decisions

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(rows).sort_values(["delta_auc_vs_anchor", "auc"], ascending=[False, False])
    results.to_csv(args.out_dir / "weak_label_oof_grid.csv", index=False)
    pd.DataFrame(best_decisions).to_csv(args.out_dir / "weak_label_best_decisions.csv", index=False)
    if best_oof is not None:
        best_oof.index.name = "row_id"
        best_oof.to_csv(args.out_dir / "best_weak_label_oof.csv")
    print(
        {
            "rows": int(len(common)),
            "target_labels": target_labels,
            "anchor_auc": float(anchor_auc),
            "anchor_auc_labels": int(anchor_auc_labels),
            "anchor_cmap": float(anchor_cmap),
            "anchor_cmap_labels": int(anchor_cmap_labels),
            "best_min_train_delta": best_min_delta,
            "best_delta_auc_vs_anchor": float(best_delta),
            "out_dir": str(args.out_dir),
        }
    )


if __name__ == "__main__":
    main()
