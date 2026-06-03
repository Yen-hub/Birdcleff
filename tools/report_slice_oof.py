#!/usr/bin/env python3
"""Grouped slice OOF report vs anchor with hard-label focus."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from validate_soundscape_predictions import (  # noqa: E402
    build_truth,
    evaluate_candidate,
    load_prediction,
    row_metadata,
    slice_scores,
)


HARD_LABELS = ["undtin1", "magant1", "517063", "1491113", "1595929", "25073"]


def per_label_auc(truth: pd.DataFrame, pred: pd.DataFrame, label_cols: list[str]) -> pd.DataFrame:
    from pseudo_sed_common import binary_auc

    common = truth.index.intersection(pred.index)
    rows: list[dict[str, object]] = []
    for label in label_cols:
        y = truth.loc[common, label].to_numpy(dtype="uint8")
        if y.max() == y.min():
            continue
        p = pred.loc[common, label].to_numpy(dtype="float64")
        rows.append({"label": label, "auc": float(binary_auc(y, p)), "positives": int(y.sum())})
    return pd.DataFrame(rows)


def compare_slices(anchor_slices: pd.DataFrame, cand_slices: pd.DataFrame, candidate: str) -> pd.DataFrame:
    key_cols = ["slice_type", "slice"]
    merged = anchor_slices.merge(cand_slices, on=key_cols, suffixes=("_anchor", "_cand"))
    if merged.empty:
        return merged
    merged["candidate"] = candidate
    merged["delta_auc"] = merged["auc_cand"] - merged["auc_anchor"]
    merged["delta_cmap"] = merged["cmap_cand"] - merged["cmap_anchor"]
    return merged.sort_values(["slice_type", "delta_auc"])


def gate_report(
    headline: dict[str, float],
    per_label: pd.DataFrame,
    per_label_delta: pd.DataFrame,
    slice_delta: pd.DataFrame,
    *,
    min_hard_label_delta: float,
    min_stable_slices: int,
    max_negative_slices: int,
) -> dict[str, object]:
    hard = per_label_delta[per_label_delta["label"].isin(HARD_LABELS)].copy()
    hard_wins = int((hard["delta_auc"] >= min_hard_label_delta).sum()) if len(hard) else 0
    hard_losses = int((hard["delta_auc"] < -0.01).sum()) if len(hard) else 0

    grouped = slice_delta[slice_delta["slice_type"].isin(["site", "hour_bin", "soundscape"])].copy()
    positive_slices = int((grouped["delta_auc"] > 0).sum()) if len(grouped) else 0
    negative_slices = int((grouped["delta_auc"] < -0.01).sum()) if len(grouped) else 0

    passes = (
        headline.get("delta_auc", -1.0) >= 0.0
        and hard_wins >= 1
        and hard_losses == 0
        and positive_slices >= min_stable_slices
        and negative_slices <= max_negative_slices
    )
    return {
        "passes_gate": bool(passes),
        "headline_delta_auc": headline.get("delta_auc"),
        "hard_label_wins": hard_wins,
        "hard_label_losses": hard_losses,
        "positive_grouped_slices": positive_slices,
        "negative_grouped_slices": negative_slices,
        "hard_labels": hard.to_dict(orient="records"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--candidate", action="append", default=[], type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--taxonomy", default=Path("data/raw/taxonomy.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("reports/slice_oof"), type=Path)
    parser.add_argument("--min-hard-label-delta", default=0.01, type=float)
    parser.add_argument("--min-stable-slices", default=3, type=int)
    parser.add_argument("--max-negative-slices", default=1, type=int)
    args = parser.parse_args()

    root = args.root.resolve()
    label_cols = [c for c in pd.read_csv(root / args.sample, nrows=0).columns if c != "row_id"]
    truth = build_truth(root / args.labels, label_cols)
    meta = row_metadata(pd.Series(truth.index))
    taxonomy = pd.read_csv(root / args.taxonomy)

    anchor_path = args.anchor if args.anchor.is_absolute() else root / args.anchor
    anchor_result, _ = evaluate_candidate(anchor_path, truth, label_cols)
    if anchor_result is None:
        raise SystemExit(f"Anchor has no overlap with truth: {anchor_path}")
    anchor_pred = load_prediction(anchor_path, label_cols)
    anchor_slices = pd.DataFrame(slice_scores(anchor_result.candidate, anchor_pred, truth, meta, label_cols, taxonomy))
    anchor_labels = per_label_auc(truth, anchor_pred, label_cols)

    candidates = [p if p.is_absolute() else root / p for p in args.candidate]
    all_gates: list[dict[str, object]] = []
    all_slice_deltas: list[pd.DataFrame] = []
    all_label_deltas: list[pd.DataFrame] = []
    headline_rows: list[dict[str, object]] = [
        {
            "role": "anchor",
            "candidate": anchor_result.candidate,
            "path": str(anchor_path),
            "auc": anchor_result.auc,
            "cmap": anchor_result.cmap,
            "rows": anchor_result.rows,
        }
    ]

    for cand_path in candidates:
        cand_result, _ = evaluate_candidate(cand_path, truth, label_cols)
        if cand_result is None:
            continue
        cand_pred = load_prediction(cand_path, label_cols)
        cand_slices = pd.DataFrame(slice_scores(cand_result.candidate, cand_pred, truth, meta, label_cols, taxonomy))
        cand_labels = per_label_auc(truth, cand_pred, label_cols)

        label_delta = cand_labels.merge(anchor_labels, on="label", suffixes=("_cand", "_anchor"))
        label_delta["delta_auc"] = label_delta["auc_cand"] - label_delta["auc_anchor"]
        label_delta["candidate"] = cand_result.candidate
        all_label_deltas.append(label_delta)

        slice_delta = compare_slices(anchor_slices, cand_slices, cand_result.candidate)
        all_slice_deltas.append(slice_delta)

        headline = {
            "delta_auc": float(cand_result.auc - anchor_result.auc),
            "delta_cmap": float(cand_result.cmap - anchor_result.cmap),
        }
        gate = gate_report(
            headline,
            cand_labels,
            label_delta,
            slice_delta,
            min_hard_label_delta=args.min_hard_label_delta,
            min_stable_slices=args.min_stable_slices,
            max_negative_slices=args.max_negative_slices,
        )
        gate["candidate"] = cand_result.candidate
        gate["path"] = str(cand_path)
        all_gates.append(gate)

        headline_rows.append(
            {
                "role": "candidate",
                "candidate": cand_result.candidate,
                "path": str(cand_path),
                "auc": cand_result.auc,
                "cmap": cand_result.cmap,
                "rows": cand_result.rows,
                "delta_auc_vs_anchor": headline["delta_auc"],
                "passes_gate": gate["passes_gate"],
            }
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(headline_rows).to_csv(args.out_dir / "headline.csv", index=False)
    anchor_slices.assign(role="anchor").to_csv(args.out_dir / "anchor_slices.csv", index=False)
    anchor_labels.assign(role="anchor").to_csv(args.out_dir / "anchor_per_label.csv", index=False)
    if all_label_deltas:
        pd.concat(all_label_deltas, ignore_index=True).to_csv(args.out_dir / "candidate_per_label_delta.csv", index=False)
    if all_slice_deltas:
        pd.concat(all_slice_deltas, ignore_index=True).to_csv(args.out_dir / "candidate_slice_delta.csv", index=False)
    (args.out_dir / "gate_summary.json").write_text(json.dumps(all_gates, indent=2), encoding="utf-8")

    print(json.dumps({"anchor_auc": anchor_result.auc, "candidates": len(all_gates), "gates": all_gates}, indent=2))
    print(f"Wrote reports to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
