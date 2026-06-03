#!/usr/bin/env python3
"""Apply grouped-OOF tuned proto rank overlay on selected hard taxa labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from pseudo_sed_common import load_branch, load_label_cols


DEFAULT_LABELS = ["undtin1", "magant1", "517063"]
DEFAULT_WEIGHT = 0.4


def rank_pct(values: pd.Series) -> np.ndarray:
    return values.rank(method="average", pct=True).to_numpy(np.float32)


def apply_overlay(
    anchor: pd.DataFrame,
    sidecar: pd.DataFrame,
    labels: list[str],
    weight: float,
) -> pd.DataFrame:
    common = anchor.index.intersection(sidecar.index)
    out = anchor.loc[common].copy()
    side = sidecar.loc[common]
    w = float(weight)
    for label in labels:
        if label not in out.columns:
            continue
        a_rank = rank_pct(out[label])
        s_rank = rank_pct(side[label])
        out[label] = (1.0 - w) * a_rank + w * s_rank
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--anchor", required=True, type=Path)
    parser.add_argument("--sidecar", required=True, type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--labels", default=",".join(DEFAULT_LABELS), type=str)
    parser.add_argument("--weight", default=DEFAULT_WEIGHT, type=float)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    label_cols = load_label_cols(args.sample)
    target_labels = [x.strip() for x in args.labels.split(",") if x.strip()]
    anchor = load_branch(args.anchor, label_cols)
    sidecar = load_branch(args.sidecar, label_cols)
    blended = apply_overlay(anchor, sidecar, target_labels, args.weight)
    sample = pd.read_csv(args.sample)
    out = blended.reset_index()
    out = out[["row_id"] + label_cols]
    out = out[out["row_id"].isin(sample["row_id"]) | True]  # keep all blended rows
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    summary = {
        "rows": int(len(out)),
        "labels": target_labels,
        "weight": args.weight,
        "anchor": str(args.anchor),
        "sidecar": str(args.sidecar),
        "out": str(args.out),
    }
    (args.out.parent / f"{args.out.stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
