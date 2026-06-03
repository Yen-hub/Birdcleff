#!/usr/bin/env python3
"""Export public PCEN/ConvNeXt sidecar OOF predictions to submission-style CSV."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--npz", default=Path("data/external/pcen_exp002_sidecar/oof_predictions.npz"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--out", default=Path("data/external/pcen_exp002_sidecar/sidecar_exp002_oof.csv"), type=Path)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    arr = np.load(args.npz, allow_pickle=True)
    row_ids = arr["row_id"].astype(str)
    side_labels = [str(x) for x in arr["labels"]]
    preds = np.asarray(arr["pred_oof"], dtype=np.float32)
    if preds.shape != (len(row_ids), len(side_labels)):
        raise ValueError(f"unexpected OOF shape: preds={preds.shape}, rows={len(row_ids)}, labels={len(side_labels)}")

    side = pd.DataFrame(preds, columns=side_labels)
    out = pd.DataFrame({"row_id": row_ids})
    for col in label_cols:
        out[col] = side[col].to_numpy(np.float32) if col in side.columns else np.float32(0.0)

    values = out[label_cols].to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError("non-finite OOF values")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print(
        {
            "out": str(args.out),
            "rows": len(out),
            "cols": out.shape[1],
            "sidecar_labels": len(side_labels),
            "sample_labels": len(label_cols),
            "missing_sample_labels": [c for c in label_cols if c not in side.columns],
        }
    )


if __name__ == "__main__":
    main()
