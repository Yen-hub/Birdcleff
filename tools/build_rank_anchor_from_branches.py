#!/usr/bin/env python3
"""Build a train-window rank anchor from ProtoSSM and SED branch CSVs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def read_branch(path: Path, label_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "row_id" not in df.columns:
        raise ValueError(f"{path}: missing row_id")
    df["row_id"] = df["row_id"].astype(str)
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing[:5]}")
    return df.set_index("row_id")[label_cols]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proto", required=True, type=Path)
    parser.add_argument("--sed", required=True, type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--proto-weight", default=0.60, type=float)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    sample = pd.read_csv(args.sample)
    label_cols = [c for c in sample.columns if c != "row_id"]
    proto = read_branch(args.proto, label_cols)
    sed = read_branch(args.sed, label_cols)
    common = proto.index.intersection(sed.index)
    if len(common) == 0:
        raise ValueError("proto and sed share no row IDs")

    proto_rank = proto.loc[common].rank(axis=0, method="average", pct=True).astype(np.float32)
    sed_rank = sed.loc[common].rank(axis=0, method="average", pct=True).astype(np.float32)
    w = float(args.proto_weight)
    blend = (w * proto_rank + (1.0 - w) * sed_rank).clip(0.0, 1.0)
    blend.index.name = "row_id"
    out = blend.reset_index()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out, index=False)
    print({"out": str(args.out), "rows": len(out), "cols": out.shape[1], "proto_weight": w})


if __name__ == "__main__":
    main()
