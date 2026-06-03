#!/usr/bin/env python3
"""Export compact pseudo soft-target rows for Tucker-style SED fine-tuning."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=Path("reports/pseudo_sed/pseudo_manifest.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("reports/pseudo_sed/kaggle_pack"), type=Path)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    prob_col = "anchor_prob" if "anchor_prob" in df.columns else "teacher_prob"
    rank_col = "anchor_rank" if "anchor_rank" in df.columns else "teacher_rank"
    keep_cols = ["filename", "end_sec", "label", "sed_target", prob_col, rank_col, "fold", "is_true"]
    if "cache_file" in df.columns:
        keep_cols.append("cache_file")
    keep = df[keep_cols].copy()
    keep = keep.rename(columns={prob_col: "anchor_prob", rank_col: "anchor_rank"})
    keep["start_sec"] = (keep["end_sec"].astype(int) - 5).clip(lower=0)
    keep = keep.sort_values(["filename", "end_sec", "label"]).reset_index(drop=True)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    keep.to_csv(args.out_dir / "pseudo_soft_targets.csv", index=False)
    summary = {
        "rows": int(len(keep)),
        "windows": int(keep[["filename", "end_sec"]].drop_duplicates().shape[0]),
        "labels": int(keep["label"].nunique()),
        "true_rows": int(keep["is_true"].sum()),
    }
    (args.out_dir / "summary.json").write_text(
        pd.Series(summary).to_json(indent=2),
        encoding="utf-8",
    )
    print(summary)


if __name__ == "__main__":
    main()
