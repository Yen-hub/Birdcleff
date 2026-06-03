#!/usr/bin/env python3
"""Build soft pseudo-label manifest from anchor Proto/SED branch predictions."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from pseudo_sed_common import (
    assign_soundscape_fold,
    load_branch,
    load_label_cols,
    load_truth,
    parse_row_id,
    rank_blend,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--proto", required=True, type=Path)
    parser.add_argument("--sed", required=True, type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--proto-weight", default=0.55, type=float)
    parser.add_argument("--min-anchor-prob", default=0.15, type=float)
    parser.add_argument("--min-anchor-rank", default=0.866667, type=float)
    parser.add_argument("--min-sed-prob", default=0.0, type=float)
    parser.add_argument("--top-k", default=160, type=int, help="Keep at most this many labels per window")
    parser.add_argument("--n-folds", default=5, type=int)
    parser.add_argument("--file-meta", type=Path, default=None, help="Tucker soundscape_file_meta.csv for full-grid cache join")
    parser.add_argument("--out", default=Path("reports/pseudo_sed/pseudo_manifest.csv"), type=Path)
    args = parser.parse_args()

    label_cols = load_label_cols(args.sample)
    proto = load_branch(args.proto, label_cols)
    sed = load_branch(args.sed, label_cols)
    anchor_rank = rank_blend(proto, sed, args.proto_weight)
    common = anchor_rank.index.intersection(proto.index).intersection(sed.index)
    truth = load_truth(args.sample, args.labels)

    rows: list[dict[str, object]] = []
    for row_id in common:
        w = float(args.proto_weight)
        anchor_probs = w * proto.loc[row_id] + (1.0 - w) * sed.loc[row_id]
        sed_probs = sed.loc[row_id]
        rank_row = anchor_rank.loc[row_id]
        order = rank_row.sort_values(ascending=False)
        picked = 0
        meta = parse_row_id(row_id)
        fold = assign_soundscape_fold(row_id, args.n_folds)
        is_true = int(row_id in truth.index)
        for label, rank_val in order.items():
            if picked >= args.top_k:
                break
            sed_prob = float(sed_probs[label])
            anchor_prob = float(anchor_probs[label])
            if rank_val < args.min_anchor_rank:
                break
            if anchor_prob < args.min_anchor_prob:
                continue
            if sed_prob < args.min_sed_prob:
                continue
            rows.append(
                {
                    **meta,
                    "label": label,
                    "anchor_prob": anchor_prob,
                    "anchor_rank": float(rank_val),
                    "sed_prob": sed_prob,
                    "sed_target": sed_prob,
                    "adaptive_min_anchor_prob": args.min_anchor_prob,
                    "pseudo_rule": f"anchor_local_top{args.top_k}",
                    "is_true": is_true,
                    "fold": fold,
                }
            )
            picked += 1

    out_df = pd.DataFrame(rows)
    if args.file_meta is not None and len(out_df):
        file_meta = pd.read_csv(args.file_meta)[["filename", "cache_file"]].drop_duplicates()
        out_df = out_df.merge(file_meta, on="filename", how="inner")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(args.out, index=False)
    print(
        {
            "windows": int(out_df["row_id"].nunique()) if len(out_df) else 0,
            "rows": len(out_df),
            "true_windows": int(out_df.loc[out_df["is_true"].eq(1), "row_id"].nunique()) if len(out_df) else 0,
            "out": str(args.out),
        }
    )


if __name__ == "__main__":
    main()
