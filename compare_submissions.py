from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="kaggle_kernel_protossm_output_v2/submission.csv")
    parser.add_argument("--candidate", default="kaggle_kernel_protossm_safe_variant_output/submission.csv")
    parser.add_argument("--taxonomy", default="data/raw/taxonomy.csv")
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()

    base = pd.read_csv(args.base)
    cand = pd.read_csv(args.candidate)
    tax = pd.read_csv(args.taxonomy, dtype={"primary_label": str})
    labels = [c for c in base.columns if c != "row_id"]

    if base["row_id"].tolist() != cand["row_id"].tolist():
        raise ValueError("row_id ordering differs")

    delta = cand[labels] - base[labels]
    long = (
        delta.assign(row_id=base["row_id"])
        .melt(id_vars="row_id", var_name="primary_label", value_name="delta")
        .merge(tax[["primary_label", "common_name", "class_name"]], on="primary_label", how="left")
    )
    base_long = base.melt(id_vars="row_id", var_name="primary_label", value_name="base")
    cand_long = cand.melt(id_vars="row_id", var_name="primary_label", value_name="candidate")
    long = long.merge(base_long, on=["row_id", "primary_label"]).merge(cand_long, on=["row_id", "primary_label"])
    long["abs_delta"] = long["delta"].abs()

    print(f"base={args.base}")
    print(f"candidate={args.candidate}")
    print(f"rows={len(base)} labels={len(labels)}")
    print(f"mean_base={base[labels].to_numpy().mean():.6f}")
    print(f"mean_candidate={cand[labels].to_numpy().mean():.6f}")
    print(f"mean_delta={delta.to_numpy().mean():.6f}")
    print()

    print("Mean delta by class_name:")
    print(
        long.groupby("class_name", dropna=False)
        .agg(delta_mean=("delta", "mean"), abs_delta_mean=("abs_delta", "mean"), candidate_mean=("candidate", "mean"))
        .sort_values("delta_mean", ascending=False)
        .to_string()
    )
    print()

    print(f"Top {args.top} increases:")
    cols = ["row_id", "primary_label", "common_name", "class_name", "base", "candidate", "delta"]
    print(long.sort_values("delta", ascending=False).head(args.top)[cols].to_string(index=False))
    print()

    print(f"Top {args.top} decreases:")
    print(long.sort_values("delta", ascending=True).head(args.top)[cols].to_string(index=False))


if __name__ == "__main__":
    main()
