from __future__ import annotations

from pathlib import Path

import pandas as pd


def main() -> None:
    data_dir = Path("data/raw")
    train = pd.read_csv(data_dir / "train.csv", dtype={"primary_label": str})
    taxonomy = pd.read_csv(data_dir / "taxonomy.csv", dtype={"primary_label": str})
    sound = pd.read_csv(data_dir / "train_soundscapes_labels.csv", dtype={"primary_label": str})

    print("train:", train.shape)
    print("taxonomy:", taxonomy.shape)
    print("soundscape labels:", sound.shape)
    print("\nclass_name counts:")
    print(taxonomy["class_name"].value_counts().to_string())
    print("\nrecording collection counts:")
    print(train["collection"].value_counts().to_string())
    print("\nleast frequent focal classes:")
    print(train["primary_label"].value_counts().tail(20).to_string())
    print("\nsoundscape files:", sound["filename"].nunique())


if __name__ == "__main__":
    main()
