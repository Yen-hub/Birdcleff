from __future__ import annotations

import shutil
import subprocess
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd


MAX_TRAIN_FILES = 0  # 0 means all train files with labels.
OUTPUT_CSV = "sidecar_exp002_fulltrain.csv"


def find_competition_dir() -> Path:
    candidates = [
        Path("/kaggle/input/competitions/birdclef-2026"),
        Path("/kaggle/input/birdclef-2026"),
    ]
    for path in candidates:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes_labels.csv").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes_labels.csv").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_exp002_asset() -> Path:
    roots = sorted(Path("/kaggle/input").rglob("infer.py"))
    for infer_path in roots:
        root = infer_path.parent
        if (root / "config.yaml").exists() and any(root.glob("fold*.pt")):
            try:
                text = (root / "config.yaml").read_text()
            except Exception:
                text = ""
            if "pcen" in text.lower() or "context_seconds" in text:
                return root
    raise FileNotFoundError("exp002 PCEN/ConvNeXt sidecar asset not found")


def pythonpath_for_sidecar(asset: Path) -> str:
    roots: list[Path] = [asset, asset.parent]
    roots.extend(path.parent for path in sorted(Path("/kaggle/input").rglob("sidecar_src")) if path.is_dir())
    unique: list[str] = []
    seen: set[str] = set()
    for root in roots:
        text = str(root)
        if text not in seen:
            unique.append(text)
            seen.add(text)
    return os.pathsep.join(unique)


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def prepare_validation_data(base: Path) -> Path:
    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_TRAIN_FILES:
        filenames = filenames[:MAX_TRAIN_FILES]
    labels = labels[labels["filename"].isin(filenames)].copy()

    work = Path("/kaggle/working/pcen_fulltrain_validation_data")
    test_dir = work / "test_soundscapes"
    test_dir.mkdir(parents=True, exist_ok=True)

    for filename in filenames:
        src = base / "train_soundscapes" / filename
        dst = test_dir / filename
        if not src.exists():
            raise FileNotFoundError(f"missing train soundscape: {src}")
        if dst.exists():
            continue
        try:
            dst.symlink_to(src)
        except Exception:
            shutil.copy2(src, dst)

    sample = pd.read_csv(base / "sample_submission.csv")
    class_cols = [c for c in sample.columns if c != "row_id"]
    row_ids = [
        f"{Path(row.filename).stem}_{time_to_seconds(str(row.end))}"
        for row in labels.itertuples(index=False)
    ]
    val_sample = pd.DataFrame(
        np.zeros((len(row_ids), len(class_cols)), dtype=np.float32),
        columns=class_cols,
    )
    val_sample.insert(0, "row_id", row_ids)
    val_sample.to_csv(work / "sample_submission.csv", index=False)

    for name in ["taxonomy.csv", "train.csv", "train_soundscapes_labels.csv"]:
        src = base / name
        if src.exists():
            dst = work / name
            if not dst.exists():
                try:
                    dst.symlink_to(src)
                except Exception:
                    shutil.copy2(src, dst)

    print({"validation_files": len(filenames), "validation_rows": len(val_sample), "data_dir": str(work)})
    return work


def main() -> None:
    base = find_competition_dir()
    asset = find_exp002_asset()
    data_dir = prepare_validation_data(base)
    print({"competition_dir": str(base), "asset_root": str(asset)})

    cmd = [
        sys.executable,
        str(asset / "infer.py"),
        "--data-dir",
        str(data_dir),
        "--checkpoint-dir",
        str(asset),
        "--config",
        str(asset / "config.yaml"),
        "--output",
        OUTPUT_CSV,
        "--device",
        "cpu",
        "--batch-size",
        "8",
        "--folds",
        "0",
    ]
    print("running:", " ".join(cmd))
    env = os.environ.copy()
    env["PYTHONPATH"] = pythonpath_for_sidecar(asset) + os.pathsep + env.get("PYTHONPATH", "")
    print({"PYTHONPATH_head": env["PYTHONPATH"].split(os.pathsep)[:8]})
    subprocess.run(cmd, check=True, timeout=80 * 60, env=env, cwd=str(asset))

    out = pd.read_csv(OUTPUT_CSV)
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    assert out.columns.tolist() == sample.columns.tolist(), "sidecar columns differ from validation sample"
    assert out["row_id"].astype(str).tolist() == sample["row_id"].astype(str).tolist(), "sidecar row_id order mismatch"
    values = out.drop(columns=["row_id"]).to_numpy(np.float32)
    assert np.isfinite(values).all(), "sidecar has non-finite values"
    assert values.min() >= 0.0 and values.max() <= 1.0, "sidecar probabilities outside [0, 1]"
    print(
        {
            "output": OUTPUT_CSV,
            "rows": len(out),
            "cols": out.shape[1],
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }
    )


if __name__ == "__main__":
    main()
