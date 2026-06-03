from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch


OUTPUT_CSV = "hgnet_fulltrain_predictions.csv"
MAX_FILES = 0  # 0 means all labeled train soundscape files.


def install_local_wheels(dataset_root: Path) -> None:
    wheels = dataset_root / "wheels"
    if not wheels.exists():
        return
    for pattern in ["flatbuffers-*.whl", "mpmath-*.whl", "protobuf-*.whl", "sympy-*.whl", "onnxruntime-*.whl"]:
        hits = sorted(wheels.glob(pattern))
        if hits:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels), str(hits[0])], check=True)


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes_labels.csv").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes_labels.csv").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_hgnet_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("model.onnx")):
        root = model_path.parent
        if (root / "class_names.json").exists() and (root / "config.yaml").exists() and (root / "repo").exists():
            return root
    raise FileNotFoundError("HGNet ONNX dataset root not found")


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main() -> None:
    base = find_competition_dir()
    model_root = find_hgnet_dir()
    install_local_wheels(model_root)
    sys.path.insert(0, str(model_root / "repo"))

    import onnxruntime as ort
    from birdclef26.audio import load_audio, slice_or_pad, waveform_to_image

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    class_names = [str(x) for x in json.loads((model_root / "class_names.json").read_text())]
    assert class_names == sample_cols, "HGNet class order differs from sample_submission"

    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_FILES:
        filenames = filenames[:MAX_FILES]
        labels = labels[labels["filename"].isin(filenames)].copy()

    session = ort.InferenceSession(str(model_root / "model.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print({"model_root": str(model_root), "input": input_name, "output": output_name, "files": len(filenames), "rows": len(labels)})

    rows: list[str] = []
    preds: list[np.ndarray] = []
    sample_rate = 32000
    duration_samples = 20 * sample_rate
    n_fft = 1024
    hop_length = 512
    n_mels = 128
    f_min = 20.0
    f_max = 16000.0

    grouped = labels.groupby("filename", sort=True)
    for file_idx, (filename, group) in enumerate(grouped, start=1):
        path = base / "train_soundscapes" / filename
        waveform = load_audio(path, sample_rate)
        batch_features = []
        batch_rows = []
        stem = Path(filename).stem
        for row in group.itertuples(index=False):
            end_second = time_to_seconds(str(row.end))
            start_sample = (end_second - 20) * sample_rate
            clip = slice_or_pad(waveform, start_sample, duration_samples)
            image = waveform_to_image(clip, sample_rate, n_fft, hop_length, n_mels, f_min, f_max)
            batch_features.append(image.numpy().astype(np.float32))
            batch_rows.append(f"{stem}_{end_second}")
        features = np.stack(batch_features).astype(np.float32)
        logits = session.run([output_name], {input_name: features})[0].astype(np.float32)
        probs = sigmoid(logits).astype(np.float32)
        rows.extend(batch_rows)
        preds.extend(list(probs))
        if file_idx == 1 or file_idx % 10 == 0:
            print({"progress_files": file_idx, "last_file": filename, "rows_done": len(rows)})

    pred_arr = np.stack(preds).astype(np.float32)
    out = pd.DataFrame(pred_arr, columns=sample_cols)
    out.insert(0, "row_id", rows)
    duplicate_count = int(out["row_id"].duplicated().sum())
    if duplicate_count:
        print({"duplicate_row_ids": duplicate_count, "action": "mean_aggregate"})
        out = out.groupby("row_id", as_index=False, sort=False)[sample_cols].mean()
    assert out["row_id"].is_unique, "duplicate row_id"
    values = out[sample_cols].to_numpy(np.float32)
    assert np.isfinite(values).all(), "non-finite predictions"
    assert values.min() >= 0.0 and values.max() <= 1.0, "probabilities outside [0,1]"
    out.to_csv(OUTPUT_CSV, index=False)
    print({"output": OUTPUT_CSV, "shape": out.shape, "min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())})


if __name__ == "__main__":
    main()
