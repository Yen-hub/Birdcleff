from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_CSV = "hgnet_fulltrain_grid_predictions.csv"
WINDOW_SEC = 5
SAMPLE_RATE = 32000
DURATION_SAMPLES = 20 * SAMPLE_RATE
N_FFT = 1024
HOP_LENGTH = 512
N_MELS = 128
F_MIN = 20.0
F_MAX = 16000.0


def install_local_wheels(dataset_root: Path) -> None:
    wheels = dataset_root / "wheels"
    if not wheels.exists():
        return
    for pattern in ["flatbuffers-*.whl", "mpmath-*.whl", "protobuf-*.whl", "sympy-*.whl", "onnxruntime-*.whl"]:
        hits = sorted(wheels.glob(pattern))
        if hits:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels), str(hits[0])],
                check=True,
            )


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_hgnet_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("model.onnx")):
        root = model_path.parent
        if (root / "class_names.json").exists() and (root / "config.yaml").exists() and (root / "repo").exists():
            if (root / "perch_v2_no_dft.onnx").exists():
                continue
            return root
    raise FileNotFoundError("HGNet ONNX dataset root not found")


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

    filenames = sorted(p.name for p in (base / "train_soundscapes").glob("*.ogg"))
    session = ort.InferenceSession(str(model_root / "model.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print({"model_root": str(model_root), "files": len(filenames)})

    rows: list[str] = []
    preds: list[np.ndarray] = []
    for file_idx, filename in enumerate(filenames, start=1):
        waveform = load_audio(base / "train_soundscapes" / filename, SAMPLE_RATE)
        stem = Path(filename).stem
        duration_sec = len(waveform) / SAMPLE_RATE
        end_seconds = list(range(WINDOW_SEC, int(duration_sec) + 1, WINDOW_SEC))
        batch_features: list[np.ndarray] = []
        batch_rows: list[str] = []
        for end_second in end_seconds:
            start_sample = (end_second - 20) * SAMPLE_RATE
            clip = slice_or_pad(waveform, start_sample, DURATION_SAMPLES)
            image = waveform_to_image(clip, SAMPLE_RATE, N_FFT, HOP_LENGTH, N_MELS, F_MIN, F_MAX)
            batch_features.append(image.numpy().astype(np.float32))
            batch_rows.append(f"{stem}_{end_second}")
            if len(batch_features) >= 8:
                features = np.stack(batch_features).astype(np.float32)
                logits = session.run([output_name], {input_name: features})[0].astype(np.float32)
                probs = sigmoid(logits).astype(np.float32)
                rows.extend(batch_rows)
                preds.extend(list(probs))
                batch_features, batch_rows = [], []
        if batch_features:
            features = np.stack(batch_features).astype(np.float32)
            logits = session.run([output_name], {input_name: features})[0].astype(np.float32)
            probs = sigmoid(logits).astype(np.float32)
            rows.extend(batch_rows)
            preds.extend(list(probs))
        if file_idx == 1 or file_idx % 50 == 0:
            print({"progress_files": file_idx, "total_files": len(filenames), "rows_done": len(rows)})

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
