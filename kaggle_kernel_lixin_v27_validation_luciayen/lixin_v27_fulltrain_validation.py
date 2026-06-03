from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchaudio


OUTPUT_CSV = "lixin_v27_fulltrain_predictions.csv"
MAX_FILES = 0
BATCH_SIZE = 32
SAMPLE_RATE = 32000
CLIP_SECONDS = 5


def install_local_wheels(dataset_root: Path) -> None:
    wheels = dataset_root / "runtime_wheels"
    if not wheels.exists():
        return
    hits = sorted(wheels.glob("onnxruntime-*.whl"))
    if hits:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-deps", str(hits[0])], check=True)


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes_labels.csv").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes_labels.csv").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_model_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("model.onnx")):
        root = model_path.parent
        if (root / "runtime_wheels").exists():
            return root
    raise FileNotFoundError("Lixin v27 ONNX dataset root not found")


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def load_audio(path: Path) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0)
    if sr != SAMPLE_RATE:
        waveform = torchaudio.functional.resample(waveform, sr, SAMPLE_RATE)
    return waveform.float()


def slice_or_pad(waveform: torch.Tensor, start_sample: int, length: int) -> torch.Tensor:
    if start_sample < 0:
        clip = waveform[: max(0, start_sample + length)]
        return torch.nn.functional.pad(clip, (-start_sample, length - clip.numel() - (-start_sample)))
    clip = waveform[start_sample : start_sample + length]
    if clip.numel() < length:
        clip = torch.nn.functional.pad(clip, (0, length - clip.numel()))
    return clip


def waveform_to_logmel(batch: torch.Tensor) -> torch.Tensor:
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=SAMPLE_RATE,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
        f_min=20.0,
        f_max=16000.0,
        power=2.0,
    )(batch)
    x = torch.log(mel.clamp_min(1e-6))
    mean = x.mean(dim=(1, 2), keepdim=True)
    std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    return ((x - mean) / std).unsqueeze(1).numpy().astype(np.float32)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main() -> None:
    base = find_competition_dir()
    model_root = find_model_dir()
    install_local_wheels(model_root)

    import onnxruntime as ort

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_FILES:
        filenames = filenames[:MAX_FILES]
        labels = labels[labels["filename"].isin(filenames)].copy()

    session = ort.InferenceSession(str(model_root / "model.onnx"), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print({"model_root": str(model_root), "files": len(filenames), "label_rows": len(labels), "input": input_name, "output": output_name})

    rows: list[str] = []
    preds: list[np.ndarray] = []
    clip_len = CLIP_SECONDS * SAMPLE_RATE
    for file_idx, (filename, group) in enumerate(labels.groupby("filename", sort=True), start=1):
        waveform = load_audio(base / "train_soundscapes" / filename)
        stem = Path(filename).stem
        clips: list[torch.Tensor] = []
        batch_rows: list[str] = []
        for row in group.itertuples(index=False):
            end_second = time_to_seconds(str(row.end))
            clips.append(slice_or_pad(waveform, (end_second - CLIP_SECONDS) * SAMPLE_RATE, clip_len))
            batch_rows.append(f"{stem}_{end_second}")
            if len(clips) == BATCH_SIZE:
                features = waveform_to_logmel(torch.stack(clips))
                logits = session.run([output_name], {input_name: features})[0].astype(np.float32)
                rows.extend(batch_rows)
                preds.extend(list(sigmoid(logits).astype(np.float32)))
                clips, batch_rows = [], []
        if clips:
            features = waveform_to_logmel(torch.stack(clips))
            logits = session.run([output_name], {input_name: features})[0].astype(np.float32)
            rows.extend(batch_rows)
            preds.extend(list(sigmoid(logits).astype(np.float32)))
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
