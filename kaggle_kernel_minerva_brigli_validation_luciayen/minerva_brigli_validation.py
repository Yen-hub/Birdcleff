from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import signal


MAX_FILES = 0
BATCH_SIZE = 32
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
IMAGE_SIZE = 224
N_FFT = 2048
HOP_LENGTH = 512
N_MELS = 224


def install_timm_wheels() -> None:
    wheel_roots = []
    for wheel in sorted(Path("/kaggle/input").rglob("timm-*.whl")):
        wheel_roots.append(wheel.parent)
    if not wheel_roots:
        return
    root = wheel_roots[0]
    wheel_args = []
    for pattern in ["safetensors-*.whl", "einops-*.whl", "timm-*.whl"]:
        hits = sorted(root.glob(pattern))
        if hits:
            wheel_args.append(str(hits[0]))
    if wheel_args:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--no-deps", "--find-links", str(root), *wheel_args], check=True)


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes_labels.csv").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes_labels.csv").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_weight_file(name: str) -> Path:
    matches = sorted(Path("/kaggle/input").rglob(name))
    if not matches:
        raise FileNotFoundError(name)
    return matches[0]


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def load_audio(path: Path) -> np.ndarray:
    waveform, sr = sf.read(str(path), always_2d=True, dtype="float32")
    waveform = waveform.mean(axis=1)
    if sr != SAMPLE_RATE:
        gcd = math.gcd(sr, SAMPLE_RATE)
        waveform = signal.resample_poly(waveform, SAMPLE_RATE // gcd, sr // gcd).astype(np.float32, copy=False)
    return waveform.astype(np.float32, copy=False)


def slice_or_pad(waveform: np.ndarray, start_sample: int, length: int) -> np.ndarray:
    out = np.zeros(length, dtype=np.float32)
    source_start = max(0, int(start_sample))
    source_end = min(int(waveform.shape[0]), int(start_sample) + length)
    if source_end <= source_start:
        return out
    target_start = max(0, -int(start_sample))
    out[target_start : target_start + (source_end - source_start)] = waveform[source_start:source_end]
    return out


def hz_to_mel(freq: float | torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(torch.as_tensor(freq) / 700.0 + 1.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def build_mel_filterbank(device: torch.device) -> torch.Tensor:
    mels = torch.linspace(float(hz_to_mel(20.0)), float(hz_to_mel(SAMPLE_RATE / 2)), N_MELS + 2, device=device)
    hz = mel_to_hz(mels)
    bins = torch.floor((N_FFT + 1) * hz / SAMPLE_RATE).long().clamp(0, N_FFT // 2)
    filters = torch.zeros(N_MELS, N_FFT // 2 + 1, device=device)
    for index in range(N_MELS):
        left, center, right = bins[index : index + 3].tolist()
        center = max(center, left + 1)
        right = min(max(right, center + 1), N_FFT // 2)
        filters[index, left:center] = torch.linspace(0.0, 1.0, center - left, device=device)
        filters[index, center:right] = torch.linspace(1.0, 0.0, right - center, device=device)
    return filters


def waveform_to_images(batch: torch.Tensor, mel_fb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    window = torch.hann_window(N_FFT, device=batch.device)
    spec = torch.stft(batch, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=N_FFT, window=window, center=True, return_complex=True)
    power = spec.abs().pow(2)
    mel = torch.matmul(mel_fb, power)
    logmel = torch.log(mel.clamp_min(1e-6))
    mean = logmel.mean(dim=(1, 2), keepdim=True)
    std = logmel.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
    image = (logmel - mean) / std
    image = F.interpolate(image.unsqueeze(1), size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False)
    return image, image.repeat(1, 3, 1, 1)


class MinervaModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, in_chans=1, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Dropout(0.0), nn.Linear(1280, 512), nn.ReLU(), nn.Dropout(0.0), nn.Linear(512, 234))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


class BrigliModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model("efficientnet_b2", pretrained=False, in_chans=3, num_classes=0, global_pool="avg")
        self.head = nn.Sequential(nn.Linear(1408, 512), nn.ReLU(), nn.Dropout(0.0), nn.Linear(512, 234))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def write_prediction(path: str, rows: list[str], preds: list[np.ndarray], columns: list[str]) -> None:
    out = pd.DataFrame(np.stack(preds).astype(np.float32), columns=columns)
    out.insert(0, "row_id", rows)
    if out["row_id"].duplicated().any():
        out = out.groupby("row_id", as_index=False, sort=False)[columns].mean()
    out.to_csv(path, index=False)
    values = out[columns].to_numpy(np.float32)
    print({"output": path, "shape": out.shape, "min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())})


def main() -> None:
    install_timm_wheels()
    base = find_competition_dir()
    minerva_path = find_weight_file("best_model_finetuned.pth")
    brigli_path = find_weight_file("best_model.pth")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_FILES:
        filenames = filenames[:MAX_FILES]
        labels = labels[labels["filename"].isin(filenames)].copy()

    minerva = MinervaModel().to(device).eval()
    minerva.load_state_dict(torch.load(minerva_path, map_location=device), strict=True)
    brigli = BrigliModel().to(device).eval()
    brigli.load_state_dict(torch.load(brigli_path, map_location=device), strict=True)
    mel_fb = build_mel_filterbank(device)
    print({"device": str(device), "files": len(filenames), "label_rows": len(labels), "minerva": str(minerva_path), "brigli": str(brigli_path)})

    rows: list[str] = []
    minerva_preds: list[np.ndarray] = []
    brigli_preds: list[np.ndarray] = []
    ensemble_preds: list[np.ndarray] = []
    clip_len = CLIP_SECONDS * SAMPLE_RATE

    with torch.inference_mode():
        for file_idx, (filename, group) in enumerate(labels.groupby("filename", sort=True), start=1):
            waveform = load_audio(base / "train_soundscapes" / filename)
            stem = Path(filename).stem
            clips: list[np.ndarray] = []
            batch_rows: list[str] = []
            for row in group.itertuples(index=False):
                end_second = time_to_seconds(str(row.end))
                clips.append(slice_or_pad(waveform, (end_second - CLIP_SECONDS) * SAMPLE_RATE, clip_len))
                batch_rows.append(f"{stem}_{end_second}")
                if len(clips) == BATCH_SIZE:
                    batch = torch.from_numpy(np.stack(clips)).to(device)
                    image1, image3 = waveform_to_images(batch, mel_fb)
                    m = sigmoid(minerva(image1).detach().cpu().numpy().astype(np.float32))
                    b = sigmoid(brigli(image3).detach().cpu().numpy().astype(np.float32))
                    rows.extend(batch_rows)
                    minerva_preds.extend(list(m.astype(np.float32)))
                    brigli_preds.extend(list(b.astype(np.float32)))
                    ensemble_preds.extend(list(((m + b) / 2.0).astype(np.float32)))
                    clips, batch_rows = [], []
            if clips:
                batch = torch.from_numpy(np.stack(clips)).to(device)
                image1, image3 = waveform_to_images(batch, mel_fb)
                m = sigmoid(minerva(image1).detach().cpu().numpy().astype(np.float32))
                b = sigmoid(brigli(image3).detach().cpu().numpy().astype(np.float32))
                rows.extend(batch_rows)
                minerva_preds.extend(list(m.astype(np.float32)))
                brigli_preds.extend(list(b.astype(np.float32)))
                ensemble_preds.extend(list(((m + b) / 2.0).astype(np.float32)))
            if file_idx == 1 or file_idx % 10 == 0:
                print({"progress_files": file_idx, "last_file": filename, "rows_done": len(rows)})

    write_prediction("minerva_b0_fulltrain_predictions.csv", rows, minerva_preds, sample_cols)
    write_prediction("brigli_b2_fulltrain_predictions.csv", rows, brigli_preds, sample_cols)
    write_prediction("minerva_brigli_fulltrain_predictions.csv", rows, ensemble_preds, sample_cols)


if __name__ == "__main__":
    main()
