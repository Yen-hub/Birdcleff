from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio


OUTPUT_CSV = "harishk_b0_fulltrain_predictions.csv"
MAX_FILES = 0  # 0 means all labeled train soundscape files.
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
BATCH_SIZE = 32
LOGIT_TEMPERATURE = 32.0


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
    for label_path in sorted(Path("/kaggle/input").rglob("sed_labels.csv")):
        root = label_path.parent
        if all((root / f"sed_fold{fold}.pt").exists() for fold in range(5)):
            return root
    raise FileNotFoundError("harishk B0 SED dataset root not found")


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def load_audio(path: Path, sample_rate: int = SAMPLE_RATE) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0)
    if sr != sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, sample_rate)
    return waveform.float()


def slice_or_pad(waveform: torch.Tensor, start_sample: int, length: int) -> torch.Tensor:
    if start_sample < 0:
        clip = waveform[: max(0, start_sample + length)]
        return torch.nn.functional.pad(clip, (-start_sample, length - clip.numel() - (-start_sample)))
    clip = waveform[start_sample : start_sample + length]
    if clip.numel() < length:
        clip = torch.nn.functional.pad(clip, (0, length - clip.numel()))
    return clip


class LogMel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.feature_extractor = nn.Sequential(
            torchaudio.transforms.MelSpectrogram(
                sample_rate=SAMPLE_RATE,
                n_fft=4096,
                hop_length=512,
                n_mels=224,
                f_min=0.0,
                f_max=None,
                power=2.0,
                normalized=False,
                norm=None,
                mel_scale="htk",
            )
        )

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(waveform)
        x = torch.log(x.clamp_min(1e-6))
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        x = (x - mean) / std
        return x.unsqueeze(1).repeat(1, 3, 1, 1)


class GeM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.view(1, 1, 1, 1)
        pooled = torch.mean(x.clamp_min(1e-6).pow(p), dim=2)
        return pooled.pow(1.0 / self.p.view(1, 1, 1))


class SEDHead(nn.Module):
    def __init__(self, in_channels: int = 320, num_classes: int = 234) -> None:
        super().__init__()
        self.pooling = GeM()
        self.dense_layers = nn.Sequential(nn.Dropout(0.0), nn.Linear(in_channels, 512))
        self.fix_scale = nn.Conv1d(512, num_classes, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pooling(x).transpose(1, 2)
        x = self.dense_layers(x).transpose(1, 2)
        return self.fix_scale(x)


class B0SEDModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "efficientnet_b0",
            pretrained=False,
            features_only=True,
            out_indices=(-1,),
            in_chans=3,
        )
        self.head = SEDHead(in_channels=320, num_classes=234)

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(image)[0])


def sigmoid(x: np.ndarray) -> np.ndarray:
    x = x / LOGIT_TEMPERATURE
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def load_models(model_root: Path, device: torch.device) -> list[nn.Module]:
    models: list[nn.Module] = []
    for fold in range(5):
        model = B0SEDModel()
        state = torch.load(model_root / f"sed_fold{fold}.pt", map_location="cpu")
        state = {k: v for k, v in state.items() if not k.startswith("mel.")}
        model.load_state_dict(state, strict=True)
        model.to(device)
        model.eval()
        models.append(model)
    return models


def load_mel(model_root: Path, device: torch.device) -> LogMel:
    state = torch.load(model_root / "sed_fold0.pt", map_location="cpu")
    mel_state = {k.replace("mel.", "", 1): v for k, v in state.items() if k.startswith("mel.")}
    mel = LogMel()
    mel.load_state_dict(mel_state, strict=True)
    mel.to(device)
    mel.eval()
    return mel


@torch.inference_mode()
def predict_batch(mel: LogMel, models: list[nn.Module], batch: torch.Tensor, device: torch.device) -> np.ndarray:
    batch = batch.to(device)
    image = mel(batch)
    fold_probs = []
    for model in models:
        logits = model(image).mean(dim=2).detach().cpu().numpy().astype(np.float32)
        fold_probs.append(sigmoid(logits))
    return np.mean(fold_probs, axis=0).astype(np.float32)


def main() -> None:
    base = find_competition_dir()
    model_root = find_model_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    model_cols = pd.read_csv(model_root / "sed_labels.csv")["primary_label"].astype(str).tolist()
    assert model_cols == sample_cols, "B0 SED class order differs from sample_submission"

    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_FILES:
        filenames = filenames[:MAX_FILES]
        labels = labels[labels["filename"].isin(filenames)].copy()

    print({"model_root": str(model_root), "device": str(device), "files": len(filenames), "label_rows": len(labels)})
    mel = load_mel(model_root, device)
    models = load_models(model_root, device)

    rows: list[str] = []
    preds: list[np.ndarray] = []
    clip_len = CLIP_SECONDS * SAMPLE_RATE

    grouped = labels.groupby("filename", sort=True)
    for file_idx, (filename, group) in enumerate(grouped, start=1):
        waveform = load_audio(base / "train_soundscapes" / filename)
        stem = Path(filename).stem
        clips: list[torch.Tensor] = []
        batch_rows: list[str] = []
        for row in group.itertuples(index=False):
            end_second = time_to_seconds(str(row.end))
            start_sample = (end_second - CLIP_SECONDS) * SAMPLE_RATE
            clips.append(slice_or_pad(waveform, start_sample, clip_len))
            batch_rows.append(f"{stem}_{end_second}")
            if len(clips) == BATCH_SIZE:
                probs = predict_batch(mel, models, torch.stack(clips), device)
                rows.extend(batch_rows)
                preds.extend(list(probs))
                clips, batch_rows = [], []
        if clips:
            probs = predict_batch(mel, models, torch.stack(clips), device)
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
