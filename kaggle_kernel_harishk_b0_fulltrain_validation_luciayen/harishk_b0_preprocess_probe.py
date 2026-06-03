from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio


OUTPUT_CSV = "harishk_b0_preprocess_probe_summary.csv"
MAX_FILES = 40
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
BATCH_SIZE = 32
MODES = [
    "log_zscore",
    "log1p_zscore",
    "log_minmax",
    "db_minmax",
    "db_zscore",
    "power_zscore",
]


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


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    positives = int(y_true.sum())
    if positives == 0:
        return math.nan
    order = np.argsort(-y_score, kind="mergesort")
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    precision = tp / np.arange(1, len(sorted_true) + 1)
    return float((precision * sorted_true).sum() / positives)


def cmap_score(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, int]:
    scores = []
    for idx in range(y_true.shape[1]):
        ap = average_precision(y_true[:, idx], y_score[:, idx])
        if not math.isnan(ap):
            scores.append(ap)
    return (float(np.mean(scores)), len(scores)) if scores else (math.nan, 0)


def build_truth(labels: pd.DataFrame, label_cols: list[str]) -> pd.DataFrame:
    col_pos = {label: idx for idx, label in enumerate(label_cols)}
    rows: dict[str, np.ndarray] = {}
    for row in labels.itertuples(index=False):
        stem = Path(str(row.filename)).stem
        end_second = time_to_seconds(str(row.end))
        row_id = f"{stem}_{end_second}"
        target = rows.setdefault(row_id, np.zeros(len(label_cols), dtype=np.uint8))
        for label in str(row.primary_label).split(";"):
            idx = col_pos.get(label.strip())
            if idx is not None:
                target[idx] = 1
    truth = pd.DataFrame.from_dict(rows, orient="index", columns=label_cols)
    truth.index.name = "row_id"
    return truth.sort_index()


class MultiModeMel(nn.Module):
    def __init__(self, mode: str) -> None:
        super().__init__()
        self.mode = mode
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
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80.0)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(waveform)
        if self.mode == "log_zscore":
            x = torch.log(x.clamp_min(1e-6))
            x = self._zscore(x)
        elif self.mode == "log1p_zscore":
            x = torch.log1p(x)
            x = self._zscore(x)
        elif self.mode == "log_minmax":
            x = torch.log(x.clamp_min(1e-6))
            x = self._minmax(x)
        elif self.mode == "db_minmax":
            x = self.db(x)
            x = self._minmax(x)
        elif self.mode == "db_zscore":
            x = self.db(x)
            x = self._zscore(x)
        elif self.mode == "power_zscore":
            x = self._zscore(x)
        else:
            raise ValueError(f"unknown mode: {self.mode}")
        return x.unsqueeze(1).repeat(1, 3, 1, 1)

    @staticmethod
    def _zscore(x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=(1, 2), keepdim=True)
        std = x.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        return (x - mean) / std

    @staticmethod
    def _minmax(x: torch.Tensor) -> torch.Tensor:
        low = x.amin(dim=(1, 2), keepdim=True)
        high = x.amax(dim=(1, 2), keepdim=True)
        return (x - low) / (high - low).clamp_min(1e-6)


class GeM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * 3.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = self.p.view(1, 1, 1, 1)
        pooled = torch.mean(x.clamp_min(1e-6).pow(p), dim=2)
        return pooled.pow(1.0 / self.p.view(1, 1, 1))


class SEDHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.pooling = GeM()
        self.dense_layers = nn.Sequential(nn.Dropout(0.0), nn.Linear(320, 512))
        self.fix_scale = nn.Conv1d(512, 234, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pooling(x).transpose(1, 2)
        x = self.dense_layers(x).transpose(1, 2)
        return self.fix_scale(x)


class B0SEDModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        import timm

        self.backbone = timm.create_model("efficientnet_b0", pretrained=False, features_only=True, out_indices=(-1,), in_chans=3)
        self.head = SEDHead()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(image)[0])


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def load_fold0(model_root: Path, device: torch.device) -> B0SEDModel:
    model = B0SEDModel()
    state = torch.load(model_root / "sed_fold0.pt", map_location="cpu")
    state = {k: v for k, v in state.items() if not k.startswith("mel.")}
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()
    return model


@torch.inference_mode()
def predict_mode(model: B0SEDModel, mel: MultiModeMel, clips: list[torch.Tensor], device: torch.device) -> np.ndarray:
    probs = []
    for start in range(0, len(clips), BATCH_SIZE):
        batch = torch.stack(clips[start : start + BATCH_SIZE]).to(device)
        image = mel(batch)
        logits = model(image).mean(dim=2).detach().cpu().numpy().astype(np.float32)
        probs.append(sigmoid(logits))
    return np.concatenate(probs, axis=0).astype(np.float32)


def main() -> None:
    base = find_competition_dir()
    model_root = find_model_dir()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sample = pd.read_csv(base / "sample_submission.csv")
    label_cols = [c for c in sample.columns if c != "row_id"]
    model_cols = pd.read_csv(model_root / "sed_labels.csv")["primary_label"].astype(str).tolist()
    assert model_cols == label_cols, "B0 SED class order differs from sample_submission"

    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())[:MAX_FILES]
    labels = labels[labels["filename"].isin(filenames)].copy()
    truth = build_truth(labels, label_cols)

    rows: list[str] = []
    clips: list[torch.Tensor] = []
    clip_len = CLIP_SECONDS * SAMPLE_RATE
    for filename, group in labels.groupby("filename", sort=True):
        waveform = load_audio(base / "train_soundscapes" / filename)
        stem = Path(filename).stem
        for row in group.itertuples(index=False):
            end_second = time_to_seconds(str(row.end))
            clips.append(slice_or_pad(waveform, (end_second - CLIP_SECONDS) * SAMPLE_RATE, clip_len))
            rows.append(f"{stem}_{end_second}")
    print({"probe_files": len(filenames), "rows": len(rows), "device": str(device)})

    model = load_fold0(model_root, device)
    y_true = truth.loc[rows, label_cols].to_numpy(np.uint8)
    summary = []
    for mode in MODES:
        mel = MultiModeMel(mode).to(device).eval()
        pred = predict_mode(model, mel, clips, device)
        score, labels_with_pos = cmap_score(y_true, pred)
        row = {
            "mode": mode,
            "rows": len(rows),
            "labels_with_pos": labels_with_pos,
            "cmap_fold0": score,
            "min": float(pred.min()),
            "max": float(pred.max()),
            "mean": float(pred.mean()),
            "std": float(pred.std()),
        }
        summary.append(row)
        print(row)

    out = pd.DataFrame(summary).sort_values("cmap_fold0", ascending=False)
    out.to_csv(OUTPUT_CSV, index=False)
    print({"output": OUTPUT_CSV, "best": out.iloc[0].to_dict()})


if __name__ == "__main__":
    main()
