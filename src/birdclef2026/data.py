from __future__ import annotations

import ast
import math
import random
from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torchaudio
from sklearn.model_selection import GroupKFold
from torch.utils.data import Dataset


@dataclass
class AudioConfig:
    sample_rate: int = 32_000
    duration: float = 5.0
    n_fft: int = 2048
    hop_length: int = 512
    n_mels: int = 128
    f_min: float = 20.0
    f_max: float = 16_000.0
    top_db: float = 80.0

    @property
    def num_samples(self) -> int:
        return int(self.sample_rate * self.duration)


def load_taxonomy(data_dir: str | Path) -> tuple[list[str], pd.DataFrame]:
    taxonomy = pd.read_csv(Path(data_dir) / "taxonomy.csv")
    labels = taxonomy["primary_label"].astype(str).tolist()
    return labels, taxonomy


def parse_secondary_labels(value: object) -> list[str]:
    if not isinstance(value, str) or not value:
        return []
    try:
        parsed = ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return []
    if not isinstance(parsed, list):
        return []
    return [str(x) for x in parsed]


def make_target(
    labels: list[str],
    label_to_idx: dict[str, int],
    primary_weight: float = 1.0,
    secondary_weight: float = 0.4,
) -> np.ndarray:
    target = np.zeros(len(label_to_idx), dtype=np.float32)
    for i, label in enumerate(labels):
        if label in label_to_idx:
            target[label_to_idx[label]] = primary_weight if i == 0 else max(target[label_to_idx[label]], secondary_weight)
    return target


def seconds_from_hhmmss(value: str) -> float:
    hh, mm, ss = value.split(":")
    return int(hh) * 3600 + int(mm) * 60 + float(ss)


def read_audio(path: Path, cfg: AudioConfig, offset: float | None = None, random_crop: bool = False) -> torch.Tensor:
    waveform, sr = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0)
    if sr != cfg.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, cfg.sample_rate)

    n = waveform.numel()
    wanted = cfg.num_samples
    if offset is not None:
        start = int(offset * cfg.sample_rate)
    elif random_crop and n > wanted:
        start = random.randint(0, n - wanted)
    else:
        start = max(0, (n - wanted) // 2)

    clip = waveform[start : start + wanted]
    if clip.numel() < wanted:
        clip = torch.nn.functional.pad(clip, (0, wanted - clip.numel()))
    return clip.float()


class MelFrontend(torch.nn.Module):
    def __init__(self, cfg: AudioConfig):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=2.0,
            normalized=False,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=cfg.top_db)

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        spec = self.db(self.mel(waveform))
        spec = (spec + 80.0) / 80.0
        return spec.clamp(0.0, 1.0)


class BirdClefDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_dir: str | Path, labels: list[str], cfg: AudioConfig, train: bool = True):
        self.frame = frame.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.labels = labels
        self.label_to_idx = {label: idx for idx, label in enumerate(labels)}
        self.cfg = cfg
        self.train = train
        self.frontend = MelFrontend(cfg)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        path = self.data_dir / row["path"]
        offset = float(row["offset"]) if not pd.isna(row.get("offset", np.nan)) else None
        waveform = read_audio(path, self.cfg, offset=offset, random_crop=self.train and offset is None)

        if self.train:
            gain = random.uniform(0.75, 1.25)
            waveform = waveform * gain
            if random.random() < 0.25:
                waveform = waveform + torch.randn_like(waveform) * random.uniform(0.001, 0.008)

        spec = self.frontend(waveform).unsqueeze(0)
        target = torch.tensor(row["target"], dtype=torch.float32)
        return spec, target


def build_training_frame(data_dir: str | Path, use_soundscapes: bool = True) -> tuple[pd.DataFrame, list[str]]:
    data_dir = Path(data_dir)
    labels, _ = load_taxonomy(data_dir)
    label_to_idx = {label: idx for idx, label in enumerate(labels)}

    train = pd.read_csv(data_dir / "train.csv", dtype={"primary_label": str})
    rows = []
    for row in train.itertuples(index=False):
        primary = str(row.primary_label)
        secondary = parse_secondary_labels(row.secondary_labels)
        target = make_target([primary] + secondary, label_to_idx, secondary_weight=0.4)
        rows.append(
            {
                "path": f"train_audio/{row.filename}",
                "primary_label": primary,
                "target": target,
                "group": f"author:{row.author}",
                "source": "focal",
                "offset": math.nan,
            }
        )

    if use_soundscapes:
        ss_path = data_dir / "train_soundscapes_labels.csv"
        if ss_path.exists():
            soundscapes = pd.read_csv(ss_path, dtype={"primary_label": str})
            for row in soundscapes.itertuples(index=False):
                labs = [x for x in str(row.primary_label).split(";") if x]
                target = make_target(labs, label_to_idx, secondary_weight=1.0)
                rows.append(
                    {
                        "path": f"train_soundscapes/{row.filename}",
                        "primary_label": labs[0] if labs else "",
                        "target": target,
                        "group": f"soundscape:{row.filename}",
                        "source": "soundscape",
                        "offset": seconds_from_hhmmss(row.start),
                    }
                )

    frame = pd.DataFrame(rows)
    return frame, labels


def add_folds(frame: pd.DataFrame, n_splits: int = 5, seed: int = 13) -> pd.DataFrame:
    frame = frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    frame["fold"] = -1
    groups = frame["group"].fillna(frame["path"]).astype(str).values
    y = frame["primary_label"].astype(str).values
    splitter = GroupKFold(n_splits=n_splits)
    for fold, (_, valid_idx) in enumerate(splitter.split(frame, y, groups)):
        frame.loc[valid_idx, "fold"] = fold
    return frame


def soundscape_rows_for_submission(data_dir: str | Path, sample_submission: pd.DataFrame) -> list[dict[str, object]]:
    data_dir = Path(data_dir)
    rows = []
    for row_id in sample_submission["row_id"].astype(str):
        stem, end_second = row_id.rsplit("_", 1)
        end_second_i = int(end_second)
        filename = f"{stem}.ogg"
        rows.append(
            {
                "row_id": row_id,
                "path": data_dir / "test_soundscapes" / filename,
                "offset": max(0, end_second_i - 5),
            }
        )
    return rows
