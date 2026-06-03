from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchaudio
import torchvision.models as models
from tqdm.auto import tqdm


OUT_PATH = Path("/kaggle/working/submission.csv")


def find_competition_dir():
    input_root = Path("/kaggle/input")
    print("Available inputs:", [p.name for p in input_root.iterdir()])
    matches = sorted(input_root.glob("**/sample_submission.csv"))
    if not matches:
        raise FileNotFoundError("Could not find sample_submission.csv under /kaggle/input")
    return matches[0].parent


def find_checkpoint():
    matches = sorted(Path("/kaggle/input").glob("**/best.pt"))
    if not matches:
        raise FileNotFoundError("Could not find best.pt under /kaggle/input")
    return matches[0]


class AudioConfig:
    def __init__(
        self,
        sample_rate=32000,
        duration=5.0,
        n_fft=2048,
        hop_length=512,
        n_mels=128,
        f_min=20.0,
        f_max=16000.0,
        top_db=80.0,
    ):
        self.sample_rate = int(sample_rate)
        self.duration = float(duration)
        self.n_fft = int(n_fft)
        self.hop_length = int(hop_length)
        self.n_mels = int(n_mels)
        self.f_min = float(f_min)
        self.f_max = float(f_max)
        self.top_db = float(top_db)

    @property
    def num_samples(self):
        return int(self.sample_rate * self.duration)


class MelFrontend(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.f_min,
            f_max=cfg.f_max,
            power=2.0,
        )
        self.db = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=cfg.top_db)

    def forward(self, waveform):
        spec = self.db(self.mel(waveform))
        spec = (spec + 80.0) / 80.0
        return spec.clamp(0.0, 1.0)


def create_model(name, num_classes):
    name = name.lower()
    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=None)
    elif name == "efficientnet_b1":
        model = models.efficientnet_b1(weights=None)
    elif name == "efficientnet_b2":
        model = models.efficientnet_b2(weights=None)
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=None)
    else:
        raise ValueError(f"Unknown model: {name}")

    if name.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


class SpecClassifier(nn.Module):
    def __init__(self, name, num_classes):
        super().__init__()
        self.backbone = create_model(name, num_classes)

    def forward(self, x):
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)


def read_audio(path, cfg, offset):
    waveform, sr = torchaudio.load(str(path))
    waveform = waveform.mean(dim=0)
    if sr != cfg.sample_rate:
        waveform = torchaudio.functional.resample(waveform, sr, cfg.sample_rate)

    start = int(float(offset) * cfg.sample_rate)
    clip = waveform[start : start + cfg.num_samples]
    if clip.numel() < cfg.num_samples:
        clip = torch.nn.functional.pad(clip, (0, cfg.num_samples - clip.numel()))
    return clip.float()


def load_checkpoint(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


@torch.no_grad()
def main():
    data_dir = find_competition_dir()
    print(f"Using competition data directory: {data_dir}")
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    ckpt_path = find_checkpoint()
    print(f"Using checkpoint: {ckpt_path}")
    ckpt = load_checkpoint(ckpt_path)
    labels = [str(x) for x in ckpt["labels"]]
    cfg = AudioConfig(**ckpt.get("cfg", {}))
    model_name = ckpt.get("args", {}).get("model", "efficientnet_b0")

    device = torch.device("cpu")
    model = SpecClassifier(model_name, len(labels))
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    frontend = MelFrontend(cfg).to(device).eval()

    out = pd.DataFrame({"row_id": sample["row_id"].astype(str)})
    visible_audio = sorted((data_dir / "test_soundscapes").glob("*.ogg"))
    if not visible_audio:
        print("Visible run has no test_soundscapes audio; writing fallback submission for commit validation.")
        for label in labels:
            out[label] = 1.0 / max(len(labels), 1)
        out = out[sample.columns]
        out.to_csv(OUT_PATH, index=False)
        print(f"Wrote {OUT_PATH} with shape {out.shape}")
        return

    preds = []
    for row_id in tqdm(out["row_id"], desc="infer"):
        stem, end_second = row_id.rsplit("_", 1)
        audio_path = data_dir / "test_soundscapes" / f"{stem}.ogg"
        offset = max(0, int(end_second) - 5)
        waveform = read_audio(audio_path, cfg, offset)
        spec = frontend(waveform).unsqueeze(0).unsqueeze(0).to(device)
        pred = torch.sigmoid(model(spec)).squeeze(0).cpu().numpy()
        preds.append(pred)

    pred = np.stack(preds)
    for idx, label in enumerate(labels):
        out[label] = pred[:, idx]
    out = out[sample.columns]
    out.to_csv(OUT_PATH, index=False)
    print(f"Wrote {OUT_PATH} with shape {out.shape}")


if __name__ == "__main__":
    main()
