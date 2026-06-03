from __future__ import annotations

import argparse
import ast
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from torch import nn
from torch.utils.data import DataLoader, Dataset

from model import G124LikeEffV2S


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args():
    p = argparse.ArgumentParser(description="Train first pseudo-tuned G124-like fold sidecar")
    p.add_argument("--sample-submission", required=True)
    p.add_argument("--train-csv", required=True)
    p.add_argument("--train-audio-dir", required=True)
    p.add_argument("--soundscape-dir", required=True)
    p.add_argument("--pseudo-manifest", required=True)
    p.add_argument("--init-checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--target-fold", type=int, default=1)
    p.add_argument("--n-folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--steps-per-epoch", type=int, default=200)
    p.add_argument("--focal-batch-size", type=int, default=44)
    p.add_argument("--pseudo-batch-size", type=int, default=20)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--pseudo-loss-weight", type=float, default=0.30)
    p.add_argument("--secondary-label-weight", type=float, default=0.50)
    p.add_argument("--window-seconds", type=float, default=5.0)
    p.add_argument("--sample-rate", type=int, default=32000)
    p.add_argument("--n-fft", type=int, default=2048)
    p.add_argument("--hop-length", type=int, default=512)
    p.add_argument("--n-mels", type=int, default=128)
    p.add_argument("--f-min", type=int, default=20)
    p.add_argument("--f-max", type=int, default=16000)
    p.add_argument("--top-db", type=float, default=80.0)
    p.add_argument("--norm-mode", choices=["zscore", "db01"], default="zscore")
    p.add_argument("--freeze-bn", action="store_true")
    p.add_argument("--freeze-stem", action="store_true")
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--max-focal-rows", type=int, default=0)
    p.add_argument("--max-pseudo-rows", type=int, default=0)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def load_labels(sample_submission: Path) -> list[str]:
    sample = pd.read_csv(sample_submission)
    return sample.columns[1:].tolist()


def build_mel(cfg) -> tuple[torchaudio.transforms.MelSpectrogram, torchaudio.transforms.AmplitudeToDB]:
    mel = torchaudio.transforms.MelSpectrogram(
        sample_rate=cfg.sample_rate,
        n_fft=cfg.n_fft,
        hop_length=cfg.hop_length,
        n_mels=cfg.n_mels,
        f_min=cfg.f_min,
        f_max=cfg.f_max,
        power=2.0,
    )
    to_db = torchaudio.transforms.AmplitudeToDB(top_db=cfg.top_db)
    return mel, to_db


def waveform_to_model_input(
    wav: torch.Tensor,
    *,
    mel,
    to_db,
    norm_mode: str,
    top_db: float,
) -> torch.Tensor:
    spec = mel(wav.unsqueeze(0))
    spec = to_db(spec)
    if norm_mode == "zscore":
        mean = spec.mean(dim=(1, 2), keepdim=True)
        std = spec.std(dim=(1, 2), keepdim=True).clamp_min(1e-6)
        spec = (spec - mean) / std
    else:
        spec = ((spec + top_db) / top_db).clamp(0.0, 1.0)
    return spec.unsqueeze(0)


def load_mono_resampled(path: Path, target_sr: int) -> torch.Tensor:
    y, sr0 = sf.read(str(path), dtype="float32", always_2d=False)
    if isinstance(y, np.ndarray) and y.ndim == 2:
        y = y.mean(axis=1)
    x = torch.from_numpy(y)
    if sr0 != target_sr:
        x = torchaudio.functional.resample(x, sr0, target_sr)
    return x


def parse_secondary_labels(val: str) -> list[str]:
    if pd.isna(val):
        return []
    try:
        out = ast.literal_eval(val)
        if isinstance(out, list):
            return [str(x).strip() for x in out if str(x).strip()]
    except Exception:
        pass
    txt = str(val).strip()
    if txt.startswith("[") and txt.endswith("]"):
        txt = txt[1:-1]
    return [t.strip().strip("'").strip('"') for t in txt.split(",") if t.strip()]


def assign_fold_by_filename(filename: str, n_folds: int) -> int:
    return sum(ord(c) for c in filename) % n_folds


class FocalAudioDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        train_audio_dir: Path,
        labels: list[str],
        cfg,
        strong_aug: bool,
    ):
        self.df = df.reset_index(drop=True)
        self.train_audio_dir = train_audio_dir
        self.labels = labels
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.cfg = cfg
        self.strong_aug = strong_aug
        self.window_samples = int(cfg.sample_rate * cfg.window_seconds)
        self.mel, self.to_db = build_mel(cfg)

    def __len__(self):
        return len(self.df)

    def _random_crop(self, x: torch.Tensor) -> torch.Tensor:
        if x.numel() < self.window_samples:
            x = F.pad(x, (0, self.window_samples - x.numel()))
        if x.numel() == self.window_samples:
            return x
        start = random.randint(0, x.numel() - self.window_samples)
        return x[start:start + self.window_samples]

    def _augment(self, x: torch.Tensor) -> torch.Tensor:
        if not self.strong_aug:
            return x
        # lightweight but real augmentation for focal only
        gain = random.uniform(0.85, 1.15)
        x = x * gain
        if random.random() < 0.35:
            noise = torch.randn_like(x) * x.std().clamp_min(1e-4) * random.uniform(0.01, 0.05)
            x = x + noise
        return x.clamp(-1.0, 1.0)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_mono_resampled(self.train_audio_dir / str(row["filename"]), self.cfg.sample_rate)
        wav = self._random_crop(wav)
        wav = self._augment(wav)
        x = waveform_to_model_input(wav, mel=self.mel, to_db=self.to_db, norm_mode=self.cfg.norm_mode, top_db=self.cfg.top_db)
        y = torch.zeros(len(self.labels), dtype=torch.float32)
        primary = str(row["primary_label"])
        if primary in self.label2idx:
            y[self.label2idx[primary]] = 1.0
        for sec in parse_secondary_labels(row.get("secondary_labels", "")):
            if sec in self.label2idx:
                y[self.label2idx[sec]] = max(float(y[self.label2idx[sec]]), float(self.cfg.secondary_label_weight))
        return x, y


class PseudoSoundscapeDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        *,
        soundscape_dir: Path,
        labels: list[str],
        cfg,
    ):
        self.df = df.reset_index(drop=True)
        self.soundscape_dir = soundscape_dir
        self.labels = labels
        self.label2idx = {l: i for i, l in enumerate(labels)}
        self.cfg = cfg
        self.window_samples = int(cfg.sample_rate * cfg.window_seconds)
        self.mel, self.to_db = build_mel(cfg)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        wav = load_mono_resampled(self.soundscape_dir / str(row["filename"]), self.cfg.sample_rate)
        start = int(row["window_idx"]) * self.window_samples
        end = start + self.window_samples
        if wav.numel() < end:
            wav = F.pad(wav, (0, end - wav.numel()))
        chunk = wav[start:end]
        x = waveform_to_model_input(chunk, mel=self.mel, to_db=self.to_db, norm_mode=self.cfg.norm_mode, top_db=self.cfg.top_db)
        y = torch.zeros(len(self.labels), dtype=torch.float32)
        label = str(row["label"])
        if label in self.label2idx:
            y[self.label2idx[label]] = float(row["anchor_prob"])
        return x, y


def collate_batch(batch):
    xs, ys = zip(*batch)
    return torch.cat(xs, dim=0), torch.stack(ys, dim=0)


def freeze_batchnorm(module: nn.Module) -> None:
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def maybe_freeze_stem(model: G124LikeEffV2S) -> None:
    for name, param in model.bb.named_parameters():
        if name.startswith("conv_stem") or name.startswith("bn1"):
            param.requires_grad = False


@dataclass
class EpochStats:
    train_loss: float
    focal_loss: float
    pseudo_loss: float
    val_loss: float


def run_epoch(model, optimizer, focal_loader, pseudo_loader, cfg, device):
    model.train()
    if cfg.freeze_bn:
        freeze_batchnorm(model)

    criterion = nn.BCEWithLogitsLoss()
    focal_iter = iter(focal_loader)
    pseudo_iter = iter(pseudo_loader)
    loss_total = loss_focal_total = loss_pseudo_total = 0.0

    for _ in range(cfg.steps_per_epoch):
        try:
            x_focal, y_focal = next(focal_iter)
        except StopIteration:
            focal_iter = iter(focal_loader)
            x_focal, y_focal = next(focal_iter)

        try:
            x_pseudo, y_pseudo = next(pseudo_iter)
        except StopIteration:
            pseudo_iter = iter(pseudo_loader)
            x_pseudo, y_pseudo = next(pseudo_iter)

        x = torch.cat([x_focal, x_pseudo], dim=0).to(device)
        y_focal = y_focal.to(device)
        y_pseudo = y_pseudo.to(device)

        logits = model(x)
        logits_focal = logits[: len(x_focal)]
        logits_pseudo = logits[len(x_focal) :]

        loss_focal = criterion(logits_focal, y_focal)
        loss_pseudo = criterion(logits_pseudo, y_pseudo)
        loss = (1.0 - cfg.pseudo_loss_weight) * loss_focal + cfg.pseudo_loss_weight * loss_pseudo

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        loss_total += float(loss.item())
        loss_focal_total += float(loss_focal.item())
        loss_pseudo_total += float(loss_pseudo.item())

    steps = float(cfg.steps_per_epoch)
    return loss_total / steps, loss_focal_total / steps, loss_pseudo_total / steps


@torch.inference_mode()
def evaluate(model, focal_val_loader, pseudo_val_loader, device):
    model.eval()
    criterion = nn.BCEWithLogitsLoss()
    losses = []
    for loader in [focal_val_loader, pseudo_val_loader]:
        for x, y in loader:
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
    return float(np.mean(losses)) if losses else float("nan")


def main():
    args = parse_args()
    seed_everything(7177)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(Path(args.sample_submission))

    train_df = pd.read_csv(args.train_csv)
    train_df["fold"] = train_df["filename"].astype(str).map(lambda x: assign_fold_by_filename(x, args.n_folds))
    pseudo_df = pd.read_csv(args.pseudo_manifest)

    if args.max_focal_rows > 0:
        train_df = train_df.head(args.max_focal_rows).copy()
    if args.max_pseudo_rows > 0:
        pseudo_df = pseudo_df.head(args.max_pseudo_rows).copy()
    if args.smoke_test:
        args.epochs = 1
        args.steps_per_epoch = min(args.steps_per_epoch, 3)
        train_df = train_df.head(128).copy()
        pseudo_df = pseudo_df.head(64).copy()

    focal_train = train_df[train_df["fold"] != args.target_fold].copy()
    focal_val = train_df[train_df["fold"] == args.target_fold].copy()
    pseudo_train = pseudo_df[pseudo_df["fold"] != args.target_fold].copy()
    pseudo_val = pseudo_df[pseudo_df["fold"] == args.target_fold].copy()

    focal_train_ds = FocalAudioDataset(focal_train, train_audio_dir=Path(args.train_audio_dir), labels=labels, cfg=args, strong_aug=True)
    focal_val_ds = FocalAudioDataset(focal_val, train_audio_dir=Path(args.train_audio_dir), labels=labels, cfg=args, strong_aug=False)
    pseudo_train_ds = PseudoSoundscapeDataset(pseudo_train, soundscape_dir=Path(args.soundscape_dir), labels=labels, cfg=args)
    pseudo_val_ds = PseudoSoundscapeDataset(pseudo_val, soundscape_dir=Path(args.soundscape_dir), labels=labels, cfg=args)

    focal_train_loader = DataLoader(focal_train_ds, batch_size=args.focal_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_batch, drop_last=True)
    pseudo_train_loader = DataLoader(pseudo_train_ds, batch_size=args.pseudo_batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=collate_batch, drop_last=True)
    focal_val_loader = DataLoader(focal_val_ds, batch_size=max(1, args.focal_batch_size // 2), shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch)
    pseudo_val_loader = DataLoader(pseudo_val_ds, batch_size=max(1, args.pseudo_batch_size // 2), shuffle=False, num_workers=args.num_workers, collate_fn=collate_batch)

    device = torch.device(args.device)
    payload = torch.load(args.init_checkpoint, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model = G124LikeEffV2S(n_classes=len(labels))
    model.load_state_dict(state, strict=True)
    if args.freeze_stem:
        maybe_freeze_stem(model)
    if args.freeze_bn:
        freeze_batchnorm(model)
    model.to(device)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=args.weight_decay)

    history: list[dict] = []
    best_val = float("inf")
    best_path = out_dir / f"g124_like_fold{args.target_fold}_pseudo_best.pth"

    for epoch in range(1, args.epochs + 1):
        tr, tr_focal, tr_pseudo = run_epoch(model, optimizer, focal_train_loader, pseudo_train_loader, args, device)
        val = evaluate(model, focal_val_loader, pseudo_val_loader, device)
        history.append({
            "epoch": epoch,
            "train_loss": tr,
            "train_focal_loss": tr_focal,
            "train_pseudo_loss": tr_pseudo,
            "val_loss": val,
        })
        print(f"epoch={epoch} train={tr:.5f} focal={tr_focal:.5f} pseudo={tr_pseudo:.5f} val={val:.5f}")
        if val < best_val:
            best_val = val
            torch.save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch,
                    "val_loss": val,
                    "labels": labels,
                    "config": vars(args),
                },
                best_path,
            )
            print(f"saved {best_path}")

    pd.DataFrame(history).to_csv(out_dir / "train_history.csv", index=False)
    summary = {
        "target_fold": args.target_fold,
        "best_val_loss": best_val,
        "labels": len(labels),
        "focal_train_rows": len(focal_train),
        "focal_val_rows": len(focal_val),
        "pseudo_train_rows": len(pseudo_train),
        "pseudo_val_rows": len(pseudo_val),
        "pseudo_loss_weight": args.pseudo_loss_weight,
        "freeze_bn": args.freeze_bn,
        "freeze_stem": args.freeze_stem,
        "best_checkpoint": str(best_path),
    }
    (out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
