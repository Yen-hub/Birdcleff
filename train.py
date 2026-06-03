from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, WeightedRandomSampler
from tqdm import tqdm

from src.birdclef2026.data import AudioConfig, BirdClefDataset, add_folds, build_training_frame
from src.birdclef2026.model import SpecClassifier


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def macro_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true = (y_true > 0).astype(np.uint8)
    scores = []
    for i in range(y_true.shape[1]):
        col = y_true[:, i]
        if col.max() == col.min():
            continue
        scores.append(roc_auc_score(col, y_pred[:, i]))
    return float(np.mean(scores)) if scores else float("nan")


def mixup_batch(x: torch.Tensor, y: torch.Tensor, alpha: float) -> tuple[torch.Tensor, torch.Tensor]:
    if alpha <= 0:
        return x, y
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    return lam * x + (1.0 - lam) * x[idx], lam * y + (1.0 - lam) * y[idx]


def make_sampler(frame: pd.DataFrame, soundscape_boost: float = 3.0) -> WeightedRandomSampler:
    counts = frame["primary_label"].value_counts().to_dict()
    weights = []
    for row in frame.itertuples(index=False):
        weight = 1.0 / np.sqrt(max(counts.get(row.primary_label, 1), 1))
        if row.source == "soundscape":
            weight *= soundscape_boost
        weights.append(weight)
    return WeightedRandomSampler(weights=torch.as_tensor(weights, dtype=torch.double), num_samples=len(weights), replacement=True)


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, mixup: float) -> float:
    model.train()
    total = 0.0
    count = 0
    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        x, y = mixup_batch(x, y, mixup)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
            logits = model(x)
            loss = criterion(logits, y)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        total += float(loss.detach().cpu()) * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


@torch.no_grad()
def validate(model, loader, criterion, device) -> tuple[float, float]:
    model.eval()
    losses = []
    ys = []
    ps = []
    for x, y in tqdm(loader, desc="valid", leave=False):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        logits = model(x)
        loss = criterion(logits, y)
        losses.append(float(loss.detach().cpu()) * x.size(0))
        ys.append(y.cpu().numpy())
        ps.append(torch.sigmoid(logits).cpu().numpy())
    y_true = np.concatenate(ys, axis=0)
    y_pred = np.concatenate(ps, axis=0)
    return sum(losses) / len(loader.dataset), macro_auc(y_true, y_pred)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--out-dir", default="outputs")
    parser.add_argument("--model", default="efficientnet_b0", choices=["efficientnet_b0", "efficientnet_b1", "efficientnet_b2", "convnext_tiny"])
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--use-soundscapes", action="store_true")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument("--n-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--mixup", type=float, default=0.4)
    parser.add_argument("--no-balanced-sampler", action="store_true")
    parser.add_argument("--seed", type=int, default=13)
    parser.add_argument("--max-train", type=int, default=0)
    parser.add_argument("--max-valid", type=int, default=0)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AudioConfig()

    frame, labels = build_training_frame(args.data_dir, use_soundscapes=args.use_soundscapes)
    frame = add_folds(frame, n_splits=args.n_folds, seed=args.seed)
    train_df = frame[frame.fold != args.fold].reset_index(drop=True)
    valid_df = frame[frame.fold == args.fold].reset_index(drop=True)
    if args.max_train:
        train_df = train_df.sample(min(args.max_train, len(train_df)), random_state=args.seed).reset_index(drop=True)
    if args.max_valid:
        valid_df = valid_df.sample(min(args.max_valid, len(valid_df)), random_state=args.seed).reset_index(drop=True)

    run_dir = Path(args.out_dir) / f"{args.model}_fold{args.fold}"
    run_dir.mkdir(parents=True, exist_ok=True)
    frame.to_pickle(run_dir / "folds.pkl")
    pd.DataFrame({"primary_label": labels}).to_csv(run_dir / "labels.csv", index=False)

    train_ds = BirdClefDataset(train_df, args.data_dir, labels, cfg, train=True)
    valid_ds = BirdClefDataset(valid_df, args.data_dir, labels, cfg, train=False)
    sampler = None if args.no_balanced_sampler else make_sampler(train_df)
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=True,
    )
    valid_loader = DataLoader(valid_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    model = SpecClassifier(args.model, len(labels), pretrained=args.pretrained).to(device)
    criterion = torch.nn.BCEWithLogitsLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    best_auc = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, args.mixup)
        valid_loss, valid_auc = validate(model, valid_loader, criterion, device)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, "valid_loss": valid_loss, "valid_auc": valid_auc}
        history.append(row)
        print(json.dumps(row, sort_keys=True))
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        if valid_auc > best_auc:
            best_auc = valid_auc
            torch.save(
                {
                    "model": model.state_dict(),
                    "labels": labels,
                    "args": vars(args),
                    "cfg": vars(cfg),
                    "valid_auc": valid_auc,
                },
                run_dir / "best.pt",
            )

    print(f"best_valid_auc={best_auc:.6f}")


if __name__ == "__main__":
    main()
