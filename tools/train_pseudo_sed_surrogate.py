#!/usr/bin/env python3
"""Train a SED surrogate with hard labels + anchor soft pseudo labels."""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
TOOLS = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from src.birdclef2026.data import (  # noqa: E402
    AudioConfig,
    BirdClefDataset,
    add_folds,
    build_training_frame,
    make_target,
    read_audio,
    seconds_from_hhmmss,
)
from src.birdclef2026.model import SpecClassifier  # noqa: E402
from pseudo_sed_common import assign_soundscape_fold, load_label_cols, load_truth, macro_auc  # noqa: E402


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class PseudoWindowDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, data_dir: Path, labels: list[str], cfg: AudioConfig):
        self.frame = frame.reset_index(drop=True)
        self.data_dir = data_dir
        self.labels = labels
        self.label_to_idx = {label: idx for idx, label in enumerate(labels)}
        self.cfg = cfg
        from src.birdclef2026.data import MelFrontend

        self.frontend = MelFrontend(cfg)

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.frame.iloc[idx]
        path = self.data_dir / "train_soundscapes" / str(row["filename"])
        end_sec = int(row["end_sec"])
        offset = max(0.0, float(end_sec - 5))
        waveform = read_audio(path, self.cfg, offset=offset, random_crop=False)
        spec = self.frontend(waveform).unsqueeze(0)
        target = torch.zeros(len(self.labels), dtype=torch.float32)
        label = str(row["label"])
        if label in self.label_to_idx:
            target[self.label_to_idx[label]] = float(row["sed_target"])
        return spec, target


class CombinedDataset(Dataset):
    def __init__(self, parts: list[Dataset]):
        self.parts = parts
        self.offsets = np.cumsum([0] + [len(p) for p in parts])

    def __len__(self) -> int:
        return int(self.offsets[-1])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        part_idx = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        local_idx = idx - int(self.offsets[part_idx])
        return self.parts[part_idx][local_idx]


def collate_batch(batch):
    xs, ys = zip(*batch)
    return torch.stack(xs, dim=0), torch.stack(ys, dim=0)


def build_hard_soundscape_frame(
    labels_path: Path,
    label_cols: list[str],
    *,
    exclude_folds: set[int],
    n_folds: int,
) -> pd.DataFrame:
    label_to_idx = {label: idx for idx, label in enumerate(label_cols)}
    labels = pd.read_csv(labels_path, dtype={"primary_label": str})
    rows = []
    for row in labels.itertuples(index=False):
        stem = Path(str(row.filename)).stem
        end_second = seconds_from_hhmmss(str(row.end))
        row_id = f"{stem}_{end_second}"
        fold = assign_soundscape_fold(row_id, n_folds)
        if fold in exclude_folds:
            continue
        labs = [x for x in str(row.primary_label).split(";") if x]
        target = make_target(labs, label_to_idx, secondary_weight=1.0)
        rows.append(
            {
                "path": f"train_soundscapes/{row.filename}",
                "primary_label": labs[0] if labs else "",
                "target": target,
                "group": f"soundscape:{row.filename}",
                "source": "soundscape",
                "offset": seconds_from_hhmmss(str(row.start)),
            }
        )
    return pd.DataFrame(rows)


@torch.inference_mode()
def predict_rows(
    model: nn.Module,
    row_ids: list[str],
    labels: list[str],
    data_dir: Path,
    cfg: AudioConfig,
    device: torch.device,
    batch_size: int = 32,
) -> pd.DataFrame:
    from src.birdclef2026.data import MelFrontend

    frontend = MelFrontend(cfg).eval()
    model.eval()
    specs: list[torch.Tensor] = []
    valid_ids: list[str] = []
    for row_id in row_ids:
        stem, end_second = row_id.rsplit("_", 1)
        path = data_dir / "train_soundscapes" / f"{stem}.ogg"
        if not path.exists():
            continue
        offset = max(0.0, float(int(end_second) - 5))
        waveform = read_audio(path, cfg, offset=offset, random_crop=False)
        spec = frontend(waveform).unsqueeze(0)
        specs.append(spec)
        valid_ids.append(row_id)
    if not specs:
        return pd.DataFrame(columns=["row_id", *labels])

    probs = []
    for start in range(0, len(specs), batch_size):
        batch = torch.cat(specs[start : start + batch_size], dim=0).unsqueeze(1).to(device)
        logits = model(batch)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    pred = np.concatenate(probs, axis=0)
    out = pd.DataFrame({"row_id": valid_ids})
    for i, label in enumerate(labels):
        out[label] = pred[:, i]
    return out.set_index("row_id")


def train_fold(args, target_fold: int, device: torch.device) -> dict[str, object]:
    cfg = AudioConfig()
    label_cols = load_label_cols(args.sample)
    frame, labels = build_training_frame(args.data_dir, use_soundscapes=False)
    frame = add_folds(frame, n_splits=args.n_folds, seed=args.seed)
    focal_train = frame[frame.fold != target_fold].reset_index(drop=True)

    hard_ss = build_hard_soundscape_frame(
        args.labels,
        label_cols,
        exclude_folds={target_fold},
        n_folds=args.n_folds,
    )
    pseudo_df = pd.read_csv(args.pseudo_manifest)
    pseudo_df = pseudo_df[pseudo_df["fold"] != target_fold].copy()
    if args.max_pseudo_rows > 0 and len(pseudo_df) > args.max_pseudo_rows:
        pseudo_df = pseudo_df.sample(args.max_pseudo_rows, random_state=args.seed).reset_index(drop=True)

    focal_ds = BirdClefDataset(focal_train, args.data_dir, labels, cfg, train=True)
    hard_ds = BirdClefDataset(hard_ss, args.data_dir, labels, cfg, train=True) if len(hard_ss) else None
    pseudo_ds = PseudoWindowDataset(pseudo_df, args.data_dir, labels, cfg) if len(pseudo_df) else None
    parts = [focal_ds]
    if hard_ds is not None:
        parts.append(hard_ds)
    if pseudo_ds is not None:
        parts.append(pseudo_ds)
    train_ds = CombinedDataset(parts)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        collate_fn=collate_batch,
        drop_last=len(train_ds) >= args.batch_size,
    )

    model = SpecClassifier(args.model, len(labels), pretrained=args.pretrained).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler(device.type, enabled=device.type == "cuda")

    steps = min(args.steps_per_epoch, max(1, len(train_loader)))
    best_loss = float("inf")
    out_dir = args.out_dir / f"fold{target_fold}"
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "best.pt"

    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        loader_iter = iter(train_loader)
        for _ in range(steps):
            try:
                x, y = next(loader_iter)
            except StopIteration:
                loader_iter = iter(train_loader)
                x, y = next(loader_iter)
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            loss_total += float(loss.detach().cpu())
        avg_loss = loss_total / steps
        print(f"fold={target_fold} epoch={epoch} train_loss={avg_loss:.5f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(
                {
                    "model": model.state_dict(),
                    "labels": labels,
                    "args": vars(args),
                    "cfg": vars(cfg),
                    "target_fold": target_fold,
                    "train_loss": avg_loss,
                },
                ckpt_path,
            )

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    truth = load_truth(args.sample, args.labels)
    holdout_ids = [rid for rid in truth.index if assign_soundscape_fold(rid, args.n_folds) == target_fold]
    pred = predict_rows(model, holdout_ids, labels, args.data_dir, cfg, device, args.batch_size)
    pred.to_csv(out_dir / "holdout_predictions.csv")
    return {"fold": target_fold, "holdout_rows": len(pred), "checkpoint": str(ckpt_path)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default=Path("data/raw"), type=Path)
    parser.add_argument("--sample", default=Path("data/raw/sample_submission.csv"), type=Path)
    parser.add_argument("--labels", default=Path("data/raw/train_soundscapes_labels.csv"), type=Path)
    parser.add_argument("--pseudo-manifest", default=Path("reports/pseudo_sed/pseudo_manifest.csv"), type=Path)
    parser.add_argument("--proto", default=Path("kaggle_kernel_pcen_fulltrain_validation_luciayen_output_v1/submission_protossm.csv"), type=Path)
    parser.add_argument("--out-dir", default=Path("reports/pseudo_sed/training"), type=Path)
    parser.add_argument("--model", default="efficientnet_b0")
    parser.add_argument("--pretrained", action="store_true")
    parser.add_argument("--folds", default="0,1,2,3,4")
    parser.add_argument("--n-folds", default=5, type=int)
    parser.add_argument("--epochs", default=4, type=int)
    parser.add_argument("--steps-per-epoch", default=400, type=int)
    parser.add_argument("--batch-size", default=24, type=int)
    parser.add_argument("--num-workers", default=0, type=int)
    parser.add_argument("--lr", default=2e-4, type=float)
    parser.add_argument("--weight-decay", default=1e-4, type=float)
    parser.add_argument("--seed", default=13, type=int)
    parser.add_argument("--proto-weight", default=0.55, type=float)
    parser.add_argument("--max-pseudo-rows", default=0, type=int)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        args.epochs = 1
        args.steps_per_epoch = 20
        args.max_pseudo_rows = 256

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_folds = [int(x) for x in args.folds.split(",") if x.strip()]
    summaries = []
    for fold in target_folds:
        summaries.append(train_fold(args, fold, device))

    label_cols = load_label_cols(args.sample)
    truth = load_truth(args.sample, args.labels)
    proto = pd.read_csv(args.proto)
    proto["row_id"] = proto["row_id"].astype(str)
    proto = proto.set_index("row_id")[label_cols]

    oof_parts = []
    for fold in target_folds:
        pred_path = args.out_dir / f"fold{fold}" / "holdout_predictions.csv"
        if pred_path.exists():
            oof_parts.append(pd.read_csv(pred_path).set_index("row_id"))
    if not oof_parts:
        raise SystemExit("No holdout predictions produced")
    sed_oof = pd.concat(oof_parts).sort_index()
    sed_oof = sed_oof.reindex(truth.index).dropna(how="all")
    proto_oof = proto.reindex(sed_oof.index)
    common = truth.index.intersection(sed_oof.index).intersection(proto_oof.index)

    proto_rank = proto_oof.loc[common].rank(axis=0, method="average", pct=True)
    sed_rank = sed_oof.loc[common].rank(axis=0, method="average", pct=True)
    w = float(args.proto_weight)
    anchor = (w * proto_rank + (1.0 - w) * sed_rank).astype(np.float32)
    candidate = anchor.copy()

    anchor_sed = pd.read_csv(args.proto.parent / "submission_sed.csv")
    anchor_sed["row_id"] = anchor_sed["row_id"].astype(str)
    anchor_sed = anchor_sed.set_index("row_id")[label_cols]
    anchor_sed_oof = anchor_sed.reindex(common)
    anchor_sed_rank = anchor_sed_oof.rank(axis=0, method="average", pct=True)
    baseline = (w * proto_rank + (1.0 - w) * anchor_sed_rank).astype(np.float32)

    cand_auc, cand_per = macro_auc(truth, candidate, label_cols)
    base_auc, base_per = macro_auc(truth, baseline, label_cols)
    delta = cand_auc - base_auc

    args.out_dir.mkdir(parents=True, exist_ok=True)
    candidate.loc[common].reset_index().to_csv(args.out_dir / "oof_candidate_blend.csv", index=False)
    baseline.loc[common].reset_index().to_csv(args.out_dir / "oof_baseline_blend.csv", index=False)
    cand_per.to_csv(args.out_dir / "candidate_per_label_auc.csv", index=False)
    base_per.to_csv(args.out_dir / "baseline_per_label_auc.csv", index=False)
    merged = cand_per.merge(base_per, on="label", suffixes=("_candidate", "_baseline"), how="outer")
    merged["delta"] = merged["auc_candidate"] - merged["auc_baseline"]
    merged.to_csv(args.out_dir / "per_label_delta.csv", index=False)

    summary = {
        "candidate_macro_auc": cand_auc,
        "baseline_macro_auc": base_auc,
        "delta_macro_auc": delta,
        "folds": summaries,
        "gate_pass": bool(delta >= 0.003),
    }
    (args.out_dir / "oof_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
