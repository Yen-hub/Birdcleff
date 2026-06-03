from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from validate_soundscape_predictions import build_truth, row_metadata

ROW_RE = re.compile(
    r"^(?P<prefix>BC2026_Train_(?P<file_id>\d+)_S(?P<site>\d+)_(?P<date>\d{8})_(?P<time>\d{6}))_(?P<end>\d+)$"
)


def load_label_cols(sample_path: Path) -> list[str]:
    sample = pd.read_csv(sample_path)
    return [c for c in sample.columns if c != "row_id"]


def load_branch(path: Path, label_cols: list[str]) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["row_id"] = df["row_id"].astype(str)
    missing = [c for c in label_cols if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing[:5]}")
    return df.set_index("row_id")[label_cols].astype(np.float32)


def rank_blend(proto: pd.DataFrame, sed: pd.DataFrame, proto_weight: float) -> pd.DataFrame:
    common = proto.index.intersection(sed.index)
    proto_rank = proto.loc[common].rank(axis=0, method="average", pct=True).astype(np.float32)
    sed_rank = sed.loc[common].rank(axis=0, method="average", pct=True).astype(np.float32)
    w = float(proto_weight)
    return (w * proto_rank + (1.0 - w) * sed_rank).clip(0.0, 1.0)


def assign_soundscape_fold(row_id: str, n_folds: int = 5) -> int:
    m = ROW_RE.match(row_id)
    key = m.group("prefix") if m else row_id
    return sum(ord(c) for c in key) % n_folds


def parse_row_id(row_id: str) -> dict[str, object]:
    m = ROW_RE.match(row_id)
    if not m:
        return {"row_id": row_id, "filename": None, "end_sec": None, "window_idx": None}
    end_sec = int(m.group("end"))
    stem = m.group("prefix")
    return {
        "row_id": row_id,
        "file_stem": stem,
        "filename": f"{stem}.ogg",
        "end_sec": end_sec,
        "window_idx": max(0, end_sec // 5 - 1),
    }


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    if y_true.max() == y_true.min():
        return float("nan")
    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(y_score), dtype=np.float64)
    n_pos = float(y_true.sum())
    n_neg = float(len(y_true) - n_pos)
    sum_ranks_pos = ranks[y_true.astype(bool)].sum()
    return float((sum_ranks_pos - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def macro_auc(truth: pd.DataFrame, pred: pd.DataFrame, label_cols: list[str]) -> tuple[float, pd.DataFrame]:
    common = truth.index.intersection(pred.index)
    per_label: list[dict[str, object]] = []
    scores: list[float] = []
    for label in label_cols:
        y = truth.loc[common, label].to_numpy(np.uint8)
        if y.max() == y.min():
            continue
        p = pred.loc[common, label].to_numpy(np.float64)
        auc = binary_auc(y, p)
        if np.isfinite(auc):
            scores.append(auc)
            per_label.append({"label": label, "auc": auc, "positives": int(y.sum())})
    macro = float(np.mean(scores)) if scores else float("nan")
    return macro, pd.DataFrame(per_label)


def load_truth(sample_path: Path, labels_path: Path) -> pd.DataFrame:
    label_cols = load_label_cols(sample_path)
    return build_truth(labels_path, label_cols)
