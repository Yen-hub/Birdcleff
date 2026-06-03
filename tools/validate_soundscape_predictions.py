#!/usr/bin/env python3
"""Local validation harness for BirdCLEF 2026 soundscape dry-run outputs.

The public leaderboard has become a poor debugging signal. This script evaluates
prediction CSVs against the labeled train soundscape windows, grouped by
soundscape/site/date/hour and by taxonomy stress slices.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


ROW_RE = re.compile(
    r"^(?P<prefix>BC2026_Train_(?P<file_id>\d+)_S(?P<site>\d+)_(?P<date>\d{8})_(?P<time>\d{6}))_(?P<end>\d+)$"
)


@dataclass(frozen=True)
class EvalResult:
    candidate: str
    path: str
    rows: int
    labels_with_pos: int
    labels_with_auc: int
    auc: float
    cmap: float
    coverage: float
    min_pred: float
    max_pred: float
    mean_pred: float
    std_pred: float


def _time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def _hour_bin(hour: int) -> str:
    if hour >= 22 or hour <= 5:
        return "night"
    if hour <= 9:
        return "dawn"
    if hour <= 17:
        return "day"
    return "dusk"


def row_metadata(row_ids: pd.Series) -> pd.DataFrame:
    records = []
    for rid in row_ids.astype(str):
        m = ROW_RE.match(rid)
        if not m:
            records.append(
                {
                    "row_id": rid,
                    "soundscape": None,
                    "site": None,
                    "date": None,
                    "hour": np.nan,
                    "hour_bin": None,
                    "end_second": np.nan,
                }
            )
            continue
        hour = int(m.group("time")[:2])
        records.append(
            {
                "row_id": rid,
                "soundscape": m.group("prefix"),
                "site": f"S{m.group('site')}",
                "date": m.group("date"),
                "hour": hour,
                "hour_bin": _hour_bin(hour),
                "end_second": int(m.group("end")),
            }
        )
    return pd.DataFrame(records)


def build_truth(labels_path: Path, label_cols: list[str]) -> pd.DataFrame:
    labels = pd.read_csv(labels_path)
    col_pos = {label: i for i, label in enumerate(label_cols)}
    rows: dict[str, np.ndarray] = {}

    for row in labels.itertuples(index=False):
        stem = Path(str(row.filename)).stem
        end_second = _time_to_seconds(str(row.end))
        row_id = f"{stem}_{end_second}"
        target = rows.setdefault(row_id, np.zeros(len(label_cols), dtype=np.uint8))
        for label in str(row.primary_label).split(";"):
            label = label.strip()
            idx = col_pos.get(label)
            if idx is not None:
                target[idx] = 1

    truth = pd.DataFrame.from_dict(rows, orient="index", columns=label_cols)
    truth.index.name = "row_id"
    return truth.sort_index()


def average_precision(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    positives = int(y_true.sum())
    if positives == 0:
        return math.nan

    order = np.argsort(-y_score, kind="mergesort")
    sorted_true = y_true[order]
    tp = np.cumsum(sorted_true)
    rank = np.arange(1, len(sorted_true) + 1)
    precision = tp / rank
    return float((precision * sorted_true).sum() / positives)


def cmap_score(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, int]:
    scores = []
    for j in range(y_true.shape[1]):
        ap = average_precision(y_true[:, j], y_score[:, j])
        if not math.isnan(ap):
            scores.append(ap)
    if not scores:
        return math.nan, 0
    return float(np.mean(scores)), len(scores)


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = np.asarray(y_true, dtype=np.uint8)
    y_score = np.asarray(y_score, dtype=np.float64)
    positives = int(y_true.sum())
    negatives = int(len(y_true) - positives)
    if positives == 0 or negatives == 0:
        return math.nan

    ranks = pd.Series(y_score).rank(method="average").to_numpy(np.float64)
    pos_rank_sum = float(ranks[y_true == 1].sum())
    auc = (pos_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc)


def auc_score(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, int]:
    scores = []
    for j in range(y_true.shape[1]):
        auc = binary_auc(y_true[:, j], y_score[:, j])
        if not math.isnan(auc):
            scores.append(auc)
    if not scores:
        return math.nan, 0
    return float(np.mean(scores)), len(scores)


def load_prediction(path: Path, label_cols: list[str]) -> pd.DataFrame:
    pred = pd.read_csv(path)
    if "row_id" not in pred.columns:
        raise ValueError(f"{path}: missing row_id")
    pred["row_id"] = pred["row_id"].astype(str)
    if pred["row_id"].duplicated().any():
        raise ValueError(f"{path}: duplicate row_id")
    missing = [c for c in label_cols if c not in pred.columns]
    if missing:
        raise ValueError(f"{path}: missing label columns {missing[:5]}")
    pred = pred.set_index("row_id")[label_cols]
    values = pred.to_numpy(np.float32)
    if not np.isfinite(values).all():
        raise ValueError(f"{path}: non-finite predictions")
    return pred


def evaluate_candidate(path: Path, truth: pd.DataFrame, label_cols: list[str]) -> tuple[EvalResult | None, pd.DataFrame]:
    pred = load_prediction(path, label_cols)
    common = truth.index.intersection(pred.index)
    if len(common) == 0:
        return None, pd.DataFrame()

    y_true = truth.loc[common, label_cols].to_numpy(np.uint8)
    y_score = pred.loc[common, label_cols].to_numpy(np.float32)
    auc, n_auc_labels = auc_score(y_true, y_score)
    score, n_labels = cmap_score(y_true, y_score)
    values = y_score.astype(np.float32)
    result = EvalResult(
        candidate=path.parent.name + "/" + path.name,
        path=str(path),
        rows=len(common),
        labels_with_pos=n_labels,
        labels_with_auc=n_auc_labels,
        auc=auc,
        cmap=score,
        coverage=float(len(common) / len(truth)),
        min_pred=float(values.min()),
        max_pred=float(values.max()),
        mean_pred=float(values.mean()),
        std_pred=float(values.std()),
    )
    return result, pd.DataFrame({"row_id": common})


def slice_scores(
    candidate: str,
    pred: pd.DataFrame,
    truth: pd.DataFrame,
    meta: pd.DataFrame,
    label_cols: list[str],
    taxonomy: pd.DataFrame,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    common = truth.index.intersection(pred.index)
    if len(common) == 0:
        return rows

    aligned_meta = meta.set_index("row_id").loc[common]
    y_true_all = truth.loc[common, label_cols]
    y_score_all = pred.loc[common, label_cols]

    for group_col in ["site", "date", "hour_bin", "soundscape"]:
        for group_value, idx in aligned_meta.groupby(group_col, dropna=True).groups.items():
            if len(idx) < 3:
                continue
            y_true = y_true_all.loc[idx].to_numpy(np.uint8)
            y_score = y_score_all.loc[idx].to_numpy(np.float32)
            auc, n_auc_labels = auc_score(y_true, y_score)
            score, n_labels = cmap_score(y_true, y_score)
            if n_labels == 0 or math.isnan(score):
                continue
            rows.append(
                {
                    "candidate": candidate,
                    "slice_type": group_col,
                    "slice": str(group_value),
                    "rows": int(len(idx)),
                    "labels_with_pos": int(n_labels),
                    "labels_with_auc": int(n_auc_labels),
                    "auc": float(auc),
                    "cmap": float(score),
                }
            )

    tax_map = taxonomy.set_index("primary_label")["class_name"].to_dict()
    class_to_cols: dict[str, list[str]] = {}
    for col in label_cols:
        class_to_cols.setdefault(str(tax_map.get(col, "unknown")), []).append(col)
    for class_name, cols in class_to_cols.items():
        y_true = y_true_all[cols].to_numpy(np.uint8)
        if int(y_true.sum()) == 0:
            continue
        y_score = y_score_all[cols].to_numpy(np.float32)
        auc, n_auc_labels = auc_score(y_true, y_score)
        score, n_labels = cmap_score(y_true, y_score)
        if n_labels == 0 or math.isnan(score):
            continue
        rows.append(
            {
                "candidate": candidate,
                "slice_type": "taxonomy_class",
                "slice": class_name,
                "rows": int(len(common)),
                "labels_with_pos": int(n_labels),
                "labels_with_auc": int(n_auc_labels),
                "auc": float(auc),
                "cmap": float(score),
            }
        )

    label_freq = truth[label_cols].sum(axis=0)
    present_cols = label_freq[label_freq > 0].sort_values()
    if len(present_cols) >= 4:
        q1 = max(1, int(math.ceil(len(present_cols) * 0.25)))
        rare_cols = present_cols.index[:q1].tolist()
        common_cols = present_cols.index[-q1:].tolist()
        for name, cols in [("rare_labels", rare_cols), ("common_labels", common_cols)]:
            y_true = y_true_all[cols].to_numpy(np.uint8)
            y_score = y_score_all[cols].to_numpy(np.float32)
            auc, n_auc_labels = auc_score(y_true, y_score)
            score, n_labels = cmap_score(y_true, y_score)
            if n_labels and not math.isnan(score):
                rows.append(
                    {
                        "candidate": candidate,
                        "slice_type": "label_frequency",
                        "slice": name,
                        "rows": int(len(common)),
                        "labels_with_pos": int(n_labels),
                        "labels_with_auc": int(n_auc_labels),
                        "auc": float(auc),
                        "cmap": float(score),
                    }
                )

    return rows


def discover_prediction_files(root: Path) -> list[Path]:
    names = [
        "submission.csv",
        "submission_sed.csv",
        "submission_protossm.csv",
        "submission_before_all_sidecars.csv",
        "submission_before_exp002_sidecar.csv",
        "submission_before_exp001_sidecar.csv",
        "subm_birdnet_v24.csv",
        "subm_karnakbayev_poweropt_taxrank.csv",
        "subm_yukiz_perch_proto_res.csv",
        "subm_yaroslav_v6_prior065.csv",
        "subm_yaroslav_v6_prior065_core.csv",
        "subm_karnakbayev_power_optimization.csv",
        "subm_karnakbayev_power_optimization_74.csv",
        "subm_2.csv",
        "subm_5.csv",
        "subm_22.csv",
        "subm_51p.csv",
        "subm_74.csv",
    ]
    found: list[Path] = []
    for pattern in ["kaggle_kernel*_output*"]:
        for out_dir in sorted(root.glob(pattern)):
            if not out_dir.is_dir():
                continue
            for name in names:
                p = out_dir / name
                if p.exists():
                    found.append(p)
    return found


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--labels", type=Path, default=Path("data/raw/train_soundscapes_labels.csv"))
    parser.add_argument("--sample", type=Path, default=Path("data/raw/sample_submission.csv"))
    parser.add_argument("--taxonomy", type=Path, default=Path("data/raw/taxonomy.csv"))
    parser.add_argument("--pred", type=Path, action="append", default=[])
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/local_validation"))
    parser.add_argument("--min-rows", type=int, default=12)
    args = parser.parse_args()

    root = args.root.resolve()
    label_cols = [c for c in pd.read_csv(root / args.sample, nrows=0).columns if c != "row_id"]
    truth = build_truth(root / args.labels, label_cols)
    meta = row_metadata(pd.Series(truth.index))
    taxonomy = pd.read_csv(root / args.taxonomy)

    pred_files = [p if p.is_absolute() else root / p for p in args.pred]
    if not pred_files:
        pred_files = discover_prediction_files(root)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary: list[EvalResult] = []
    slices: list[dict[str, object]] = []
    skipped: list[dict[str, str]] = []

    for path in pred_files:
        try:
            result, _ = evaluate_candidate(path, truth, label_cols)
            if result is None or result.rows < args.min_rows:
                skipped.append({"path": str(path), "reason": "no_or_low_overlap"})
                continue
            pred = load_prediction(path, label_cols)
            summary.append(result)
            slices.extend(slice_scores(result.candidate, pred, truth, meta, label_cols, taxonomy))
        except Exception as exc:  # keep harness exploratory
            skipped.append({"path": str(path), "reason": repr(exc)})

    summary_df = pd.DataFrame([r.__dict__ for r in summary]).sort_values(
        ["auc", "cmap", "rows"], ascending=[False, False, False]
    )
    slices_df = pd.DataFrame(slices)
    skipped_df = pd.DataFrame(skipped)

    summary_path = args.out_dir / "summary.csv"
    slices_path = args.out_dir / "slices.csv"
    skipped_path = args.out_dir / "skipped.csv"
    summary_df.to_csv(summary_path, index=False)
    slices_df.to_csv(slices_path, index=False)
    skipped_df.to_csv(skipped_path, index=False)

    print(json.dumps({"truth_rows": len(truth), "prediction_files": len(pred_files), "scored": len(summary)}, indent=2))
    if not summary_df.empty:
        print("\nTop candidates by local train-soundscape ROC-AUC:")
        print(summary_df.head(20).to_string(index=False))
    print(f"\nWrote: {summary_path}")
    print(f"Wrote: {slices_path}")
    print(f"Wrote: {skipped_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
