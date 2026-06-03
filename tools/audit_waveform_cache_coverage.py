#!/usr/bin/env python3
"""Audit Tucker waveform cache coverage against the full train soundscape grid."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from pseudo_sed_common import parse_row_id


def grid_from_predictions(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["row_id"])
    rows: list[dict[str, object]] = []
    for row_id in df["row_id"].astype(str):
        meta = parse_row_id(row_id)
        if not meta.get("filename"):
            continue
        end_sec = int(meta["end_sec"])
        rows.append(
            {
                "row_id": row_id,
                "filename": meta["filename"],
                "start_sec": max(0, end_sec - 5),
                "end_sec": end_sec,
            }
        )
    return pd.DataFrame(rows)


def expand_file_grid(file_meta: pd.DataFrame, window_sec: int = 5) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for row in file_meta.itertuples(index=False):
        duration = int(round(float(row.duration_sec)))
        stem = Path(str(row.filename)).stem
        for start_sec in range(0, max(duration, window_sec), window_sec):
            end_sec = start_sec + window_sec
            rows.append(
                {
                    "row_id": f"{stem}_{end_sec}",
                    "filename": str(row.filename),
                    "start_sec": start_sec,
                    "end_sec": end_sec,
                    "cache_file": str(row.cache_file),
                    "site": str(row.site),
                }
            )
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proto",
        default=Path("kaggle_kernel_pcen_fulltrain_validation_luciayen_output_v1/submission_protossm.csv"),
        type=Path,
    )
    parser.add_argument(
        "--cache-meta",
        default=Path("data/external/tucker_waveform_cache_meta/soundscape_cache_meta.csv"),
        type=Path,
    )
    parser.add_argument(
        "--file-meta",
        default=Path("data/external/tucker_waveform_cache_meta/soundscape_file_meta.csv"),
        type=Path,
    )
    parser.add_argument("--out-dir", default=Path("reports/pseudo_sed/cache_audit"), type=Path)
    args = parser.parse_args()

    grid = grid_from_predictions(args.proto)
    cache_meta = pd.read_csv(args.cache_meta)
    file_meta = pd.read_csv(args.file_meta)
    file_grid = expand_file_grid(file_meta)

    cache_keys = set(zip(cache_meta["filename"].astype(str), cache_meta["start_sec"].astype(int)))
    grid_keys = set(zip(grid["filename"].astype(str), grid["start_sec"].astype(int)))
    file_keys = set(zip(file_grid["filename"].astype(str), file_grid["start_sec"].astype(int)))

    merged_window = grid.merge(
        cache_meta[["filename", "start_sec", "cache_file"]],
        on=["filename", "start_sec"],
        how="left",
    )
    merged_file = grid.merge(
        file_meta[["filename", "cache_file"]].rename(columns={"cache_file": "file_cache_file"}),
        on="filename",
        how="left",
    )

    summary = {
        "prediction_windows": int(len(grid)),
        "prediction_files": int(grid["filename"].nunique()),
        "window_cache_rows": int(len(cache_meta)),
        "window_cache_files": int(cache_meta["filename"].nunique()),
        "file_cache_rows": int(len(file_meta)),
        "file_cache_expanded_windows": int(len(file_grid)),
        "grid_in_window_cache": int(len(grid_keys & cache_keys)),
        "grid_missing_window_cache": int(len(grid_keys - cache_keys)),
        "grid_in_file_cache": int(len(grid_keys & file_keys)),
        "grid_missing_file_cache": int(len(grid_keys - file_keys)),
        "labeled_windows_in_grid": int(len(grid_keys & cache_keys)),
    }
    summary["window_cache_coverage_pct"] = round(
        100.0 * summary["grid_in_window_cache"] / max(summary["prediction_windows"], 1), 4
    )
    summary["file_cache_coverage_pct"] = round(
        100.0 * summary["grid_in_file_cache"] / max(summary["prediction_windows"], 1), 4
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    merged_window.to_csv(args.out_dir / "grid_with_window_cache.csv", index=False)
    merged_file.to_csv(args.out_dir / "grid_with_file_cache.csv", index=False)
    missing = grid[
        ~grid.apply(lambda r: (r["filename"], r["start_sec"]) in cache_keys, axis=1)
    ].copy()
    missing.to_csv(args.out_dir / "grid_missing_window_cache.csv", index=False)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(json.dumps(summary, indent=2))
    print(f"Wrote audit to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
