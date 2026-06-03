#!/usr/bin/env python3
"""Run public Perch teacher on the full train soundscape submission grid (~11k windows)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_CSV = "public_teacher_fulltrain_grid_predictions.csv"
BATCH_SIZE = 32
PERCH_SAMPLE_RATE = 12000
PERCH_SECONDS = 5
WINDOW_SEC = 5


def install_local_wheels(dataset_root: Path) -> None:
    wheels = dataset_root / "wheels"
    if not wheels.exists():
        return
    for pattern in ["flatbuffers-*.whl", "mpmath-*.whl", "protobuf-*.whl", "sympy-*.whl", "onnxruntime-*.whl"]:
        hits = sorted(wheels.glob(pattern))
        if hits:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels), str(hits[0])],
                check=True,
            )


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_teacher_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("model.onnx")):
        root = model_path.parent
        if (root / "perch_v2_no_dft.onnx").exists() and (root / "class_names.json").exists() and (root / "repo").exists():
            return root
    raise FileNotFoundError("public embedding teacher dataset root not found")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main() -> None:
    base = find_competition_dir()
    teacher_root = find_teacher_dir()
    install_local_wheels(teacher_root)
    sys.path.insert(0, str(teacher_root / "repo"))

    import onnxruntime as ort
    from birdclef26.audio import load_audio, slice_or_pad

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    class_names = [str(x) for x in json.loads((teacher_root / "class_names.json").read_text())]
    assert class_names == sample_cols, "teacher class order differs from sample_submission"

    filenames = sorted(p.name for p in (base / "train_soundscapes").glob("*.ogg"))
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    perch_session = ort.InferenceSession(
        str(teacher_root / "perch_v2_no_dft.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    head_session = ort.InferenceSession(
        str(teacher_root / "model.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"]
    )
    perch_input = perch_session.get_inputs()[0].name
    perch_outputs = {out.name: idx for idx, out in enumerate(perch_session.get_outputs())}
    embedding_output = "embedding" if "embedding" in perch_outputs else perch_session.get_outputs()[0].name
    head_input = head_session.get_inputs()[0].name
    head_output = head_session.get_outputs()[0].name
    clip_len = int(perch_session.get_inputs()[0].shape[-1])
    clip_seconds = clip_len / PERCH_SAMPLE_RATE

    rows: list[str] = []
    preds: list[np.ndarray] = []
    for file_idx, filename in enumerate(filenames, start=1):
        waveform = load_audio(base / "train_soundscapes" / filename, PERCH_SAMPLE_RATE)
        stem = Path(filename).stem
        duration_sec = len(waveform) / PERCH_SAMPLE_RATE
        end_seconds = list(range(WINDOW_SEC, int(duration_sec) + 1, WINDOW_SEC))
        clips: list[np.ndarray] = []
        batch_rows: list[str] = []
        for end_second in end_seconds:
            start_sample = int(round((end_second - clip_seconds) * PERCH_SAMPLE_RATE))
            clips.append(slice_or_pad(waveform, start_sample, clip_len).astype(np.float32, copy=False))
            batch_rows.append(f"{stem}_{end_second}")
            if len(clips) == BATCH_SIZE:
                batch = np.stack(clips).astype(np.float32)
                perch_result = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
                logits = head_session.run([head_output], {head_input: perch_result})[0].astype(np.float32)
                rows.extend(batch_rows)
                preds.extend(list(sigmoid(logits).astype(np.float32)))
                clips, batch_rows = [], []
        if clips:
            batch = np.stack(clips).astype(np.float32)
            perch_result = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
            logits = head_session.run([head_output], {head_input: perch_result})[0].astype(np.float32)
            rows.extend(batch_rows)
            preds.extend(list(sigmoid(logits).astype(np.float32)))
        if file_idx == 1 or file_idx % 100 == 0:
            print({"progress_files": file_idx, "total_files": len(filenames), "rows_done": len(rows)})

    pred_arr = np.stack(preds).astype(np.float32)
    out = pd.DataFrame(pred_arr, columns=sample_cols)
    out.insert(0, "row_id", rows)
    if out["row_id"].duplicated().any():
        out = out.groupby("row_id", as_index=False, sort=False)[sample_cols].mean()
    out.to_csv(OUTPUT_CSV, index=False)
    values = out[sample_cols].to_numpy(np.float32)
    print(
        {
            "output": OUTPUT_CSV,
            "shape": out.shape,
            "min": float(values.min()),
            "max": float(values.max()),
            "mean": float(values.mean()),
        }
    )


if __name__ == "__main__":
    main()
