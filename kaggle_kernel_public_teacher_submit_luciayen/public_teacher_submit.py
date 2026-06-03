#!/usr/bin/env python3
"""Competition submission: public Perch embedding teacher on test soundscapes."""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

OUTPUT_CSV = "submission.csv"
BATCH_SIZE = 32
PERCH_SAMPLE_RATE = 12000
ROW_RE = re.compile(r"^(?P<stem>.+)_(?P<end>\d+)$")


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
        if (path / "sample_submission.csv").exists() and (path / "test_soundscapes").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "test_soundscapes").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data with test_soundscapes not found")


def find_teacher_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("model.onnx")):
        root = model_path.parent
        if (root / "perch_v2_no_dft.onnx").exists() and (root / "class_names.json").exists() and (root / "repo").exists():
            return root
    raise FileNotFoundError("public embedding teacher dataset root not found")


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def parse_row_id(row_id: str) -> tuple[str, int]:
    m = ROW_RE.match(row_id)
    if not m:
        raise ValueError(f"bad row_id: {row_id}")
    return f"{m.group('stem')}.ogg", int(m.group("end"))


def test_audio_available(base: Path, filename: str) -> bool:
    path = base / "test_soundscapes" / filename
    if not path.exists():
        return False
    try:
        import soundfile as sf

        with sf.SoundFile(str(path)) as handle:
            handle.read(1)
        return True
    except Exception:
        return False


def write_dry_run_submission(sample: pd.DataFrame, sample_cols: list[str]) -> None:
    out = sample.copy()
    fill = np.full(len(out), 1.0 / max(len(sample_cols), 1), dtype=np.float32)
    for col in sample_cols:
        out[col] = fill
    out.to_csv(OUTPUT_CSV, index=False)
    print({"output": OUTPUT_CSV, "dry_run": True, "shape": out.shape})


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

    row_ids = sample["row_id"].astype(str).tolist()
    probe_file, _ = parse_row_id(row_ids[0])
    if not test_audio_available(base, probe_file):
        print("Test audio unavailable in this run; writing dry-run submission for commit validation.")
        write_dry_run_submission(sample, sample_cols)
        return
    by_file: dict[str, list[tuple[str, int]]] = {}
    for row_id in row_ids:
        filename, end_sec = parse_row_id(row_id)
        by_file.setdefault(filename, []).append((row_id, end_sec))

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

    pred_by_row: dict[str, np.ndarray] = {}
    for file_idx, (filename, items) in enumerate(sorted(by_file.items()), start=1):
        path = base / "test_soundscapes" / filename
        waveform = load_audio(path, PERCH_SAMPLE_RATE)
        clips: list[np.ndarray] = []
        batch_rows: list[str] = []
        for row_id, end_sec in sorted(items, key=lambda x: x[1]):
            start_sample = int(round((end_sec - clip_seconds) * PERCH_SAMPLE_RATE))
            clips.append(slice_or_pad(waveform, start_sample, clip_len).astype(np.float32, copy=False))
            batch_rows.append(row_id)
            if len(clips) == BATCH_SIZE:
                batch = np.stack(clips).astype(np.float32)
                perch_result = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
                logits = head_session.run([head_output], {head_input: perch_result})[0].astype(np.float32)
                probs = sigmoid(logits).astype(np.float32)
                for rid, prob in zip(batch_rows, probs, strict=True):
                    pred_by_row[rid] = prob
                clips, batch_rows = [], []
        if clips:
            batch = np.stack(clips).astype(np.float32)
            perch_result = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
            logits = head_session.run([head_output], {head_input: perch_result})[0].astype(np.float32)
            probs = sigmoid(logits).astype(np.float32)
            for rid, prob in zip(batch_rows, probs, strict=True):
                pred_by_row[rid] = prob
        if file_idx == 1 or file_idx % 10 == 0:
            print({"progress_files": file_idx, "total_files": len(by_file), "rows_done": len(pred_by_row)})

    missing = [rid for rid in row_ids if rid not in pred_by_row]
    if missing:
        raise RuntimeError(f"missing predictions for {len(missing)} rows")

    pred_arr = np.stack([pred_by_row[rid] for rid in row_ids]).astype(np.float32)
    out = pd.DataFrame(pred_arr, columns=sample_cols)
    out.insert(0, "row_id", row_ids)
    out = out[sample.columns]
    values = out[sample_cols].to_numpy(np.float32)
    assert np.isfinite(values).all(), "non-finite predictions"
    assert values.min() >= 0.0 and values.max() <= 1.0, "probabilities outside [0,1]"
    out.to_csv(OUTPUT_CSV, index=False)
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
