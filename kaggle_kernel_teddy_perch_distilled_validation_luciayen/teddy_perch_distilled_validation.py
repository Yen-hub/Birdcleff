from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd


OUTPUT_CSV = "teddy_perch_distilled_fulltrain_predictions.csv"
MAX_FILES = 0
BATCH_SIZE = 32
PERCH_SAMPLE_RATE = 12000


def install_local_wheels(dataset_root: Path) -> None:
    wheels = dataset_root / "wheels"
    if not wheels.exists():
        return
    for pattern in ["flatbuffers-*.whl", "mpmath-*.whl", "protobuf-*.whl", "sympy-*.whl", "onnxruntime-*.whl"]:
        hits = sorted(wheels.glob(pattern))
        if hits:
            subprocess.run([sys.executable, "-m", "pip", "install", "-q", "--no-index", "--find-links", str(wheels), str(hits[0])], check=True)


def find_competition_dir() -> Path:
    for path in [Path("/kaggle/input/competitions/birdclef-2026"), Path("/kaggle/input/birdclef-2026")]:
        if (path / "sample_submission.csv").exists() and (path / "train_soundscapes_labels.csv").exists():
            return path
    for sample_path in sorted(Path("/kaggle/input").rglob("sample_submission.csv")):
        parent = sample_path.parent
        if (parent / "train_soundscapes_labels.csv").exists() and (parent / "taxonomy.csv").exists():
            return parent
    raise FileNotFoundError("BirdCLEF competition data not found")


def find_perch_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("perch_v2_no_dft.onnx")):
        root = model_path.parent
        if (root / "repo").exists() and (root / "class_names.json").exists():
            return root
    raise FileNotFoundError("Perch ONNX dataset root not found")


def find_teddy_dir() -> Path:
    for model_path in sorted(Path("/kaggle/input").rglob("fold0_best_head.onnx")):
        root = model_path.parent
        if all((root / f"fold{fold}_best_head.onnx").exists() for fold in range(5)):
            return root
    raise FileNotFoundError("Teddy distilled head dataset root not found")


def time_to_seconds(value: str) -> int:
    h, m, s = [int(part) for part in str(value).split(":")]
    return h * 3600 + m * 60 + s


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def main() -> None:
    base = find_competition_dir()
    perch_root = find_perch_dir()
    teddy_root = find_teddy_dir()
    install_local_wheels(perch_root)
    sys.path.insert(0, str(perch_root / "repo"))

    import onnxruntime as ort
    from birdclef26.audio import load_audio, slice_or_pad

    sample = pd.read_csv(base / "sample_submission.csv")
    sample_cols = [c for c in sample.columns if c != "row_id"]
    class_names = [str(x) for x in json.loads((perch_root / "class_names.json").read_text())]
    assert class_names == sample_cols, "class order differs from sample_submission"

    labels = pd.read_csv(base / "train_soundscapes_labels.csv")
    labels["filename"] = labels["filename"].astype(str)
    filenames = sorted(labels["filename"].unique().tolist())
    if MAX_FILES:
        filenames = filenames[:MAX_FILES]
        labels = labels[labels["filename"].isin(filenames)].copy()

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 4
    sess_opts.inter_op_num_threads = 1
    perch_session = ort.InferenceSession(str(perch_root / "perch_v2_no_dft.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])
    head_sessions = [
        ort.InferenceSession(str(teddy_root / f"fold{fold}_best_head.onnx"), sess_options=sess_opts, providers=["CPUExecutionProvider"])
        for fold in range(5)
    ]
    perch_input = perch_session.get_inputs()[0].name
    perch_outputs = {out.name: idx for idx, out in enumerate(perch_session.get_outputs())}
    embedding_output = "embedding" if "embedding" in perch_outputs else perch_session.get_outputs()[0].name
    head_inputs = [session.get_inputs()[0].name for session in head_sessions]
    head_outputs = [session.get_outputs()[0].name for session in head_sessions]
    input_len = int(perch_session.get_inputs()[0].shape[-1])
    clip_seconds = input_len / PERCH_SAMPLE_RATE
    print(
        {
            "perch_root": str(perch_root),
            "teddy_root": str(teddy_root),
            "files": len(filenames),
            "label_rows": len(labels),
            "input_len": input_len,
            "clip_seconds": clip_seconds,
        }
    )

    rows: list[str] = []
    preds: list[np.ndarray] = []
    for file_idx, (filename, group) in enumerate(labels.groupby("filename", sort=True), start=1):
        waveform = load_audio(base / "train_soundscapes" / filename, PERCH_SAMPLE_RATE)
        stem = Path(filename).stem
        clips: list[np.ndarray] = []
        batch_rows: list[str] = []
        for row in group.itertuples(index=False):
            end_second = time_to_seconds(str(row.end))
            start_sample = int(round((end_second - clip_seconds) * PERCH_SAMPLE_RATE))
            clips.append(slice_or_pad(waveform, start_sample, input_len).astype(np.float32, copy=False))
            batch_rows.append(f"{stem}_{end_second}")
            if len(clips) == BATCH_SIZE:
                batch = np.stack(clips).astype(np.float32)
                emb = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
                fold_logits = [
                    session.run([output_name], {input_name: emb})[0].astype(np.float32)
                    for session, input_name, output_name in zip(head_sessions, head_inputs, head_outputs)
                ]
                logits = np.mean(fold_logits, axis=0).astype(np.float32)
                rows.extend(batch_rows)
                preds.extend(list(sigmoid(logits).astype(np.float32)))
                clips, batch_rows = [], []
        if clips:
            batch = np.stack(clips).astype(np.float32)
            emb = perch_session.run([embedding_output], {perch_input: batch})[0].astype(np.float32)
            fold_logits = [
                session.run([output_name], {input_name: emb})[0].astype(np.float32)
                for session, input_name, output_name in zip(head_sessions, head_inputs, head_outputs)
            ]
            logits = np.mean(fold_logits, axis=0).astype(np.float32)
            rows.extend(batch_rows)
            preds.extend(list(sigmoid(logits).astype(np.float32)))
        if file_idx == 1 or file_idx % 10 == 0:
            print({"progress_files": file_idx, "last_file": filename, "rows_done": len(rows)})

    pred_arr = np.stack(preds).astype(np.float32)
    out = pd.DataFrame(pred_arr, columns=sample_cols)
    out.insert(0, "row_id", rows)
    duplicate_count = int(out["row_id"].duplicated().sum())
    if duplicate_count:
        print({"duplicate_row_ids": duplicate_count, "action": "mean_aggregate"})
        out = out.groupby("row_id", as_index=False, sort=False)[sample_cols].mean()

    assert out["row_id"].is_unique, "duplicate row_id"
    values = out[sample_cols].to_numpy(np.float32)
    assert np.isfinite(values).all(), "non-finite predictions"
    assert values.min() >= 0.0 and values.max() <= 1.0, "probabilities outside [0,1]"
    out.to_csv(OUTPUT_CSV, index=False)
    print({"output": OUTPUT_CSV, "shape": out.shape, "min": float(values.min()), "max": float(values.max()), "mean": float(values.mean())})


if __name__ == "__main__":
    main()
