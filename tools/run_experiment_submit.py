#!/usr/bin/env python3
"""Push anchor kernel experiment, wait for completion, validate log, submit."""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
KERNEL_DIR = ROOT / "kaggle_kernel_0950_proto55_2class_luciayen"
KERNEL_SLUG = "luciayen/bc26-0950-proto55-pcen-2class"
OUT_ROOT = ROOT / "reports" / "experiment_runs_today"


def run(cmd: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(cmd))
    return subprocess.run(cmd, check=True, cwd=ROOT, **kwargs)


def kernel_status() -> str:
    proc = subprocess.run(
        ["kaggle", "kernels", "status", KERNEL_SLUG],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    return proc.stdout.strip()


def wait_complete(timeout_sec: int = 7200) -> None:
    deadline = time.time() + timeout_sec
    while time.time() < deadline:
        status = kernel_status()
        print(status)
        if "COMPLETE" in status:
            return
        if "ERROR" in status or "FAILED" in status:
            raise RuntimeError(status)
        time.sleep(45)
    raise TimeoutError(f"Kernel did not complete within {timeout_sec}s")


def download_output(tag: str) -> Path:
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    run(["kaggle", "kernels", "output", KERNEL_SLUG, "-p", str(out_dir)])
    return out_dir


def validate_run(out_dir: Path) -> dict:
    log_path = next(out_dir.glob("*.log"))
    log = log_path.read_text(encoding="utf-8", errors="replace")
    if "[hard-proto] applied labels=" not in log:
        raise RuntimeError("hard-proto overlay did not apply")
    if "dry-run row projection applied" not in log and "no shared row_ids" in log:
        raise RuntimeError("hard-proto skipped due to row_id mismatch")

    sub = out_dir / "submission.csv"
    sample = ROOT / "data" / "raw" / "sample_submission.csv"
    import numpy as np
    import pandas as pd

    final = pd.read_csv(sub)
    ref = pd.read_csv(sample)
    assert final.columns.tolist() == ref.columns.tolist()
    assert final["row_id"].astype(str).tolist() == ref["row_id"].astype(str).tolist()
    vals = final.iloc[:, 1:].to_numpy(np.float32)
    assert np.isfinite(vals).all()
    assert vals.min() >= 0.0 and vals.max() <= 1.0
    assert final["row_id"].is_unique
    return {"rows": len(final), "cols": final.shape[1], "log": str(log_path)}


def submit(version: int, message: str) -> None:
    api = KaggleApi()
    api.authenticate()
    api.competition_submit_code(
        "submission.csv",
        message,
        competition="birdclef-2026",
        kernel=KERNEL_SLUG,
        kernel_version=version,
    )
    print("submitted", message)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--message", required=True)
    parser.add_argument("--hard-proto-weight", type=float)
    parser.add_argument("--hard-proto-labels", default="undtin1,magant1,517063")
    parser.add_argument("--proto-rank-weight", type=float)
    parser.add_argument("--tiny-hour-prior-lambda", type=float)
    parser.add_argument("--skip-submit", action="store_true")
    args = parser.parse_args()

    knob_cmd = ["python", "tools/set_anchor_experiment_knobs.py"]
    if args.hard_proto_weight is not None:
        knob_cmd += ["--hard-proto-weight", str(args.hard_proto_weight)]
    if args.hard_proto_labels:
        knob_cmd += ["--hard-proto-labels", args.hard_proto_labels]
    if args.proto_rank_weight is not None:
        knob_cmd += ["--proto-rank-weight", str(args.proto_rank_weight)]
    if args.tiny_hour_prior_lambda is not None:
        knob_cmd += ["--tiny-hour-prior-lambda", str(args.tiny_hour_prior_lambda)]
    run(knob_cmd)

    push = subprocess.run(
        ["kaggle", "kernels", "push", "-p", str(KERNEL_DIR.relative_to(ROOT))],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    version_line = [line for line in push.stdout.splitlines() if "Kernel version" in line][-1]
    version = int(version_line.split("version")[1].split()[0])
    print(version_line)

    wait_complete()
    out_dir = download_output(args.tag)
    summary = validate_run(out_dir)
    summary["kernel_version"] = version
    summary["message"] = args.message
    (out_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    if not args.skip_submit:
        submit(version, args.message)


if __name__ == "__main__":
    main()
