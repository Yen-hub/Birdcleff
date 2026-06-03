#!/usr/bin/env python3
"""Download SED retrain kernel output and run grouped OOF gate vs anchor."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KERNEL = "luciayen/bc26-sed-soundscape-retrain-oof"
OUT_DIR = ROOT / "reports" / "sed_retrain_oof"
ANCHOR = ROOT / "reports" / "proto_sed_anchor_tuning" / "best_proto_sed_rank_anchor.csv"
CANDIDATE = OUT_DIR / "soundscape_oof_predictions.csv"


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(["kaggle", "kernels", "output", KERNEL, "-p", str(OUT_DIR)], check=True, cwd=ROOT)
    if not CANDIDATE.exists():
        print("Missing soundscape_oof_predictions.csv — training kernel may still be running.", file=sys.stderr)
        return 1
    rep_dir = OUT_DIR / "gate"
    rep_dir.mkdir(exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            "tools/report_slice_oof.py",
            "--anchor",
            str(ANCHOR),
            "--candidate",
            str(CANDIDATE),
            "--out-dir",
            str(rep_dir),
        ],
        check=True,
        cwd=ROOT,
    )
    gate = json.loads((rep_dir / "gate_summary.json").read_text(encoding="utf-8"))[0]
    print(json.dumps(gate, indent=2))
    return 0 if gate.get("passes_gate") else 2


if __name__ == "__main__":
    raise SystemExit(main())
