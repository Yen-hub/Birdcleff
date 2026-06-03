#!/usr/bin/env python3
"""Build Bird-MAE fold-0 probe kernel from HF SOTA notebook."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "research" / "birdmae_hf" / "birdclef2026_train.ipynb"
HF_URL = (
    "https://huggingface.co/minalkharat12/birdclef-2026-solution/"
    "raw/main/birdclef2026_train.ipynb"
)
OUT = ROOT / "kaggle_kernel_birdmae_fold0_luciayen"
OUT_NB = OUT / "birdclef2026-birdmae-fold0-probe.ipynb"


def ensure_source() -> None:
    SRC.parent.mkdir(parents=True, exist_ok=True)
    if SRC.exists():
        return
    subprocess.run(
        ["curl.exe", "-sL", HF_URL, "-o", str(SRC)],
        check=True,
        cwd=ROOT,
    )


def patch_notebook(nb: dict) -> None:
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        s = "".join(cell.get("source", []))
        if "class CFG:" not in s:
            if ".total_mem /" in s:
                s = s.replace(".total_mem /", ".total_memory /")
                cell["source"] = s.splitlines(keepends=True)
            continue
        s = s.replace(
            'DATA_DIR = "/kaggle/input/birdclef-2026"',
            'DATA_DIR = "/kaggle/input/competitions/birdclef-2026"',
        )
        s = s.replace("EPOCHS = 25", "EPOCHS = 4")
        s = s.replace("BATCH_SIZE = 16", "BATCH_SIZE = 8")
        s = s.replace("GRAD_ACCUM = 4", "GRAD_ACCUM = 8")
        s = s.replace(".total_mem /", ".total_memory /")
        cell["source"] = s.splitlines(keepends=True)


def main() -> None:
    ensure_source()
    OUT.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    patch_notebook(nb)
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    meta = {
        "id": "luciayen/bc26-birdmae-fold0-probe",
        "title": "BC26 BirdMAE Fold0 Probe",
        "code_file": "birdclef2026-birdmae-fold0-probe.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "competition_sources": ["birdclef-2026"],
        "dataset_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {OUT_NB}")


if __name__ == "__main__":
    main()
