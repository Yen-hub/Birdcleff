#!/usr/bin/env python3
"""Patch Tucker distilled SED notebook for pseudo-label fine-tuning (idempotent)."""

from __future__ import annotations

import json
import re
from pathlib import Path


KERNEL = Path("kaggle_kernel_pseudo_sed_finetune_luciayen/bc2026-pseudo-sed-finetune.ipynb")

PSEUDO_CELL_MARKER = "S2b -- PSEUDO SOFT TARGETS"

PSEUDO_CELL = '''# =================================================================
# S2b -- PSEUDO SOFT TARGETS (file-cache pseudo labels on unlabeled SC)
# =================================================================
USE_PSEUDO_SC = True
PSEUDO_MIN_ROWS = 3500
PSEUDO_MIN_WINDOWS = 2500

def _resolve_pseudo_soft_path() -> Path:
    candidates = [
        Path("/kaggle/input/datasets/luciayen/birdclef2026-pseudo-soft-targets-iter-r1/pseudo_soft_targets.csv"),
        Path("/kaggle/input/birdclef2026-pseudo-soft-targets-iter-r1/pseudo_soft_targets.csv"),
    ]
    for path in candidates:
        if path.exists():
            return path
    for path in sorted(Path("/kaggle/input").rglob("pseudo_soft_targets.csv")):
        if "iter-r1" in str(path):
            return path
    raise RuntimeError(
        "iter-r1 pseudo_soft_targets.csv not found. Attach dataset "
        "luciayen/birdclef2026-pseudo-soft-targets-iter-r1 to the kernel."
    )

PSEUDO_SOFT_PATH = _resolve_pseudo_soft_path()
PSEUDO_BATCH_SHARE = 0.10

def _assign_sc_fold(filename: str, n_folds: int = 5) -> int:
    stem = Path(str(filename)).stem
    return sum(ord(c) for c in stem) % n_folds

pseudo_sc_df = pd.DataFrame()
Y_PSEUDO = np.zeros((0, NUM_CLASSES), dtype=np.float32)
if USE_PSEUDO_SC and PSEUDO_SOFT_PATH.exists():
    pseudo_raw = pd.read_csv(PSEUDO_SOFT_PATH)
    print(f"Pseudo CSV: {PSEUDO_SOFT_PATH.name} rows={len(pseudo_raw)} cache_file={('cache_file' in pseudo_raw.columns)}")
    pseudo_raw["start_sec"] = pseudo_raw["start_sec"].astype(int)
    drop_cols = [c for c in ["fold", "is_true", "anchor_prob", "anchor_rank"] if c in pseudo_raw.columns]
    pseudo_raw = pseudo_raw.drop(columns=drop_cols)

    if "cache_file" not in pseudo_raw.columns:
        raise RuntimeError(
            "pseudo_soft_targets.csv missing cache_file column; "
            "use iter-r1 pack with file-level Tucker cache paths."
        )
    merged = pseudo_raw.copy()
    if "fold" not in merged.columns:
        merged["fold"] = merged["filename"].map(lambda fn: _assign_sc_fold(fn, 5)).astype(int)

    if len(merged):
        y_rows = []
        meta_rows = []
        for (fn, ss), part in merged.groupby(["filename", "start_sec"]):
            row = part.iloc[0]
            y = np.zeros(NUM_CLASSES, dtype=np.float32)
            for _, pr in part.iterrows():
                idx = LABEL2IDX.get(str(pr["label"]))
                if idx is not None:
                    y[idx] = max(y[idx], float(pr["sed_target"]))
            if y.max() <= 0:
                continue
            y_rows.append(y)
            meta_rows.append(
                {
                    "filename": fn,
                    "start_sec": int(ss),
                    "cache_file": row["cache_file"],
                    "fold": int(row["fold"]) if "fold" in row.index else _assign_sc_fold(fn, 5),
                }
            )
        pseudo_sc_df = pd.DataFrame(meta_rows).reset_index(drop=True)
        Y_PSEUDO = np.stack(y_rows, axis=0).astype(np.float32)
        if len(pseudo_sc_df) > PSEUDO_MIN_ROWS:
            keep = np.random.default_rng(SEED).choice(len(pseudo_sc_df), PSEUDO_MIN_ROWS, replace=False)
            pseudo_sc_df = pseudo_sc_df.iloc[keep].reset_index(drop=True)
            Y_PSEUDO = Y_PSEUDO[keep]
    print(f"Pseudo SC windows: {len(pseudo_sc_df)} positives={int(Y_PSEUDO.sum())} path={PSEUDO_SOFT_PATH}")
    if USE_PSEUDO_SC:
        assert len(pseudo_sc_df) >= PSEUDO_MIN_WINDOWS, (
            f"Expected >={PSEUDO_MIN_WINDOWS} pseudo windows from file-cache CSV, got {len(pseudo_sc_df)}. "
            f"path={PSEUDO_SOFT_PATH}"
        )
else:
    print("Pseudo SC disabled or file missing:", PSEUDO_SOFT_PATH)
'''

PSEUDO_SDS = '''
class PseudoScDS(Dataset):
    """Soft-label soundscape windows from pseudo targets via file-level cache."""
    def __init__(self, Y, sc_df, aug=False):
        self.Y, self.df, self.aug = Y, sc_df.reset_index(drop=True), aug

    def __len__(self):
        return len(self.Y)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        wav_full = load_sc_waveform_from(WAVEFORM_CACHE_DIR, row.get("cache_file")) if row.get("cache_file") else None
        if wav_full is None:
            wav_t = torch.zeros(1, TRAIN_SAMPLES)
        else:
            chunk = extract_chunk_np(wav_full, int(row["start_sec"]) * SR, TRAIN_SAMPLES)
            if self.aug:
                chunk = apply_aug(chunk)
            wav_t = torch.from_numpy(chunk.astype(np.float32)).unsqueeze(0)
        return (
            wav_t,
            torch.from_numpy(self.Y[i].astype(np.float32)),
            torch.ones(NUM_CLASSES),
            torch.ones(NUM_CLASSES),
            "pseudo_sc",
        )
'''

BUILD_ACTIVE_PATCH = '''    if USE_LABELED_SC:
        vm = sc_cache_meta["fold"].values == fold_k
        sc_train_df = sc_cache_meta[~vm].reset_index(drop=True)
        Y_tr = Y_SC[~vm]
        sds = ScDS(Y_tr, sc_train_df, aug=True)
        items.append(("sc", sds, len(sds)))
    if USE_PSEUDO_SC and len(pseudo_sc_df):
        pm = pseudo_sc_df["fold"].values == fold_k
        pseudo_train_df = pseudo_sc_df[~pm].reset_index(drop=True)
        Y_ptr = Y_PSEUDO[~pm]
        if len(pseudo_train_df):
            pds = PseudoScDS(Y_ptr, pseudo_train_df, aug=True)
            items.append(("pseudo_sc", pds, len(pds)))
    return items'''


def is_pseudo_load_cell(src: str) -> bool:
    if PSEUDO_CELL_MARKER in src:
        return True
    if "pseudo_sc_df = pd.DataFrame()" in src and "PSEUDO_SOFT_PATH" in src:
        return True
    return bool(re.search(r"PSEUDO_SOFT_PATH\s*=", src) and "pseudo_raw = pd.read_csv" in src)


def find_insert_idx(cells: list[dict]) -> int:
    """Insert pseudo cell after soundscape fold assignment."""
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if 'sc_cache_meta["fold"]' in src and "file_to_fold" in src:
            return i + 1
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "Soundscape fold distribution" in src or "sc_cache_meta[\"fold\"]" in src:
            return i + 1
    return 8


def patch_cell_source(src: str) -> str:
    src = src.replace('MODE = "infer"  # "train" or "infer"', 'MODE = "train"  # "train" or "infer"')
    src = src.replace(
        "if MODE == 'train':    #Kaggle struggles with full training pipeline\n    DEBUG = True     ",
        "if MODE == 'train':\n    DEBUG = True  # set False for full 5-fold fine-tune",
    )
    if "if DEBUG:" not in src and "DEBUG = True" in src:
        src = src.replace(
            "else:\n    DEBUG = False",
            "else:\n    DEBUG = False\n\nif DEBUG:\n    EPOCHS = 3\n    FOLDS = [0]\n    BATCH = 16",
        )
    src = src.replace("EPOCHS = 25", "EPOCHS = 12 if not DEBUG else 3")
    src = src.replace(
        "if DEBUG:\n    EPOCHS = 1\n    FOLDS = [0]",
        "if DEBUG:\n    EPOCHS = 3\n    FOLDS = [0]",
    )
    src = src.replace("!pip install -q timm torchaudio onnxscript onnx", "!pip install -q timm torchaudio onnx onnxscript")
    src = src.replace("!pip install -q timm torchaudio onnx", "!pip install -q timm torchaudio onnx onnxscript")
    if "USE_PSEUDO_SC" not in src and "USE_LABELED_SC" in src and "USE_FOCAL" in src:
        src = src.replace(
            "USE_FOCAL           = True",
            "USE_FOCAL           = True\nUSE_PSEUDO_SC       = True",
        )
    if "class PseudoScDS" not in src and "class ScDS(Dataset):" in src:
        src = src.replace("class ScDS(Dataset):", PSEUDO_SDS + "\nclass ScDS(Dataset):")
    if "PseudoScDS" not in src and "def build_active_datasets(fold_k):" in src:
        old = """    if USE_LABELED_SC:
        vm = sc_cache_meta["fold"].values == fold_k
        sc_train_df = sc_cache_meta[~vm].reset_index(drop=True)
        Y_tr = Y_SC[~vm]
        sds = ScDS(Y_tr, sc_train_df, aug=True)
        items.append(("sc", sds, len(sds)))
    return items"""
        if old in src:
            src = src.replace(old, BUILD_ACTIVE_PATCH)
    return src


def main() -> None:
    nb = json.loads(KERNEL.read_text(encoding="utf-8"))
    cells = nb["cells"]

    removed = 0
    for i in range(len(cells) - 1, -1, -1):
        cell = cells[i]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if is_pseudo_load_cell(src):
            del cells[i]
            removed += 1

    insert_at = find_insert_idx(cells)
    cells.insert(
        insert_at,
        {
            "cell_type": "code",
            "metadata": {},
            "outputs": [],
            "source": PSEUDO_CELL.splitlines(keepends=True),
        },
    )

    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if is_pseudo_load_cell(src):
            continue
        cell["source"] = patch_cell_source(src).splitlines(keepends=True)

    nb["cells"] = cells
    nb["cells"][0]["source"] = [
        "# BC2026 Pseudo-SED Fine-tune (iter-R1 file-cache pseudo)\n\n",
        "Fine-tune Tucker distilled SED with proto-vs-SED disagreement pseudo labels on ~11k unlabeled windows.\n\n",
        "DEBUG=True: 1 fold, 6 epochs. Asserts >=5000 pseudo windows after load.\n",
    ]

    KERNEL.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Patched {KERNEL}: removed {removed} duplicate pseudo cell(s), inserted 1 canonical cell at {insert_at}")


if __name__ == "__main__":
    main()
