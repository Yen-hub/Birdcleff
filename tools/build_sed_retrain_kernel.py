#!/usr/bin/env python3
"""Build GPU kernel: Tucker SED retrain with soundscape OOF export for local gate."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_NB = ROOT / "research" / "tucker_distilled_sed" / "bc2026-distilled-sed.ipynb"
OUT_DIR = ROOT / "kaggle_kernel_sed_soundscape_retrain_luciayen"
OUT_NB = OUT_DIR / "bc2026-sed-soundscape-retrain.ipynb"

EXPORT_CELL = '''# =================================================================
# S8 -- Export soundscape OOF predictions for local grouped gate
# =================================================================
if MODE != "train":
    print("Skipping OOF export (MODE != train)")
else:
    has = ~np.isnan(oof_ns22[:, 0])
    row_ids = []
    for _, row in sc_cache_meta.iterrows():
        stem = Path(str(row["filename"])).stem
        end_second = int(row["start_sec"]) + 5
        row_ids.append(f"{stem}_{end_second}")
    oof_df = pd.DataFrame(oof_ns22, columns=PRIMARY_LABELS)
    oof_df.insert(0, "row_id", row_ids)
    oof_df = oof_df.loc[has].reset_index(drop=True)
    oof_path = OUT_DIR / "soundscape_oof_predictions.csv"
    oof_df.to_csv(oof_path, index=False)
    r = full_eval(Y_SC[has], oof_df[PRIMARY_LABELS].to_numpy(np.float32), non_s22_mask_sc[has], TAXON_MASKS)
    print(f"Wrote {oof_path.name}: rows={len(oof_df)} non_s22_macro={r['non_s22_macro']:.4f} macro={r['macro_auc_all']:.4f}")
'''


def patch_source(source: str) -> str:
    replacements = {
        'MODE = "infer"  # "train" or "infer"': 'MODE = "train"  # "train" or "infer"',
        "MODE = 'infer'  # \"train\" or \"infer\"": 'MODE = "train"  # "train" or "infer"',
        "EPOCHS = 25": "EPOCHS = 10",
        "DEBUG = True": "DEBUG = False",
        "DEBUG = False": "DEBUG = False",
    }
    out = source
    for old, new in replacements.items():
        out = out.replace(old, new)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC_NB.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        cell["source"] = [patch_source("".join(cell.get("source", [])))]
    nb["cells"].append(
        {
            "cell_type": "code",
            "metadata": {},
            "outputs": [],
            "source": EXPORT_CELL.splitlines(keepends=True),
        }
    )
    OUT_NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")

    meta = {
        "id": "luciayen/bc26-sed-soundscape-retrain-oof",
        "title": "BC26 SED Soundscape Retrain OOF",
        "code_file": "bc2026-sed-soundscape-retrain.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": True,
        "keywords": ["birdclef-2026"],
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [
            "tuckerarrants/birdclef-2026-waveform-cache",
            "tuckerarrants/perch-v2-no-dft-onnx",
        ],
        "kernel_sources": [],
        "competition_sources": ["birdclef-2026"],
        "model_sources": [],
    }
    (OUT_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Built {OUT_NB}")


if __name__ == "__main__":
    main()
