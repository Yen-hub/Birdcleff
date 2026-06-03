#!/usr/bin/env python3
"""Patch Proto55 anchor notebook with grouped-OOF hard-taxa proto overlay."""

from __future__ import annotations

import json
from pathlib import Path

KERNEL_DIR = Path("kaggle_kernel_0950_proto55_2class_luciayen")
NOTEBOOK = KERNEL_DIR / "birdclef26-taxonomy-smoothed-poweroptimization.ipynb"

OVERLAY_MARKER = "=== Grouped-OOF hard-taxa ProtoSSM rank overlay ==="

CONTROL_SNIPPET = """
# Grouped-OOF hard-taxa ProtoSSM rank overlay (undtin1, magant1, 517063).
RUN_HARD_PROTO_OVERLAY = True
HARD_PROTO_LABELS = ["undtin1", "magant1", "517063"]
HARD_PROTO_WEIGHT = 0.40
HARD_PROTO_CSV = "submission_protossm.csv"
"""

OVERLAY_CELL = '''# === Grouped-OOF hard-taxa ProtoSSM rank overlay ===
# Local grouped soundscape OOF gate passed for these three labels at weight=0.40.
import numpy as np
import pandas as pd
from pathlib import Path

RUN_HARD_PROTO_OVERLAY = globals().get("RUN_HARD_PROTO_OVERLAY", True)
HARD_PROTO_LABELS = list(globals().get("HARD_PROTO_LABELS", ["undtin1", "magant1", "517063"]))
HARD_PROTO_WEIGHT = float(globals().get("HARD_PROTO_WEIGHT", 0.40))
HARD_PROTO_CSV = str(globals().get("HARD_PROTO_CSV", "submission_protossm.csv"))


def _hard_proto_is_dry_run():
    base_obj = globals().get("BASE_PATH", globals().get("BASE", None))
    if base_obj is not None:
        test_dir = Path(base_obj) / "test_soundscapes"
        if test_dir.exists() and any(test_dir.glob("*.ogg")):
            return False
    for p in [
        Path("/kaggle/input/competitions/birdclef-2026/test_soundscapes"),
        Path("/kaggle/input/birdclef-2026/test_soundscapes"),
    ]:
        if p.exists() and any(p.glob("*.ogg")):
            return False
    return True


def apply_hard_taxa_proto_overlay(path="submission.csv", proto_path=HARD_PROTO_CSV):
    if not RUN_HARD_PROTO_OVERLAY:
        print("[hard-proto] disabled; skipping")
        return pd.read_csv(path)

    sub = pd.read_csv(path)
    proto_path = Path(proto_path)
    if not proto_path.exists():
        print(f"[hard-proto] proto CSV missing ({proto_path}); skipping")
        return sub

    proto = pd.read_csv(proto_path)
    assert "row_id" in proto.columns, "proto CSV missing row_id"
    label_cols = [c for c in sub.columns if c != "row_id"]
    sub = sub.set_index("row_id")
    proto = proto.set_index("row_id")
    sub.index = sub.index.astype(str)
    proto.index = proto.index.astype(str)
    common = sub.index.intersection(proto.index)

    if len(common) == 0:
        if _hard_proto_is_dry_run() and len(proto) >= len(sub):
            # Same fallback as BirdNET sidecar: public runs expose sample rows only.
            n_proto = len(proto)
            proto = proto.iloc[: len(sub)].copy()
            proto.index = sub.index
            common = sub.index
            print(
                "[hard-proto] dry-run row projection applied. "
                f"submission_rows={len(sub)}, proto_rows={n_proto}"
            )
        else:
            print("[hard-proto] no shared row_ids between submission and proto CSV; skipping")
            return sub.reset_index()

    before = sub.loc[common, label_cols].copy()
    w = float(HARD_PROTO_WEIGHT)
    touched = []
    for label in HARD_PROTO_LABELS:
        if label not in label_cols:
            continue
        anchor_rank = before[label].rank(method="average", pct=True).astype(np.float32)
        proto_rank = proto.loc[common, label].rank(method="average", pct=True).astype(np.float32)
        sub.loc[common, label] = ((1.0 - w) * anchor_rank + w * proto_rank).clip(0.0, 1.0)
        touched.append(label)

    if not touched:
        print("[hard-proto] no target labels present; skipping")
        return sub.reset_index()

    after = sub.loc[common, label_cols].to_numpy(np.float32)
    assert np.isfinite(after).all(), "NaN/inf after hard-proto overlay"
    assert after.min() >= 0.0 and after.max() <= 1.0, "probabilities outside [0,1] after hard-proto overlay"
    out = sub.reset_index()
    out.to_csv(path, index=False)
    delta = float(np.mean(np.abs(sub.loc[common, touched].to_numpy(np.float32) - before[touched].to_numpy(np.float32))))
    print(
        f"[hard-proto] applied labels={touched} weight={w} rows={len(common)} "
        f"mean_abs_delta={delta:.8f}"
    )
    return out


_ = apply_hard_taxa_proto_overlay("submission.csv", HARD_PROTO_CSV)
'''


def find_cell_index(cells: list[dict], marker: str) -> int | None:
    for i, cell in enumerate(cells):
        if cell.get("cell_type") != "code":
            continue
        if marker in "".join(cell.get("source", [])):
            return i
    return None


def main() -> None:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cells = nb["cells"]

    # Front controls cell
    for cell in cells:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "RUN_BIRDNET_SIDECAR" in src and "RUN_HARD_PROTO_OVERLAY" not in src:
            cell["source"] = (src.rstrip() + CONTROL_SNIPPET).splitlines(keepends=True)
            break

    # Remove existing overlay cells
    for i in range(len(cells) - 1, -1, -1):
        if cells[i].get("cell_type") != "code":
            continue
        if OVERLAY_MARKER in "".join(cells[i].get("source", [])):
            del cells[i]

    fusfly_idx = find_cell_index(cells, "apply_fusfly1_temporal_overlay")
    insert_at = (fusfly_idx + 1) if fusfly_idx is not None else len(cells) - 2
    cells.insert(
        insert_at,
        {
            "cell_type": "code",
            "metadata": {},
            "outputs": [],
            "source": OVERLAY_CELL.splitlines(keepends=True),
        },
    )

    nb["cells"] = cells
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Patched {NOTEBOOK} (inserted hard-proto overlay at cell {insert_at})")


if __name__ == "__main__":
    main()
