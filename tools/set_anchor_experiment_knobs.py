#!/usr/bin/env python3
"""Set hard-proto / proto-rank experiment knobs on anchor notebook."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

KERNEL_DIR = Path("kaggle_kernel_0950_proto55_2class_luciayen")
NOTEBOOK = KERNEL_DIR / "birdclef26-taxonomy-smoothed-poweroptimization.ipynb"


def set_control(source: str, name: str, value_repr: str) -> str:
    pattern = rf"^({re.escape(name)}\s*=\s*).*$"
    if re.search(pattern, source, flags=re.MULTILINE):
        return re.sub(pattern, rf"\g<1>{value_repr}", source, count=1, flags=re.MULTILINE)
    raise KeyError(f"Control {name!r} not found in notebook")


def format_labels(labels: list[str]) -> str:
    inner = ", ".join(repr(x) for x in labels)
    return f"[{inner}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hard-proto-weight", type=float)
    parser.add_argument("--hard-proto-labels", type=str, help="comma-separated labels")
    parser.add_argument("--proto-rank-weight", type=float)
    parser.add_argument("--tiny-hour-prior-lambda", type=float)
    args = parser.parse_args()

    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    changed = False
    for cell in nb["cells"]:
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        updated = src
        if args.hard_proto_weight is not None and "RUN_HARD_PROTO_OVERLAY" in src:
            updated = set_control(updated, "HARD_PROTO_WEIGHT", f"{args.hard_proto_weight:.2f}")
            changed = True
        if args.hard_proto_labels is not None and "HARD_PROTO_LABELS" in src:
            labels = [x.strip() for x in args.hard_proto_labels.split(",") if x.strip()]
            updated = set_control(updated, "HARD_PROTO_LABELS", format_labels(labels))
            changed = True
        if args.proto_rank_weight is not None and "PROTO_RANK_WEIGHT" in src:
            updated = set_control(updated, "PROTO_RANK_WEIGHT", f"{args.proto_rank_weight:.3f}")
            updated = set_control(updated, "SED_RANK_WEIGHT", f"{1.0 - args.proto_rank_weight:.3f}")
            changed = True
        if args.tiny_hour_prior_lambda is not None and "TINY_HOUR_PRIOR_LAMBDA" in src:
            updated = set_control(updated, "TINY_HOUR_PRIOR_LAMBDA", f"{args.tiny_hour_prior_lambda:.2f}")
            changed = True
        if updated != src:
            cell["source"] = updated.splitlines(keepends=True)

    if not changed:
        raise SystemExit("No controls updated")
    NOTEBOOK.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Updated {NOTEBOOK}")


if __name__ == "__main__":
    main()
