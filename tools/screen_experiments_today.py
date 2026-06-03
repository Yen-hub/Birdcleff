#!/usr/bin/env python3
"""Screen hard-proto experiment variants against grouped OOF gate."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

ANCHOR = Path("reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv")
PROTO = Path("kaggle_kernel_pcen_fulltrain_validation_luciayen_output_v1/submission_protossm.csv")

VARIANTS = [
    ("w055_all3", "undtin1,magant1,517063", 0.55),
    ("magant1_w060", "magant1", 0.60),
    ("w050_mag517", "magant1,517063", 0.50),
    ("w060_all3", "undtin1,magant1,517063", 0.60),
    ("w040_all3", "undtin1,magant1,517063", 0.40),
]


def main() -> None:
    out_dir = Path("reports/experiment_screen_today")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, labels, weight in VARIANTS:
        cand = out_dir / f"{name}.csv"
        subprocess.run(
            [
                "python",
                "tools/apply_hard_taxa_proto_overlay.py",
                "--anchor",
                str(ANCHOR),
                "--sidecar",
                str(PROTO),
                "--labels",
                labels,
                "--weight",
                str(weight),
                "--out",
                str(cand),
            ],
            check=True,
        )
        rep = out_dir / name
        rep.mkdir(exist_ok=True)
        subprocess.run(
            [
                "python",
                "tools/report_slice_oof.py",
                "--anchor",
                str(ANCHOR),
                "--candidate",
                str(cand),
                "--out-dir",
                str(rep),
            ],
            check=True,
        )
        gate = json.loads((rep / "gate_summary.json").read_text())[0]
        hard = {
            h["label"]: round(h["delta_auc"], 4)
            for h in gate["hard_labels"]
            if h["delta_auc"] != 0
        }
        row = {
            "name": name,
            "labels": labels,
            "weight": weight,
            "passes_gate": gate["passes_gate"],
            "delta_auc": gate["headline_delta_auc"],
            "negative_slices": gate["negative_grouped_slices"],
            "hard_deltas": hard,
        }
        rows.append(row)
        status = "PASS" if gate["passes_gate"] else "FAIL"
        print(
            f"{name:14} {status:4} dAUC={gate['headline_delta_auc']:.6f} "
            f"neg={gate['negative_grouped_slices']} hard={hard}"
        )

    (out_dir / "screen_summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
