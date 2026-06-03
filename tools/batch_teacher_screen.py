#!/usr/bin/env python3
"""Batch grouped slice OOF screen for fulltrain validation outputs."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ANCHOR = ROOT / "reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv"

# Anchor weak slices from prior slice reports (site/date stress).
WEAK_SLICES: list[tuple[str, str]] = [
    ("site", "S15"),
    ("site", "S18"),
    ("date", "20211026"),
    ("date", "20211121"),
    ("date", "20211123"),
    ("date", "20211127"),
    ("date", "20211128"),
    ("date", "20211215"),
]

HARD_LABELS = ["undtin1", "magant1", "517063", "1491113", "1595929", "25073"]

DEFAULT_CANDIDATES: list[tuple[str, Path]] = [
    ("hgnet_b0", ROOT / "data/external/harishk_b0_val_output_v3/harishk_b0_fulltrain_predictions.csv"),
    ("hgnet_b0_v1", ROOT / "data/external/harishk_b0_val_output/harishk_b0_fulltrain_predictions.csv"),
    ("hgnet_onnx", ROOT / "kaggle_kernel_hgnet_fulltrain_validation_luciayen_output_v2/hgnet_fulltrain_predictions.csv"),
    ("minerva_ensemble", ROOT / "data/external/minerva_brigli_val_output/minerva_brigli_fulltrain_predictions.csv"),
    ("minerva_b0", ROOT / "data/external/minerva_brigli_val_output/minerva_b0_fulltrain_predictions.csv"),
    ("brigli_b2", ROOT / "data/external/minerva_brigli_val_output/brigli_b2_fulltrain_predictions.csv"),
    ("abhiiiish_openvino", ROOT / "data/external/abhiiiish_openvino_val_output/abhiiiish_openvino_fulltrain_predictions.csv"),
    ("lixin_v27", ROOT / "data/external/lixin_v27_val_output/lixin_v27_fulltrain_predictions.csv"),
    ("teddy_perch_distilled", ROOT / "data/external/teddy_perch_distilled_val_output/teddy_perch_distilled_fulltrain_predictions.csv"),
    ("public_teacher", ROOT / "data/external/public_teacher_val_output/public_teacher_fulltrain_predictions.csv"),
    ("public_teacher_grid", ROOT / "data/external/public_teacher_grid_output/public_teacher_fulltrain_grid_predictions.csv"),
    ("pcen_sed_fullgrid", ROOT / "kaggle_kernel_pcen_fulltrain_validation_luciayen_output_v1/submission_sed.csv"),
    ("pcen_proto_fullgrid", ROOT / "kaggle_kernel_pcen_fulltrain_validation_luciayen_output_v1/submission_protossm.csv"),
]


def discover_candidates(extra: list[Path]) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    seen: set[Path] = set()
    for name, path in DEFAULT_CANDIDATES + [(p.stem, p) for p in extra]:
        path = path.resolve()
        if path in seen or not path.exists():
            continue
        seen.add(path)
        out.append((name, path))
    return out


def rank_candidates(
    headline: pd.DataFrame,
    label_delta: pd.DataFrame,
    slice_delta: pd.DataFrame,
    gates: list[dict[str, object]],
) -> pd.DataFrame:
    gate_by_name = {g["candidate"]: g for g in gates}
    rows: list[dict[str, object]] = []
    for _, head in headline[headline["role"] == "candidate"].iterrows():
        name = str(head["candidate"])
        ld = label_delta[label_delta["candidate"] == name]
        hard = ld[ld["label"].isin(HARD_LABELS)].copy()
        sd = slice_delta[slice_delta["candidate"] == name].copy()
        weak = sd[sd.apply(lambda r: (r["slice_type"], str(r["slice"])) in WEAK_SLICES, axis=1)]

        hard_wins = int((hard["delta_auc"] >= 0.01).sum()) if len(hard) else 0
        hard_losses = int((hard["delta_auc"] < -0.01).sum()) if len(hard) else 0
        hard_mean = float(hard["delta_auc"].mean()) if len(hard) else float("nan")
        weak_mean = float(weak["delta_auc"].mean()) if len(weak) else float("nan")
        weak_wins = int((weak["delta_auc"] > 0).sum()) if len(weak) else 0

        gate = gate_by_name.get(name, {})
        composite = (
            hard_wins * 3.0
            + max(hard_mean, -0.05) * 20.0
            + max(weak_mean, -0.05) * 10.0
            + float(head.get("delta_auc_vs_anchor", 0.0) or 0.0) * 5.0
            - hard_losses * 4.0
        )
        rows.append(
            {
                "candidate": name,
                "path": head["path"],
                "rows": head["rows"],
                "headline_delta_auc": head.get("delta_auc_vs_anchor"),
                "passes_gate": bool(gate.get("passes_gate", False)),
                "hard_wins": hard_wins,
                "hard_losses": hard_losses,
                "hard_mean_delta": hard_mean,
                "weak_slice_mean_delta": weak_mean,
                "weak_slice_wins": weak_wins,
                "composite_score": composite,
            }
        )
    return pd.DataFrame(rows).sort_values(
        ["passes_gate", "composite_score", "hard_wins", "hard_mean_delta"],
        ascending=[False, False, False, False],
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--anchor", type=Path, default=DEFAULT_ANCHOR)
    parser.add_argument("--candidate", action="append", default=[], type=Path)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "reports/teacher_screen")
    args = parser.parse_args()

    candidates = discover_candidates(args.candidate)
    if not candidates:
        raise SystemExit("No candidate prediction files found")

    manifest = [{"name": n, "path": str(p)} for n, p in candidates]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "candidates.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    cmd = [
        sys.executable,
        str(ROOT / "tools/report_slice_oof.py"),
        "--root",
        str(args.root),
        "--anchor",
        str(args.anchor),
        "--out-dir",
        str(args.out_dir),
    ]
    for _, path in candidates:
        cmd.extend(["--candidate", str(path)])
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    headline = pd.read_csv(args.out_dir / "headline.csv")
    label_delta = pd.read_csv(args.out_dir / "candidate_per_label_delta.csv")
    slice_delta = pd.read_csv(args.out_dir / "candidate_slice_delta.csv")
    gates = json.loads((args.out_dir / "gate_summary.json").read_text(encoding="utf-8"))

    ranking = rank_candidates(headline, label_delta, slice_delta, gates)
    ranking.to_csv(args.out_dir / "ranking.csv", index=False)

    hard_detail = label_delta[label_delta["label"].isin(HARD_LABELS)].copy()
    hard_detail.to_csv(args.out_dir / "hard_label_delta.csv", index=False)

    weak_keys = pd.DataFrame(WEAK_SLICES, columns=["slice_type", "slice"])
    weak_detail = slice_delta.merge(weak_keys, on=["slice_type", "slice"], how="inner")
    weak_detail.to_csv(args.out_dir / "weak_slice_delta.csv", index=False)

    top = ranking.iloc[0].to_dict() if len(ranking) else {}
    summary = {
        "candidates_screened": len(ranking),
        "gate_passes": int(ranking["passes_gate"].sum()) if len(ranking) else 0,
        "top_candidate": top.get("candidate"),
        "top_path": top.get("path"),
        "top_composite": top.get("composite_score"),
        "top_hard_wins": top.get("hard_wins"),
        "top_hard_mean_delta": top.get("hard_mean_delta"),
        "top_weak_mean_delta": top.get("weak_slice_mean_delta"),
        "top_passes_gate": top.get("passes_gate"),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Wrote ranking to {args.out_dir / 'ranking.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
