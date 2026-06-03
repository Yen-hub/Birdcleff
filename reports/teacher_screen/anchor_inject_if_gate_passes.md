# Anchor inject (only if pseudo-SED grouped OOF passes)

## Gate (required before any of this)

Run `tools/report_slice_oof.py` on exported SED predictions vs
`reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv`.

Pass criteria (same as teacher screen):

- Headline grouped OOF delta >= 0
- >= 1 hard taxon win (`undtin1`, `magant1`, `517063`, `1491113`, …)
- 0 hard taxon losses
- Weak slices (S15, S18, autumn dates) not degraded

## If gate passes

1. Export new SED ONNX from `luciayen/bc26-pseudo-sed-finetune` infer run.
2. Upload/replace Tucker distilled SED dataset or attach as new dataset in anchor kernel.
3. In `kaggle_kernel_0950_proto55_2class_luciayen`:
   - Keep `PROTO_RANK_WEIGHT = 0.550` initially.
   - Test `PROTO_RANK_WEIGHT = 0.520` (SED 0.480) if SED OOF wins are broad, not single-label.
4. Re-run slice OOF on full anchor rank CSV before submit.
5. One submit only after anchor-level gate passes.

## Do not

- Bump SED weight without grouped OOF on hard taxa.
- Submit pseudo-SED branch alone (v5/v6 showed poor generalization).
- Re-use anchor-on-anchor full11k pseudo without disagreement filter.
