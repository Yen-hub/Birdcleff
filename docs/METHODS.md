# BirdCLEF+ 2026 — Methods & Submission Log

Comprehensive documentation of every method, kernel branch, local validation gate, and Kaggle submission used in this repository.

**Competition:** [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026)  
**Metric:** Macro ROC-AUC (multi-label, 5-second soundscape windows)  
**Kaggle user:** `luciayen`  
**Best public LB achieved:** **0.950** (plateau from ~2026-05-28 onward)  
**Local labeled soundscape OOF (anchor):** ~**0.997** macro AUC vs ~**0.950** public → generalization gap, not local underfit

---

## Table of contents

1. [Decision framework](#decision-framework)
2. [Production anchor stack (0.950)](#production-anchor-stack-0950)
3. [Submission history (chronological)](#submission-history-chronological)
4. [Method catalog by category](#method-catalog-by-category)
5. [Hard-taxa ProtoSSM overlay](#hard-taxa-protossm-overlay)
6. [Sidecars & post-processing](#sidecars--post-processing)
7. [Train-time experiments (closed)](#train-time-experiments-closed)
8. [External teacher screen](#external-teacher-screen)
9. [Late-stage new-signal research](#late-stage-new-signal-research)
10. [Kaggle kernels index](#kaggle-kernels-index)
11. [Local tooling](#local-tooling)
12. [Lessons & outcome](#lessons--outcome)

---

## Decision framework

All candidate changes were evaluated with **grouped soundscape OOF** on labeled train soundscapes before submission:

| Tool | Purpose |
|------|---------|
| `tools/report_slice_oof.py` | Compare candidate vs anchor; slice by site / date / hour / soundscape |
| `tools/validate_soundscape_predictions.py` | Load predictions, build truth, compute macro AUC |
| Hard labels | `undtin1`, `magant1`, `517063`, `1491113`, `1595929`, `25073` |

**Gate criteria** (`report_slice_oof.py`):

- Headline ΔAUC ≥ 0 vs anchor
- ≥1 hard-label win (ΔAUC ≥ threshold)
- No hard-label losses (ΔAUC < −0.01)
- Slice stability: enough positive slices, bounded negative slices

**Rule adopted:** No submit without passing gate — except early exploration before gate tooling was formalized.

Anchor OOF reference CSV: `reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv`

---

## Production anchor stack (0.950)

The final production pipeline is the **Proto55 anchor** Kaggle notebook:

| Item | Value |
|------|-------|
| **Kernel slug** | `luciayen/bc26-0950-proto55-pcen-2class` |
| **Local dir** | `kaggle_kernel_0950_proto55_2class_luciayen/` |
| **Notebook** | `birdclef26-taxonomy-smoothed-poweroptimization.ipynb` |
| **Public score** | **0.950** |

### Architecture (inference stack)

1. **Perch v2 ONNX** — Google bird vocalization classifier embeddings / scores  
2. **Tucker distilled SED** — EfficientNet-B0 backbone, Perch-distilled, public ONNX sidecar (`tuckerarrants/bc2026-distilled-sed-public`)  
3. **ProtoSSM / rank residual** — Yukizushi Perch+Proto residual SSM train fork; rank-weighted blend into submission  
4. **BirdNET v2.4 sidecar** — TFLite global 6k model scan/blend  
5. **PCEN sidecars** — Pilkwang exp001 / exp002 weak-audio sidecars (5s / 10s)  
6. **Taxonomy smoothing + power optimization** — Genus/class hierarchical smoothing and tax-rank power opt (Beicicc / Karnak lineage)  
7. **Tiny hour-prior overlay** — Karnak hour-prior λ blend (optional; disabled in v7)  
8. **Weak-label temporal overlay** — fusfly1 (0.3), strher2 (0.6) from OOF tuning  
9. **Hard-taxa ProtoSSM overlay** — See [below](#hard-taxa-protossm-overlay); grouped-OOF gated

### Key datasets (Kaggle inputs)

- `tuckerarrants/birdclef-2026-waveform-cache`
- `tuckerarrants/bc2026-distilled-sed-public`
- `tuckerarrants/perch-v2-no-dft-onnx`
- `hideyukizushi/bird26-reprod-perch-proto-residualssm-train-s7177` (kernel source)
- Pilkwang sidecar datasets, BirdNET model, competition `birdclef-2026`

### Strict 2-class PCEN

Anchor uses **strict 2-class PCEN** gating for sidecar activation (validated in Proto55 SED45 submit).

---

## Submission history (chronological)

All submissions use filename `submission.csv`. **Public scores** from Kaggle API (2026-06-03).

| Date (UTC) | Submission description (exact Kaggle name) | Public LB | Notes |
|------------|--------------------------------------------|-----------|-------|
| 2026-05-21 15:25 | smoke baseline notebook submission | 0.497 | Initial smoke test |
| 2026-05-21 16:02 | ProtoSSM v5 maximum ensemble public-kernel candidate | — | Failed / unscored |
| 2026-05-21 19:38 | ProtoSSM v5 patched valid public-shape fallback | 0.922 | Early ProtoSSM |
| 2026-05-22 04:05 | Pantanal Distill V18 public-kernel candidate patched valid fallback | — | External kernel probe |
| 2026-05-22 06:33 | ProtoSSM v5 plus OOF thresholds runtime-safe candidate | — | — |
| 2026-05-22 08:27 | ProtoSSM v5 safe postprocess variant delta025 rank04 | 0.923 | — |
| 2026-05-22 10:21 | ProtoSSM v5 safe variant rank035 delta030 | — | — |
| 2026-05-22 12:14 | ProtoSSM v5 runtime-stable rank04 delta025 no residual single shift | 0.923 | — |
| 2026-05-23 04:46 | 0.946 public Updated Perch SED fork | 0.946 | Pre-plateau SED fork |
| 2026-05-23 13:41 | 0.947 public pipeline ONNX-only no BirdNET scan | 0.944 | ONNX-only variant |
| 2026-05-23 19:39 | EoS6 PCEN rank sidecar validated dry run | 0.949 | PCEN sidecar |
| 2026-05-24 10:44 | NFNet LPrior075 selective validated dry run | 0.949 | NFNet sidecar |
| 2026-05-24 13:45 | Gate v67 EoS5 postprocess Model7 artifact validated dry run | 0.948 | Chaney gate lineage |
| 2026-05-24 16:13 | PCEN Exp001 sidecar self-tested dry run | 0.949 | PCEN exp001 |
| 2026-05-28 12:47 | Patched EoS9 taxonomy smoothing safe-align validated | 0.950 | **Plateau begins** |
| 2026-05-28 14:29 | EoS9 safe-align w020 013 967 taxonomy smoothing | 0.950 | Tax smoothing sweep |
| 2026-05-28 16:22 | EoS9 safe-align genus-only taxonomy smoothing | 0.950 | Genus-only smooth |
| 2026-05-29 05:06 | Tax smooth PowerOpt BirdNET sidecar dry-run fixed validated | 0.950 | PowerOpt + BirdNET |
| 2026-05-29 07:09 | Exp070 public0952 Perch classwise probes safe dry-run validated | 0.899 | Chen exp070 probe (regression) |
| 2026-05-29 10:01 | Karnak HourPrior L30 v2 safe-align validated | 0.949 | Hour prior |
| 2026-05-29 11:55 | Acoustic Prior Field Fusion valid dry-run BirdNET anchor kept | 0.949 | Pilkwang acoustic prior |
| 2026-05-29 19:15 | 0950 anchor tiny hour-prior overlay validated | 0.950 | Tiny hour prior → plateau |
| 2026-05-30 06:19 | 0950 bold composite sidecars validated | 0.950 | Composite sidecars |
| 2026-05-30 17:28 | Proto55 SED45 strict 2class PCEN validated | 0.950 | Strict 2-class PCEN |
| 2026-05-31 16:56 | Proto55 anchor with BirdNET, strict 2-class PCEN, and OOF weak-label temporal overlay (fusfly1 0.3, strher2 0.6). | 0.950 | **Main anchor** |
| 2026-06-01 14:26 | Public teacher LB probe before pivot | **0.637** | Standalone public teacher — failed |
| 2026-06-02 04:57 | Hard-taxa proto overlay undtin1 magant1 517063 w0.4 grouped-OOF gated | 0.950 | **v3: overlay skipped** (row_id bug) |
| 2026-06-02 07:24 | Hard-proto overlay v4 fixed dry-run projection undtin1 magant1 517063 w0.4 | 0.950 | **v4: overlay applied** |
| 2026-06-02 10:31 | Hard-proto w0.60 all3 OOF-gated dry-run projection | 0.950 | **v5** — champion candidate |
| 2026-06-02 10:44 | Hard-proto w0.55 all3 OOF-gated dry-run projection | 0.950 | **v6** |
| 2026-06-02 10:54 | Hard-proto w0.60 no hour-prior overlay stack | 0.950 | **v7** — champion candidate |

### Recommended private-LB submissions

| Name | Kernel v | Config | Grouped OOF gate |
|------|----------|--------|------------------|
| **Hard-proto v5** | 5 | w=0.60, labels undtin1+magant1+517063 | PASS (ΔAUC +0.00035) |
| **Hard-proto v7** | 7 | w=0.60, λ_hour=0 | PASS (ΔAUC +0.00035) |

Public LB insensitive to all hard-proto variants; held for possible private lift.

---

## Method catalog by category

### A. Core ensemble (anchor)

| Method | Description | Kernel / path | Public LB impact |
|--------|-------------|---------------|------------------|
| Perch v2 ONNX | Embedding/classifier backbone | Competition + ONNX datasets | Foundational |
| Tucker SED ONNX | Distilled EfficientNet SED sidecar | `bc2026-distilled-sed-public` | 0.946→0.950 path |
| ProtoSSM rank blend | Residual SSM on Perch prototypes | hideyukizushi kernel source | 0.922→0.950 |
| BirdNET sidecar | TFLite 6k species scan | shadiakiki1 model | Plateau stack |
| PCEN sidecars | Weak-audio PCEN exp001/002 | pilkwang datasets | ~0.949–0.950 |
| Taxonomy smoothing | Genus/class hierarchical smooth | Nina EoS9 lineage | 0.950 |
| Power optimization | Tax-rank power opt | beicicc / karnakbayev | 0.950 |
| Tiny hour-prior | Hour-of-day prior blend | karnak hourprior L30 | 0.949–0.950 |
| Weak temporal overlay | fusfly1 0.3, strher2 0.6 | `tune_weak_label_sidecars.py` | 0.950 |

### B. Hard-taxa ProtoSSM overlay

| Method | Description | Gate | Public LB |
|--------|-------------|------|-----------|
| Static w0.40 overlay | Blend proto rank CSV on 3 hard taxa | PASS (`reports/slice_oof/hard_proto_overlay/`) | 0.950 (v3 skipped, v4+ applied) |
| Weight sweep w0.55–0.60 | OOF screen `reports/experiment_screen_today/` | PASS all3 | 0.950 |
| Full-grid static overlay | All hard labels grid | FAIL (11 negative slices) | Not submitted |
| magant1-only w0.60 | Single-label overlay | FAIL gate | Not submitted |

**Patch tool:** `tools/patch_anchor_hard_proto_overlay.py` — adds dry-run row projection (BirdNET-style) so overlay works on 3-row dry-run vs 240-row proto CSV.

### C. Post-processing & sidecar probes

| Method | Submission name | Public LB | Outcome |
|--------|-----------------|-----------|---------|
| NFNet LPrior075 | NFNet LPrior075 selective validated dry run | 0.949 | Kept in exploration |
| Chaney Gate v67 | Gate v67 EoS5 postprocess Model7 artifact validated dry run | 0.948 | Not in final |
| Acoustic Prior Field | Acoustic Prior Field Fusion valid dry-run BirdNET anchor kept | 0.949 | Not in final |
| Chen Exp070 / R0952 | Exp070 public0952 Perch classwise probes safe dry-run validated | 0.899 | **Rejected** |
| Bold composite | 0950 bold composite sidecars validated | 0.950 | In anchor family |

### D. Proto / SED tuning (local)

| Method | Tool | Outcome |
|--------|------|---------|
| Proto+SED anchor rank tuning | `tools/tune_proto_sed_anchor.py` | `best_proto_sed_rank_anchor.csv` |
| PCEN sidecar gate tuning | `tools/tune_pcen_sidecar_gates.py` | Sidecar weights |
| AUC residual priors | `tools/tune_auc_residual_priors.py` | Prior weights |
| Rank anchor from branches | `tools/build_rank_anchor_from_branches.py` | Combined rank CSV |

---

## Hard-taxa ProtoSSM overlay

### Motivation

Three taxa consistently underperformed on grouped OOF slices: **`undtin1`**, **`magant1`**, **`517063`**. ProtoSSM rank predictions showed positive per-label ΔAUC vs anchor on labeled soundscapes.

### Blend formula

For each hard label `L` with weight `w`:

```text
submission[L] = (1 - w) * anchor[L] + w * proto[L]
```

### OOF gate results (w=0.40)

| Label | ΔAUC vs anchor |
|-------|----------------|
| undtin1 | +0.011 |
| magant1 | +0.008 |
| 517063 | +0.002 |

Gate: **PASS** — `reports/slice_oof/hard_proto_overlay/gate_summary.json`

### v3 bug

Submission **"Hard-taxa proto overlay undtin1 magant1 517063 w0.4 grouped-OOF gated"** logged:

```text
[hard-proto] no shared row_ids between submission and proto CSV; skipping
```

Dry-run had 3 test rows; proto CSV had 240 train rows. Scored **0.950** (null variant).

### v4 fix

BirdNET-style **row projection** in dry-run: map test row_ids onto proto CSV rows. Confirmed in kernel log. Still **0.950** public.

### Weight experiments (2026-06-02)

| Variant | Kaggle submission name | w | Gate | Public |
|---------|------------------------|---|------|--------|
| v5 | Hard-proto w0.60 all3 OOF-gated dry-run projection | 0.60 | PASS | 0.950 |
| v6 | Hard-proto w0.55 all3 OOF-gated dry-run projection | 0.55 | PASS | 0.950 |
| v7 | Hard-proto w0.60 no hour-prior overlay stack | 0.60, λ=0 | PASS | 0.950 |

---

## Sidecars & post-processing

Detailed kernel directories under `kaggle_kernel_*`:

| Sidecar | Directory | Role |
|---------|-----------|------|
| PCEN exp001 | `kaggle_kernel_beicicc_pcen_exp001*` | PCEN weak-audio sidecar |
| PCEN fulltrain val | `kaggle_kernel_pcen_*` | Full-grid PCEN validation |
| Karnak hour prior | `kaggle_kernel_karnak_hourprior_l30*` | Hour-of-day prior |
| Karnak hier tax | `kaggle_kernel_karnak_hier_tax*` | Hierarchical taxonomy |
| Pilkwang acoustic prior | `kaggle_kernel_pilkwang_acoustic_prior*` | Acoustic field fusion |
| Beicicc tax smooth power | `kaggle_kernel_beicicc_tax_smooth_power*` | Tax + power opt |
| Nina EoS9 | `kaggle_kernel_nina_eos9*` | Taxonomy smoothing variants |
| NFNet LPrior | `kaggle_kernel_nfnet_lprior075*` | NFNet sidecar |
| Chaney gates | `kaggle_kernel_chaney_gate_*` | Postprocess gates |
| Anthony ensemble | `kaggle_kernel_anthony_*` | External ensemble probes |
| R0952 sidecar | `kaggle_kernel_r0952_sidecar*` | Chen 0.952 hybrid (backlog) |

---

## Train-time experiments (closed)

### Pseudo-SED fine-tune

| Version | Kernel | OOF macro | Gate |
|---------|--------|-----------|------|
| v7–v10 | `luciayen/bc26-pseudo-sed-fine-tune` | 0.72–0.81 | **FAIL** |
| v9 baseline | — | 0.7168 | Overfit on pseudo |

Tools: `tools/patch_pseudo_sed_kernel.py`, `tools/train_pseudo_sed_surrogate.py`, `tools/generate_*_pseudo_manifest.py`

**Outcome:** Pseudo labels caused OOF collapse; branch closed.

### HGNet full-grid

| Item | Value |
|------|-------|
| Kernel | `luciayen/bc26-hgnet-fulltrain-grid` |
| ΔAUC vs anchor | **−0.102** |
| Gate | **FAIL** |

Report: `reports/slice_oof/hgnet_grid/gate_summary.json`

### Public teacher standalone

| Item | Value |
|------|-------|
| Submission | **Public teacher LB probe before pivot** |
| Public LB | **0.637** |
| Gate | **FAIL** (−0.224 headline ΔAUC) |

Kernel: `kaggle_kernel_public_teacher_submit_luciayen/`

### Tucker SED soundscape retrain (late pivot)

| Item | Value |
|------|-------|
| Kernel | `luciayen/bc26-sed-soundscape-retrain-oof` |
| Recipe | Tucker BirdSED V2 + Perch distill, 5-fold GroupKFold, 10 epochs |
| Goal | Export `soundscape_oof_predictions.csv` for local gate |
| Outcome | **Kaggle 12h timeout** after fold 0 ~epoch 6; no OOF export |
| Fix applied | v2: `enable_internet=true` for timm HF weights |

Tools: `tools/build_sed_retrain_kernel.py`, `tools/screen_sed_retrain_oof.py`  
Log: `reports/sed_retrain_oof/output/bc26-sed-soundscape-retrain-oof.log`

Partial training metrics (fold 0, before timeout): non-S22 macro AUC reached ~**0.89** on validation during training — promising but incomplete.

### Bird-MAE-Large fold-0 probe

| Item | Value |
|------|-------|
| Kernel | `luciayen/bc26-birdmae-fold0-probe` |
| Source | HF `minalkharat12/birdclef-2026-solution` |
| Config | 4 epochs, fold 0, batch 8 |
| Val cmAP | **0.0072** |
| Val AUROC | **~0.489** (random) |
| Outcome | **Closed** — focal-only recipe did not transfer |

Tools: `tools/build_birdmae_probe_kernel.py`  
Artifacts: `reports/birdmae_fold0_probe/output/`

---

## External teacher screen

**Tool:** `tools/batch_teacher_screen.py`  
**Ranking:** `reports/teacher_screen/ranking.csv`

13 external full-train prediction sets screened vs anchor on grouped soundscape OOF. **Zero passed gate.**

| Candidate | Headline ΔAUC | Passes gate |
|-----------|---------------|-------------|
| PCEN protossm sidecar | −0.0038 | No |
| PCEN SED | −0.0003 | No |
| HGNet | −0.102 | No |
| Public teacher | −0.224 | No |
| Teddy Perch distilled | −0.292 | No |
| abhiiiish OpenVINO | −0.344 | No |
| Minerva / Brigli / Lixin / Harishk B0 | −0.47 to −0.60 | No |

Validation kernels: `kaggle_kernel_*_validation_luciayen/`

---

## Late-stage new-signal research

Documented in `reports/new_signal_research.json` and `reports/pivot_summary.json`.

**Conclusion:** Public 0.950 plateau insensitive to anchor post-proc and hard-proto overlays. New lift requires train-time model with grouped OOF gate pass.

Ranked tracks:

1. Tucker SED retrain OOF — **timeout**
2. Bird-MAE — **failed probe**
3. Iter-pseudo hard-taxa — deprioritized
4. R0952 hybrid sidecar — backlog

---

## Kaggle kernels index

### Production

| Slug | Local directory |
|------|-----------------|
| `luciayen/bc26-0950-proto55-pcen-2class` | `kaggle_kernel_0950_proto55_2class_luciayen/` |

### Experiment / validation

| Slug | Local directory |
|------|-----------------|
| `luciayen/bc26-sed-soundscape-retrain-oof` | `kaggle_kernel_sed_soundscape_retrain_luciayen/` |
| `luciayen/bc26-birdmae-fold0-probe` | `kaggle_kernel_birdmae_fold0_luciayen/` |
| `luciayen/bc26-pseudo-sed-fine-tune` | `kaggle_kernel_pseudo_sed_finetune_luciayen/` |
| `luciayen/bc26-hgnet-fulltrain-grid` | `kaggle_kernel_hgnet_fulltrain_grid_luciayen/` |
| `luciayen/bc26-public-teacher-submit` | `kaggle_kernel_public_teacher_submit_luciayen/` |

Many historical probe kernels live in top-level `kaggle_kernel_*` folders with matching `*_output*` artifact dirs.

---

## Local tooling

| Script | Purpose |
|--------|---------|
| `tools/report_slice_oof.py` | Grouped OOF gate vs anchor |
| `tools/validate_soundscape_predictions.py` | Prediction evaluation core |
| `tools/patch_anchor_hard_proto_overlay.py` | Patch anchor with hard-proto overlay |
| `tools/apply_hard_taxa_proto_overlay.py` | Local overlay application |
| `tools/tune_weak_label_sidecars.py` | Weak-label sidecar tuning |
| `tools/tune_proto_sed_anchor.py` | Proto+SED rank anchor tuning |
| `tools/batch_teacher_screen.py` | Screen external teachers |
| `tools/build_sed_retrain_kernel.py` | Build SED retrain kernel |
| `tools/screen_sed_retrain_oof.py` | Download SED OOF + run gate |
| `tools/build_birdmae_probe_kernel.py` | Build Bird-MAE probe kernel |
| `tools/run_experiment_submit.py` | Experiment submit workflow |
| `tools/set_anchor_experiment_knobs.py` | Set kernel env knobs |
| `tools/screen_experiments_today.py` | Batch OOF screen experiments |

### Baseline train/infer (early project)

| Script | Purpose |
|--------|---------|
| `train.py` | EfficientNet focal baseline |
| `infer.py` | Checkpoint → submission |
| `src/birdclef2026/` | Data & model modules |

---

## Lessons & outcome

1. **0.950 public plateau** — Dozens of validated sidecar/post-proc variants converged to the same score; local OOF ~0.997 did not predict public gains.
2. **Grouped OOF gate** — Successfully filtered bad branches (teachers, HGNet, pseudo-SED) but **hard-proto passes did not generalize** to public LB.
3. **Submission discipline** — v3 overlay bug wasted a slot; dry-run row projection fix (v4) was essential.
4. **Train-time pivot too late** — Full 5×10 SED retrain could not finish in Kaggle 12h GPU limit; should have scoped to 1-fold / fewer epochs earlier.
5. **Bird-MAE HF notebook** — Required proper indentation from curl download; 4-epoch focal probe was insufficient.

**Final competitive position:** Public **0.950** with anchor + optional hard-proto v5/v7 for private LB. No evidence-backed method broke the plateau before competition end.

---

## Report artifacts

| Path | Contents |
|------|----------|
| `reports/experiment_runs_today/` | Hard-proto v5–v7 submit artifacts |
| `reports/experiment_screen_today/` | OOF weight screens |
| `reports/slice_oof/` | Gate summaries per candidate |
| `reports/teacher_screen/` | 13-teacher ranking |
| `reports/proto_sed_anchor_tuning/` | Anchor rank CSV |
| `reports/sed_retrain_oof/` | SED retrain logs |
| `reports/birdmae_fold0_probe/` | Bird-MAE probe output |
