# BirdCLEF+ 2026

Kaggle [BirdCLEF+ 2026](https://www.kaggle.com/competitions/birdclef-2026) solution development.

**GitHub:** [Yen-hub/Birdcleff](https://github.com/Yen-hub/Birdcleff)  
**Kaggle user:** `luciayen`  
**Best public LB:** 0.950 (macro ROC-AUC)  
**Production kernel:** `luciayen/bc26-0950-proto55-pcen-2class`

## Documentation

| Doc | Contents |
|-----|----------|
| **[docs/METHODS.md](docs/METHODS.md)** | Full method catalog, every submission name & score, gates, kernels, lessons |
| [reports/pivot_summary.json](reports/pivot_summary.json) | Late-stage track status |
| [reports/new_signal_research.json](reports/new_signal_research.json) | New-signal research notes |

## Repository layout

```text
kaggle_kernel_*/          Kaggle notebook/script sources + metadata
tools/                    Local OOF gates, tuning, kernel builders
reports/                  Gate summaries, experiment artifacts, logs
research/                 External recipe sources (SED, Bird-MAE HF)
src/birdclef2026/         Early baseline modules
train.py / infer.py       Focal baseline train & infer
data/raw/                 Competition CSVs (audio excluded from git)
```

## Quick start (local baseline)

```powershell
python train.py --epochs 1 --max-train 256 --max-valid 256 --batch-size 16 --num-workers 0
python infer.py --checkpoint outputs/efficientnet_b0_fold0/best.pt --data-dir data/raw --out submission.csv
```

## Grouped OOF gate

Compare a candidate prediction CSV to the anchor:

```powershell
python tools/report_slice_oof.py `
  --anchor reports/proto_sed_anchor_tuning/best_proto_sed_rank_anchor.csv `
  --candidate path/to/candidate.csv `
  --out-dir reports/slice_oof/my_candidate
```

## Champion submissions (private LB candidates)

| Name | Kaggle description |
|------|------------------|
| Anchor | Proto55 anchor with BirdNET, strict 2-class PCEN, weak-label overlay |
| Hard-proto v5 | Hard-proto w0.60 all3 OOF-gated dry-run projection |
| Hard-proto v7 | Hard-proto w0.60 no hour-prior overlay stack |

See [docs/METHODS.md](docs/METHODS.md) for the complete submission log (30+ entries).

## Data

Download competition data from Kaggle into `data/raw/`. Audio directories are gitignored due to size.
