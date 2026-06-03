# Push to GitHub

The repository is initialized locally with an initial commit. GitHub CLI is installed but **not authenticated** on this machine.

## One-time setup

```powershell
gh auth login
```

Choose: GitHub.com → HTTPS → Login with browser (or paste a token).

## Create repo and push

From the project root (repo: [Yen-hub/Birdcleff](https://github.com/Yen-hub/Birdcleff)):

```powershell
cd c:\Users\lucia\Downloads\BirdClef

git remote add origin https://github.com/Yen-hub/Birdcleff.git
git branch -M main
git push -u origin main
```

If the repo already has a remote:

```powershell
git remote set-url origin https://github.com/Yen-hub/Birdcleff.git
git push -u origin main
```

## Alternative: token without interactive login

```powershell
$env:GH_TOKEN = "ghp_your_token_here"
gh repo create birdclef-2026 --private --source=. --remote=origin --push
```

## What is included

- All `kaggle_kernel_*` sources and metadata
- `tools/` validation and tuning scripts
- `reports/` gate summaries and experiment artifacts
- `docs/METHODS.md` — full method & submission documentation
- `research/` HF recipe sources
- Baseline `train.py`, `infer.py`, `src/`

## Excluded (see `.gitignore`)

- Competition audio (`data/raw/train_audio/`, zip)
- Model weights (`*.pt`, `outputs/`)
- Kaggle credentials (`.kaggle/`)
- Large prediction CSVs in `data/external/` and `kaggle_kernel_*_output*/` (regenerate from kernels)
- Large report OOF CSVs (gate JSON summaries are included)
