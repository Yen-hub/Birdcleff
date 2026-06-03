from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

from src.birdclef2026.data import AudioConfig, MelFrontend, read_audio, soundscape_rows_for_submission
from src.birdclef2026.model import SpecClassifier


@torch.no_grad()
def predict_clip(model, frontend, path: Path, offset: float, cfg: AudioConfig, device: torch.device) -> np.ndarray:
    waveform = read_audio(path, cfg, offset=offset, random_crop=False)
    spec = frontend(waveform).unsqueeze(0).unsqueeze(0).to(device)
    logits = model(spec)
    return torch.sigmoid(logits).squeeze(0).cpu().numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/raw")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", default="submission.csv")
    parser.add_argument("--model", default=None)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    sample = pd.read_csv(data_dir / "sample_submission.csv")
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    labels = [str(x) for x in ckpt["labels"]]
    cfg = AudioConfig(**ckpt.get("cfg", {}))
    model_name = args.model or ckpt.get("args", {}).get("model", "efficientnet_b0")

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    model = SpecClassifier(model_name, len(labels), pretrained=False)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    frontend = MelFrontend(cfg).to(device).eval()

    rows = soundscape_rows_for_submission(data_dir, sample)
    if rows and not rows[0]["path"].exists():
        print("test_soundscapes is empty; writing sample-shaped zeros as a local placeholder.")
        sample.to_csv(args.out, index=False)
        return

    pred_by_row = {}
    for row in tqdm(rows, desc="infer"):
        pred_by_row[row["row_id"]] = predict_clip(model, frontend, row["path"], row["offset"], cfg, device)

    out = pd.DataFrame({"row_id": sample["row_id"].astype(str)})
    pred = np.stack([pred_by_row[row_id] for row_id in out["row_id"]])
    for idx, label in enumerate(labels):
        out[label] = pred[:, idx]
    out = out[sample.columns]
    out.to_csv(args.out, index=False)
    print(f"wrote {args.out} shape={out.shape}")


if __name__ == "__main__":
    main()
