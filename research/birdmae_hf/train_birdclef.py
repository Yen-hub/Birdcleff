"""
BirdCLEF 2026 — Top-Scoring Training Pipeline
==============================================
Architecture: Bird-MAE-Large (ViT-L/16) backbone + linear classification head
Recipe: Based on Bird-MAE (arxiv:2504.12880) + sl-BEATs-all (arxiv:2508.11845) best practices
- Pretrained Bird-MAE-Large encoder (302M params, SSL on XCL-1.7M Xeno-Canto)
- Fine-tune with Asymmetric Loss for multi-label classification
- Aggressive domain-shift augmentations (focal → soundscape)
- Layer-wise LR decay, cosine annealing, gradient clipping

Usage:
  python train_birdclef.py --data_dir /path/to/birdclef2026/train_audio \
                           --metadata /path/to/birdclef2026/train_metadata.csv \
                           --output_dir ./outputs \
                           --hub_model_id your-username/birdclef2026-birdmae-large
"""

import os
import sys
import json
import math
import random
import argparse
import warnings
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from torch.amp import GradScaler, autocast
import torchaudio
import librosa
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import average_precision_score, roc_auc_score

warnings.filterwarnings("ignore")

# ─── Trackio monitoring ───
try:
    import trackio
    HAS_TRACKIO = True
except ImportError:
    HAS_TRACKIO = False

# ─── HuggingFace Hub ───
from huggingface_hub import HfApi


# ═══════════════════════════════════════════════════════════
# 1. ASYMMETRIC LOSS (from Bird-MAE paper, handles label noise)
# ═══════════════════════════════════════════════════════════
class AsymmetricLoss(nn.Module):
    """Asymmetric Loss for multi-label classification.
    Down-weights easy negatives → handles noisy/weak Xeno-Canto labels.
    Reference: https://arxiv.org/abs/2009.14119
    """
    def __init__(self, gamma_neg=4, gamma_pos=0, clip=0.05, disable_torch_grad_focal_loss=True):
        super().__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.disable_torch_grad = disable_torch_grad_focal_loss

    def forward(self, x, y):
        # x: logits (B, C), y: multi-hot targets (B, C)
        xs_pos = torch.sigmoid(x)
        xs_neg = 1 - xs_pos

        # Asymmetric Clipping (hard thresholding for negatives)
        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        # Basic CE
        los_pos = y * torch.log(xs_pos.clamp(min=1e-8))
        los_neg = (1 - y) * torch.log(xs_neg.clamp(min=1e-8))
        loss = los_pos + los_neg

        # Asymmetric Focusing
        if self.gamma_neg > 0 or self.gamma_pos > 0:
            if self.disable_torch_grad:
                torch.set_grad_enabled(False)
            pt0 = xs_pos * y
            pt1 = xs_neg * (1 - y)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * y + self.gamma_neg * (1 - y)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            if self.disable_torch_grad:
                torch.set_grad_enabled(True)
            loss *= one_sided_w

        return -loss.sum() / x.shape[0]


# ═══════════════════════════════════════════════════════════
# 2. AUDIO AUGMENTATIONS (Bird-MAE + sl-BEATs combined recipe)
# ═══════════════════════════════════════════════════════════
class AudioAugmentor:
    """Waveform-level augmentations for focal → soundscape domain adaptation."""

    def __init__(self, sr=32000, noise_dir=None):
        self.sr = sr
        self.noise_files = []
        if noise_dir and os.path.isdir(noise_dir):
            for f in Path(noise_dir).rglob("*.ogg"):
                self.noise_files.append(str(f))
            for f in Path(noise_dir).rglob("*.wav"):
                self.noise_files.append(str(f))

    def cyclic_roll(self, audio, p=1.0):
        """Random cyclic roll — always applied (Bird-MAE recipe)."""
        if random.random() < p:
            shift = random.randint(0, len(audio) - 1)
            audio = np.roll(audio, shift)
        return audio

    def add_colored_noise(self, audio, p=0.2, min_snr=3, max_snr=30):
        """Add colored noise with random spectral slope (f^-decay)."""
        if random.random() < p:
            snr_db = random.uniform(min_snr, max_snr)
            f_decay = random.uniform(-2, 2)
            noise = np.random.randn(len(audio)).astype(np.float32)
            # Apply spectral coloring via FFT
            freqs = np.fft.rfftfreq(len(noise), d=1.0/self.sr)
            freqs[0] = 1  # avoid div by zero
            spectrum = np.fft.rfft(noise)
            spectrum *= np.power(freqs, f_decay / 2)
            noise = np.fft.irfft(spectrum, n=len(noise))
            noise = noise.astype(np.float32)
            # Scale to desired SNR
            signal_power = np.mean(audio ** 2) + 1e-10
            noise_power = np.mean(noise ** 2) + 1e-10
            scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
            audio = audio + scale * noise
        return audio

    def add_background_noise(self, audio, p=0.5, min_snr=3, max_snr=30):
        """Add real background noise from noise directory."""
        if random.random() < p and self.noise_files:
            noise_file = random.choice(self.noise_files)
            try:
                noise, _ = librosa.load(noise_file, sr=self.sr, duration=len(audio)/self.sr)
                if len(noise) < len(audio):
                    noise = np.tile(noise, int(np.ceil(len(audio)/len(noise))))
                noise = noise[:len(audio)]
                snr_db = random.uniform(min_snr, max_snr)
                signal_power = np.mean(audio ** 2) + 1e-10
                noise_power = np.mean(noise ** 2) + 1e-10
                scale = np.sqrt(signal_power / (noise_power * 10 ** (snr_db / 10)))
                audio = audio + scale * noise
            except Exception:
                pass
        return audio

    def gain(self, audio, p=0.2, min_gain_db=-18, max_gain_db=6):
        """Random gain adjustment."""
        if random.random() < p:
            gain_db = random.uniform(min_gain_db, max_gain_db)
            audio = audio * 10 ** (gain_db / 20)
        return audio

    def __call__(self, audio):
        audio = self.cyclic_roll(audio, p=1.0)
        audio = self.add_colored_noise(audio, p=0.2)
        audio = self.add_background_noise(audio, p=0.5)
        audio = self.gain(audio, p=0.2)
        return audio


class SpecAugment:
    """Spectrogram-level augmentations (SpecAugment)."""
    def __init__(self, freq_mask_param=50, time_mask_param=100, p=0.3):
        self.freq_mask = torchaudio.transforms.FrequencyMasking(freq_mask_param)
        self.time_mask = torchaudio.transforms.TimeMasking(time_mask_param)
        self.p = p

    def __call__(self, spec):
        if random.random() < self.p:
            spec = self.freq_mask(spec)
        if random.random() < self.p:
            spec = self.time_mask(spec)
        return spec


# ═══════════════════════════════════════════════════════════
# 3. DATASET
# ═══════════════════════════════════════════════════════════
class BirdCLEFDataset(Dataset):
    """BirdCLEF dataset for training/validation.

    Expects:
      - data_dir: directory with audio files organized as train_audio/<species>/<file>.ogg
      - metadata: CSV with columns: filename, primary_label, secondary_labels, latitude, longitude, ...
      - label2id: dict mapping species names to indices
    """
    def __init__(self, df, data_dir, label2id, sr=32000, duration=5.0,
                 augmentor=None, spec_augment=None, is_train=True):
        self.df = df.reset_index(drop=True)
        self.data_dir = Path(data_dir)
        self.label2id = label2id
        self.num_classes = len(label2id)
        self.sr = sr
        self.duration = duration
        self.n_samples = int(sr * duration)
        self.augmentor = augmentor if is_train else None
        self.spec_augment = spec_augment if is_train else None
        self.is_train = is_train

        # Bird-MAE feature extractor params (from preprocessor_config.json)
        self.fbank_params = {
            'htk_compat': True,
            'sample_frequency': sr,
            'use_energy': False,
            'window_type': 'hanning',
            'num_mel_bins': 128,
            'dither': 0.0,
            'frame_shift': 10,
        }
        self.target_length = 512
        self.mean = -7.2
        self.std = 4.43

    def __len__(self):
        return len(self.df)

    def _load_audio(self, filepath):
        """Load and preprocess audio to fixed duration."""
        try:
            audio, sr = librosa.load(filepath, sr=self.sr, mono=True)
        except Exception:
            audio = np.zeros(self.n_samples, dtype=np.float32)
            return audio

        # Pad or crop to fixed duration
        if len(audio) < self.n_samples:
            audio = np.pad(audio, (0, self.n_samples - len(audio)), mode='constant')
        elif len(audio) > self.n_samples:
            if self.is_train:
                # Energy-based window selection (Perch 2.0 trick)
                # Find the window with highest energy
                energy = librosa.feature.rms(y=audio, frame_length=2048, hop_length=512)[0]
                if len(energy) > 0:
                    # Smooth and find peak
                    kernel_size = min(10, len(energy))
                    if kernel_size > 0:
                        kernel = np.ones(kernel_size) / kernel_size
                        smoothed = np.convolve(energy, kernel, mode='same')
                        peak_frame = np.argmax(smoothed)
                        peak_sample = peak_frame * 512
                        # Center window around peak
                        start = max(0, peak_sample - self.n_samples // 2)
                        start = min(start, len(audio) - self.n_samples)
                        # Add some randomness around the peak
                        jitter = random.randint(-self.sr, self.sr)
                        start = max(0, min(start + jitter, len(audio) - self.n_samples))
                    else:
                        start = random.randint(0, len(audio) - self.n_samples)
                else:
                    start = random.randint(0, len(audio) - self.n_samples)
            else:
                start = 0  # Deterministic for validation
            audio = audio[start:start + self.n_samples]

        return audio.astype(np.float32)

    def _make_label(self, row):
        """Create multi-hot label vector from primary + secondary labels."""
        label = np.zeros(self.num_classes, dtype=np.float32)

        primary = row['primary_label']
        if primary in self.label2id:
            label[self.label2id[primary]] = 1.0

        # Secondary labels (may be semicolon or space separated)
        if 'secondary_labels' in row and pd.notna(row['secondary_labels']):
            sec = row['secondary_labels']
            if isinstance(sec, str):
                # Handle different formats: "['sp1', 'sp2']" or "sp1;sp2" or "sp1 sp2"
                sec = sec.replace("[", "").replace("]", "").replace("'", "").replace('"', '')
                for sep in [';', ',', ' ']:
                    if sep in sec:
                        species = [s.strip() for s in sec.split(sep)]
                        break
                else:
                    species = [sec.strip()]
                for sp in species:
                    if sp in self.label2id:
                        label[self.label2id[sp]] = 1.0

        return label

    def _compute_fbank(self, audio_tensor):
        """Compute log-mel filterbank features (Bird-MAE preprocessing)."""
        fbank_feat = torchaudio.compliance.kaldi.fbank(
            audio_tensor.unsqueeze(0),
            **self.fbank_params
        )
        # Pad/truncate to target_length
        if fbank_feat.shape[0] < self.target_length:
            pad = self.target_length - fbank_feat.shape[0]
            min_val = fbank_feat.min().item()
            fbank_feat = F.pad(fbank_feat, (0, 0, 0, pad), value=min_val)
        elif fbank_feat.shape[0] > self.target_length:
            fbank_feat = fbank_feat[:self.target_length, :]

        # Normalize (Bird-MAE specific stats)
        fbank_feat = (fbank_feat - self.mean) / (self.std * 2)
        return fbank_feat

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        # Construct filepath
        filename = row['filename']
        filepath = self.data_dir / filename
        if not filepath.exists():
            # Try with species subdirectory
            filepath = self.data_dir / row.get('primary_label', '') / filename
            if not filepath.exists():
                filepath = self.data_dir / filename

        # Load audio
        audio = self._load_audio(str(filepath))

        # Apply waveform augmentations
        if self.augmentor is not None:
            audio = self.augmentor(audio)

        # DC offset removal (Bird-MAE preprocessing)
        audio = audio - audio.mean()

        # Convert to tensor and compute fbank
        audio_tensor = torch.from_numpy(audio).float()
        fbank_feat = self._compute_fbank(audio_tensor)

        # Apply SpecAugment
        if self.spec_augment is not None:
            fbank_feat = fbank_feat.unsqueeze(0)  # (1, T, F)
            fbank_feat = self.spec_augment(fbank_feat)
            fbank_feat = fbank_feat.squeeze(0)

        # Shape: (1, 512, 128) - channel, time, freq
        fbank_feat = fbank_feat.unsqueeze(0)

        # Labels
        label = self._make_label(row)
        label = torch.from_numpy(label).float()

        return fbank_feat, label


class MixupCollator:
    """Multi-label mixup collator (Bird-MAE recipe: p=0.9, up to 3 sources)."""
    def __init__(self, p=0.9, max_sources=3, min_snr=2, max_snr=30):
        self.p = p
        self.max_sources = max_sources
        self.min_snr = min_snr
        self.max_snr = max_snr

    def __call__(self, batch):
        specs, labels = zip(*batch)
        specs = torch.stack(specs)
        labels = torch.stack(labels)

        if random.random() < self.p:
            batch_size = specs.shape[0]
            n_mix = random.randint(1, self.max_sources)
            for _ in range(n_mix):
                perm = torch.randperm(batch_size)
                snr_db = random.uniform(self.min_snr, self.max_snr)
                lam = 1.0 / (1.0 + 10 ** (snr_db / 20))
                specs = specs + lam * specs[perm]
                # Union of labels (multi-label mixup)
                labels = torch.clamp(labels + labels[perm], max=1.0)

        return specs, labels


# ═══════════════════════════════════════════════════════════
# 4. MODEL: Bird-MAE-Large + Classification Head
# ═══════════════════════════════════════════════════════════
class BirdMAEClassifier(nn.Module):
    """Bird-MAE-Large backbone with linear classification head."""
    def __init__(self, num_classes, pretrained_name="DBD-research-group/Bird-MAE-Large",
                 freeze_epochs=0, dropout=0.3):
        super().__init__()
        from transformers import AutoModel
        self.backbone = AutoModel.from_pretrained(pretrained_name, trust_remote_code=True)
        self.embed_dim = self.backbone.config.embed_dim  # 1024 for Large

        self.head = nn.Sequential(
            nn.LayerNorm(self.embed_dim),
            nn.Dropout(dropout),
            nn.Linear(self.embed_dim, num_classes, bias=False)
        )
        self.freeze_epochs = freeze_epochs
        self._frozen = False

    def freeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = False
        self._frozen = True

    def unfreeze_backbone(self):
        for param in self.backbone.parameters():
            param.requires_grad = True
        self._frozen = False

    def forward(self, x):
        # x: (B, 1, 512, 128) → Bird-MAE expects (B, 1, 512, 128)
        output = self.backbone(x)
        # output.last_hidden_state: (B, embed_dim) when global_pool="mean"
        if hasattr(output, 'last_hidden_state'):
            embedding = output.last_hidden_state
        else:
            embedding = output[0]
        logits = self.head(embedding)
        return logits


# ═══════════════════════════════════════════════════════════
# 5. LAYER-WISE LR DECAY (from Bird-MAE fine-tuning recipe)
# ═══════════════════════════════════════════════════════════
def get_layer_wise_lr_groups(model, base_lr=3e-4, layer_decay=0.75, weight_decay=3e-4):
    """Create parameter groups with layer-wise learning rate decay."""
    param_groups = []
    no_decay = ['bias', 'LayerNorm', 'layer_norm', 'cls_token', 'pos_embed']

    # Get backbone depth
    num_layers = len(model.backbone.blocks) if hasattr(model.backbone, 'blocks') else 24

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue

        # Determine layer index
        if 'backbone.blocks.' in name:
            layer_idx = int(name.split('backbone.blocks.')[1].split('.')[0])
        elif 'backbone.patch_embed' in name or 'backbone.cls_token' in name or 'backbone.pos_embed' in name:
            layer_idx = 0
        elif 'head' in name:
            layer_idx = num_layers  # Head gets base_lr
        else:
            layer_idx = num_layers

        # Compute layer-specific LR
        lr_scale = layer_decay ** (num_layers - layer_idx)
        lr = base_lr * lr_scale

        # Weight decay
        wd = 0.0 if any(nd in name for nd in no_decay) else weight_decay

        param_groups.append({
            'params': [param],
            'lr': lr,
            'weight_decay': wd,
            'name': name,
        })

    return param_groups


# ═══════════════════════════════════════════════════════════
# 6. TRAINING LOOP
# ═══════════════════════════════════════════════════════════
def train_one_epoch(model, loader, criterion, optimizer, scaler, device, epoch,
                    grad_clip=2.0, log_interval=50):
    model.train()
    total_loss = 0
    num_batches = 0
    use_amp = device.type == 'cuda'
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16

    for batch_idx, (specs, labels) in enumerate(loader):
        specs = specs.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        if use_amp:
            with autocast(device_type='cuda', dtype=amp_dtype):
                logits = model(specs)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits = model(specs)
            loss = criterion(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += loss.item()
        num_batches += 1

        if batch_idx % log_interval == 0:
            avg_loss = total_loss / num_batches
            print(f"  [Epoch {epoch}] Batch {batch_idx}/{len(loader)} | Loss: {loss.item():.4f} | Avg: {avg_loss:.4f}")
            if HAS_TRACKIO:
                trackio.log({"train/loss": loss.item(), "train/avg_loss": avg_loss,
                           "train/lr": optimizer.param_groups[0]['lr']},
                          step=epoch * len(loader) + batch_idx)

    return total_loss / max(num_batches, 1)


@torch.no_grad()
def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    num_batches = 0

    for specs, labels in loader:
        specs = specs.to(device)
        labels = labels.to(device)

        use_amp = device.type == 'cuda'
        if use_amp:
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            with autocast(device_type='cuda', dtype=amp_dtype):
                logits = model(specs)
                loss = criterion(logits, labels)
        else:
            logits = model(specs)
            loss = criterion(logits, labels)

        total_loss += loss.item()
        num_batches += 1

        probs = torch.sigmoid(logits).detach().cpu().float().numpy()
        all_preds.append(probs)
        all_labels.append(labels.detach().cpu().float().numpy())

    all_preds = np.concatenate(all_preds, axis=0)
    all_labels = np.concatenate(all_labels, axis=0)

    # Compute metrics
    avg_loss = total_loss / max(num_batches, 1)

    # Per-class AP and AUROC
    aps = []
    aurocs = []
    for i in range(num_classes):
        if all_labels[:, i].sum() > 0:  # Only classes with positive samples
            try:
                ap = average_precision_score(all_labels[:, i], all_preds[:, i])
                aps.append(ap)
            except Exception:
                pass
            try:
                auroc = roc_auc_score(all_labels[:, i], all_preds[:, i])
                aurocs.append(auroc)
            except Exception:
                pass

    cmAP = np.mean(aps) if aps else 0.0
    mean_auroc = np.mean(aurocs) if aurocs else 0.0

    return avg_loss, cmAP, mean_auroc


# ═══════════════════════════════════════════════════════════
# 7. MAIN
# ═══════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='BirdCLEF 2026 Training')
    parser.add_argument('--data_dir', type=str, required=True, help='Path to train_audio directory')
    parser.add_argument('--metadata', type=str, required=True, help='Path to train_metadata.csv')
    parser.add_argument('--output_dir', type=str, default='./outputs')
    parser.add_argument('--hub_model_id', type=str, default=None, help='HF Hub model ID for push')
    parser.add_argument('--noise_dir', type=str, default=None, help='Dir with noise audio files')

    # Model
    parser.add_argument('--backbone', type=str, default='DBD-research-group/Bird-MAE-Large')
    parser.add_argument('--freeze_epochs', type=int, default=2, help='Epochs with frozen backbone')

    # Training (Bird-MAE fine-tuning recipe)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=3e-4)
    parser.add_argument('--weight_decay', type=float, default=3e-4)
    parser.add_argument('--layer_decay', type=float, default=0.75)
    parser.add_argument('--grad_clip', type=float, default=2.0)
    parser.add_argument('--dropout', type=float, default=0.3)
    parser.add_argument('--warmup_epochs', type=int, default=3)

    # Augmentation
    parser.add_argument('--mixup_p', type=float, default=0.9)
    parser.add_argument('--freq_mask', type=int, default=50)
    parser.add_argument('--time_mask', type=int, default=100)

    # Data
    parser.add_argument('--sr', type=int, default=32000)
    parser.add_argument('--duration', type=float, default=5.0)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--fold', type=int, default=0, help='CV fold (0-4)')
    parser.add_argument('--n_folds', type=int, default=5)

    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()

    # ─── Setup ───
    os.makedirs(args.output_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # ─── Trackio ───
    if HAS_TRACKIO:
        trackio.init(name=f"birdclef2026-fold{args.fold}")

    # ─── Load metadata ───
    print("Loading metadata...")
    df = pd.read_csv(args.metadata)
    print(f"  Total samples: {len(df)}")
    print(f"  Columns: {list(df.columns)}")

    # Build label mapping
    all_species = sorted(df['primary_label'].unique())
    label2id = {sp: i for i, sp in enumerate(all_species)}
    id2label = {i: sp for sp, i in label2id.items()}
    num_classes = len(label2id)
    print(f"  Number of species: {num_classes}")

    # Save label mapping
    label_map_path = os.path.join(args.output_dir, 'label2id.json')
    with open(label_map_path, 'w') as f:
        json.dump(label2id, f)

    # ─── Cross-validation split ───
    skf = StratifiedKFold(n_splits=args.n_folds, shuffle=True, random_state=args.seed)
    folds = list(skf.split(df, df['primary_label']))
    train_idx, val_idx = folds[args.fold]
    train_df = df.iloc[train_idx]
    val_df = df.iloc[val_idx]
    print(f"  Fold {args.fold}: Train={len(train_df)}, Val={len(val_df)}")

    # ─── Class distribution analysis ───
    train_dist = Counter(train_df['primary_label'])
    print(f"  Min samples/class: {min(train_dist.values())}")
    print(f"  Max samples/class: {max(train_dist.values())}")
    print(f"  Median samples/class: {np.median(list(train_dist.values())):.0f}")

    # ─── Create datasets ───
    augmentor = AudioAugmentor(sr=args.sr, noise_dir=args.noise_dir)
    spec_augment = SpecAugment(freq_mask_param=args.freq_mask, time_mask_param=args.time_mask, p=0.3)

    train_dataset = BirdCLEFDataset(
        train_df, args.data_dir, label2id, sr=args.sr, duration=args.duration,
        augmentor=augmentor, spec_augment=spec_augment, is_train=True
    )
    val_dataset = BirdCLEFDataset(
        val_df, args.data_dir, label2id, sr=args.sr, duration=args.duration,
        augmentor=None, spec_augment=None, is_train=False
    )

    # Weighted sampling for class imbalance
    sample_weights = []
    for _, row in train_df.iterrows():
        sp = row['primary_label']
        weight = 1.0 / max(train_dist[sp], 1)
        sample_weights.append(weight)
    sampler = WeightedRandomSampler(sample_weights, len(sample_weights), replacement=True)

    mixup_collator = MixupCollator(p=args.mixup_p, max_sources=3)

    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, sampler=sampler,
        num_workers=args.num_workers, pin_memory=True, drop_last=True,
        collate_fn=mixup_collator
    )
    val_loader = DataLoader(
        val_dataset, batch_size=args.batch_size * 2, shuffle=False,
        num_workers=args.num_workers, pin_memory=True
    )

    # ─── Model ───
    print(f"Loading backbone: {args.backbone}")
    model = BirdMAEClassifier(
        num_classes=num_classes,
        pretrained_name=args.backbone,
        freeze_epochs=args.freeze_epochs,
        dropout=args.dropout
    )
    model = model.to(device)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params/1e6:.1f}M")
    print(f"  Trainable params: {trainable_params/1e6:.1f}M")

    # ─── Loss ───
    criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=0, clip=0.05)

    # ─── Optimizer with layer-wise LR decay ───
    param_groups = get_layer_wise_lr_groups(
        model, base_lr=args.lr, layer_decay=args.layer_decay, weight_decay=args.weight_decay
    )
    optimizer = torch.optim.AdamW(param_groups)

    # ─── Scheduler: Linear warmup + Cosine annealing ───
    total_steps = args.epochs * len(train_loader)
    warmup_steps = args.warmup_epochs * len(train_loader)

    def lr_lambda(step):
        if step < warmup_steps:
            return step / max(warmup_steps, 1)
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    # ─── Mixed precision ───
    scaler = GradScaler('cuda') if device.type == 'cuda' else GradScaler(enabled=False)

    # ─── Training loop ───
    best_cmAP = 0.0
    best_auroc = 0.0

    for epoch in range(1, args.epochs + 1):
        print(f"\n{'='*60}")
        print(f"Epoch {epoch}/{args.epochs}")
        print(f"{'='*60}")

        # Freeze/unfreeze backbone
        if epoch <= args.freeze_epochs:
            if not model._frozen:
                print("  → Freezing backbone (warm-up stage)")
                model.freeze_backbone()
        else:
            if model._frozen:
                print("  → Unfreezing backbone (full fine-tuning stage)")
                model.unfreeze_backbone()
                # Re-create optimizer with all params
                param_groups = get_layer_wise_lr_groups(
                    model, base_lr=args.lr, layer_decay=args.layer_decay,
                    weight_decay=args.weight_decay
                )
                optimizer = torch.optim.AdamW(param_groups)
                scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        # Train
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, scaler, device,
            epoch, grad_clip=args.grad_clip
        )

        # Step scheduler
        scheduler.step()

        # Validate
        val_loss, cmAP, auroc = validate(model, val_loader, criterion, device, num_classes)

        print(f"\n  Train Loss: {train_loss:.4f}")
        print(f"  Val Loss:   {val_loss:.4f}")
        print(f"  cmAP:       {cmAP:.4f}")
        print(f"  AUROC:      {auroc:.4f}")
        print(f"  LR:         {optimizer.param_groups[0]['lr']:.6f}")

        if HAS_TRACKIO:
            trackio.log({
                "val/loss": val_loss,
                "val/cmAP": cmAP,
                "val/auroc": auroc,
                "epoch": epoch
            }, step=epoch)

        # Save best model
        is_best = cmAP > best_cmAP
        if is_best:
            best_cmAP = cmAP
            best_auroc = auroc
            print(f"  ★ New best cmAP: {best_cmAP:.4f} (AUROC: {best_auroc:.4f})")

            # Save checkpoint
            ckpt_path = os.path.join(args.output_dir, f'best_model_fold{args.fold}.pt')
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'best_cmAP': best_cmAP,
                'best_auroc': best_auroc,
                'label2id': label2id,
                'id2label': id2label,
                'num_classes': num_classes,
                'args': vars(args),
            }, ckpt_path)
            print(f"  Saved checkpoint: {ckpt_path}")

        # Save latest
        latest_path = os.path.join(args.output_dir, f'latest_model_fold{args.fold}.pt')
        torch.save({
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'best_cmAP': best_cmAP,
            'best_auroc': best_auroc,
        }, latest_path)

    print(f"\n{'='*60}")
    print(f"Training complete!")
    print(f"Best cmAP: {best_cmAP:.4f}, Best AUROC: {best_auroc:.4f}")
    print(f"{'='*60}")

    # ─── Push to Hub ───
    if args.hub_model_id:
        print(f"\nPushing model to Hub: {args.hub_model_id}")
        api = HfApi()
        api.create_repo(args.hub_model_id, exist_ok=True)
        api.upload_folder(
            folder_path=args.output_dir,
            repo_id=args.hub_model_id,
            commit_message=f"BirdCLEF 2026 fold{args.fold} - cmAP={best_cmAP:.4f}"
        )
        print(f"  ✓ Pushed to https://huggingface.co/{args.hub_model_id}")


if __name__ == '__main__':
    main()
