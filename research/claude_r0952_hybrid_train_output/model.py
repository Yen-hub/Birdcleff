from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn


class G124LikeEffV2S(nn.Module):
    """
    Public EffV2S surrogate for the missing private G124 sidecar.

    This mirrors the Baiyu checkpoint structure we already verified:
      - bb.* backbone
      - att.* time attention MLP
      - fc_att / fc_max dual framewise heads
    """

    def __init__(self, n_classes: int, backbone_name: str = "tf_efficientnetv2_s.in21k_ft_in1k"):
        super().__init__()
        import timm

        self.bb = timm.create_model(
            backbone_name,
            pretrained=False,
            in_chans=1,
            num_classes=0,
            global_pool="",
        )
        self.freq_pool = nn.AdaptiveAvgPool2d((1, None))
        self.att = nn.Sequential(
            nn.Linear(1280, 640),
            nn.ReLU(inplace=True),
            nn.Linear(640, n_classes),
        )
        self.fc_att = nn.Linear(1280, n_classes)
        self.fc_max = nn.Linear(1280, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.bb(x)
        if isinstance(f, (tuple, list)):
            f = f[-1]
        f = self.freq_pool(f).squeeze(2).permute(0, 2, 1)
        att = torch.softmax(self.att(f), dim=1)
        logits_att = self.fc_att(f)
        logits_max = self.fc_max(f)
        pooled_att = (att * logits_att).sum(dim=1)
        pooled_max = logits_max.max(dim=1).values
        return 0.5 * (pooled_att + pooled_max)


def load_g124_like_model(
    checkpoint_path: Path,
    *,
    n_classes: int,
    device: torch.device,
) -> nn.Module:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
    model = G124LikeEffV2S(n_classes=n_classes)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model
