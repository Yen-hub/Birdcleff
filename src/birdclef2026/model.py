from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


def _replace_classifier(model: nn.Module, name: str, num_classes: int) -> nn.Module:
    if name.startswith("efficientnet"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    elif name.startswith("convnext"):
        in_features = model.classifier[-1].in_features
        model.classifier[-1] = nn.Linear(in_features, num_classes)
    else:
        raise ValueError(f"Unsupported model: {name}")
    return model


def create_model(name: str, num_classes: int, pretrained: bool = False) -> nn.Module:
    name = name.lower()
    weights = None
    if pretrained:
        try:
            if name == "efficientnet_b0":
                weights = models.EfficientNet_B0_Weights.DEFAULT
            elif name == "efficientnet_b1":
                weights = models.EfficientNet_B1_Weights.DEFAULT
            elif name == "efficientnet_b2":
                weights = models.EfficientNet_B2_Weights.DEFAULT
            elif name == "convnext_tiny":
                weights = models.ConvNeXt_Tiny_Weights.DEFAULT
        except Exception:
            weights = None

    if name == "efficientnet_b0":
        model = models.efficientnet_b0(weights=weights)
    elif name == "efficientnet_b1":
        model = models.efficientnet_b1(weights=weights)
    elif name == "efficientnet_b2":
        model = models.efficientnet_b2(weights=weights)
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=weights)
    else:
        raise ValueError(f"Unknown model: {name}")

    return _replace_classifier(model, name, num_classes)


class SpecClassifier(nn.Module):
    def __init__(self, name: str, num_classes: int, pretrained: bool = False):
        super().__init__()
        self.backbone = create_model(name, num_classes, pretrained=pretrained)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        return self.backbone(x)
