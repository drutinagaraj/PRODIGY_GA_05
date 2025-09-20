from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torchvision import models


VGG_LAYERS = {
    "relu1_1": 1,
    "relu1_2": 3,
    "relu2_1": 6,
    "relu2_2": 8,
    "relu3_1": 11,
    "relu3_2": 13,
    "relu3_3": 15,
    "relu3_4": 17,
    "relu4_1": 20,
    "relu4_2": 22,
    "relu4_3": 24,
    "relu4_4": 26,
    "relu5_1": 29,
}


class VGG19Features(nn.Module):
    def __init__(self, layers: List[str], pretrained: bool = True) -> None:
        super().__init__()
        weights = models.VGG19_Weights.IMAGENET1K_V1 if pretrained else None
        try:
            vgg = models.vgg19(weights=weights).features
        except Exception:
            # Fallback to uninitialized weights if download/unavailable
            vgg = models.vgg19(weights=None).features
        self.features = vgg.eval()
        for p in self.features.parameters():
            p.requires_grad_(False)
        self.layers = set(layers)

    def forward(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        outputs: Dict[str, torch.Tensor] = {}
        h = x
        for i, module in enumerate(self.features):
            h = module(h)
            for lname, lidx in VGG_LAYERS.items():
                if i == lidx and lname in self.layers:
                    outputs[lname] = h
        return outputs
