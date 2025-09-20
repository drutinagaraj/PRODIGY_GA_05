from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn


def gram_matrix(feat: torch.Tensor) -> torch.Tensor:
    b, c, h, w = feat.shape
    f = feat.view(b, c, h * w)
    G = f @ f.transpose(1, 2)
    return G / (c * h * w)


class ContentStyleTVLoss(nn.Module):
    def __init__(self, content_layers: Dict[str, float], style_layers: Dict[str, float], tv_weight: float = 0.0) -> None:
        super().__init__()
        self.content_layers = content_layers
        self.style_layers = style_layers
        self.tv_weight = tv_weight

    def content_loss(self, out_feats: Dict[str, torch.Tensor], content_feats: Dict[str, torch.Tensor]) -> torch.Tensor:
        loss = torch.zeros((), device=next(iter(out_feats.values())).device)
        for name, weight in self.content_layers.items():
            loss = loss + weight * torch.nn.functional.mse_loss(out_feats[name], content_feats[name])
        return loss

    def style_loss(self, out_feats: Dict[str, torch.Tensor], style_grams: Dict[str, torch.Tensor]) -> torch.Tensor:
        loss = torch.zeros((), device=next(iter(out_feats.values())).device)
        for name, weight in self.style_layers.items():
            G_out = gram_matrix(out_feats[name])
            loss = loss + weight * torch.nn.functional.mse_loss(G_out, style_grams[name])
        return loss

    def tv_loss(self, img: torch.Tensor) -> torch.Tensor:
        if self.tv_weight <= 0:
            return torch.zeros((), device=img.device)
        x_diff = img[:, :, :, 1:] - img[:, :, :, :-1]
        y_diff = img[:, :, 1:, :] - img[:, :, :-1, :]
        return self.tv_weight * (x_diff.abs().mean() + y_diff.abs().mean())
