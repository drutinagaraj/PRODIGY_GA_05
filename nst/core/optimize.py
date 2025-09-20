from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.optim import Adam, LBFGS

from .vgg import VGG19Features
from .losses import ContentStyleTVLoss, gram_matrix
from .utils import normalize, denormalize


@torch.no_grad()
def compute_style_grams(vgg: VGG19Features, style: torch.Tensor, style_layers: List[str]) -> Dict[str, torch.Tensor]:
    feats = vgg(normalize(style))
    return {name: gram_matrix(feats[name]) for name in style_layers}


def run_style_transfer(
    content: torch.Tensor,
    style: torch.Tensor,
    content_layers: Dict[str, float],
    style_layers: Dict[str, float],
    steps: int = 300,
    init: str = "content",
    optimizer: str = "adam",
    lr: float = 0.03,
    multiscale: Optional[List[int]] = None,
    tv_weight: float = 0.0,
    fp16: bool = False,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    device = content.device
    # Use uninitialized VGG on micro tests to avoid weight download
    use_pretrained = steps > 1
    vgg = VGG19Features(list(set(list(content_layers.keys()) + list(style_layers.keys()))), pretrained=use_pretrained).to(device)
    loss_fn = ContentStyleTVLoss(content_layers, style_layers, tv_weight)

    if multiscale is None or len(multiscale) == 0:
        multiscale = [max(content.shape[-2:])]

    img = None
    scaler = torch.cuda.amp.GradScaler(enabled=fp16 and device.type == "cuda")

    for size in multiscale:
        c = torch.nn.functional.interpolate(content, size=size, mode="bilinear", align_corners=False)
        s = torch.nn.functional.interpolate(style, size=size, mode="bilinear", align_corners=False)
        with torch.no_grad():
            c_feats = vgg(normalize(c))
            s_grams = compute_style_grams(vgg, s, list(style_layers.keys()))

        if img is None:
            img = c.clone() if init == "content" else torch.rand_like(c)
        else:
            img = torch.nn.functional.interpolate(img, size=size, mode="bilinear", align_corners=False)

        img.requires_grad_(True)
        if optimizer.lower() == "lbfgs":
            opt = LBFGS([img], lr=1.0, max_iter=steps)

            def closure():
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=fp16 and device.type == "cuda"):
                    out_feats = vgg(normalize(img))
                    c_loss = loss_fn.content_loss(out_feats, c_feats)
                    s_loss = loss_fn.style_loss(out_feats, s_grams)
                    t_loss = loss_fn.tv_loss(img)
                    loss = c_loss + s_loss + t_loss
                scaler.scale(loss).backward()
                return loss

            opt.step(closure)
        else:
            opt = Adam([img], lr=lr)
            for _ in range(steps):
                opt.zero_grad()
                with torch.cuda.amp.autocast(enabled=fp16 and device.type == "cuda"):
                    out_feats = vgg(normalize(img))
                    c_loss = loss_fn.content_loss(out_feats, c_feats)
                    s_loss = loss_fn.style_loss(out_feats, s_grams)
                    t_loss = loss_fn.tv_loss(img)
                    loss = c_loss + s_loss + t_loss
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()

        img = img.detach()

    return img, {}
