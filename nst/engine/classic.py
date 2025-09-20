from __future__ import annotations

from typing import Dict, List, Optional

import torch

from ..core.optimize import run_style_transfer
from ..core.utils import get_device, read_image, pil_to_tensor, tensor_to_pil, Timer


DEFAULT_CONTENT_LAYERS: Dict[str, float] = {"relu4_2": 1.0}
DEFAULT_STYLE_LAYERS: Dict[str, float] = {
    "relu1_1": 0.2,
    "relu2_1": 0.2,
    "relu3_1": 0.2,
    "relu4_1": 0.2,
    "relu5_1": 0.2,
}


def stylize_classic(
    content_path: str,
    style_path: str,
    size: int = 512,
    steps: int = 400,
    content_weight: float = 1.0,
    style_weight: float = 5e2,
    tv_weight: float = 1e-6,
    init: str = "content",
    optimizer: str = "adam",
    multiscale: Optional[List[int]] = None,
    device_preference: str = "auto",
    fp16: bool = True,
):
    device = get_device(device_preference)
    c_img = read_image(content_path)
    s_img = read_image(style_path)
    c_t, c_a = pil_to_tensor(c_img, size=size)
    s_t, _ = pil_to_tensor(s_img, size=size)

    content = c_t.unsqueeze(0).to(device)
    style = s_t.unsqueeze(0).to(device)

    content_layers = {k: v * content_weight for k, v in DEFAULT_CONTENT_LAYERS.items()}
    style_layers = {k: v * style_weight for k, v in DEFAULT_STYLE_LAYERS.items()}

    if multiscale is None:
        multiscale = [min(256, size), min(512, size), size]
        multiscale = sorted(list(set([s for s in multiscale if s > 0])))

    timer = Timer()
    out, _ = run_style_transfer(
        content=content,
        style=style,
        content_layers=content_layers,
        style_layers=style_layers,
        steps=steps,
        init=init,
        optimizer=optimizer,
        lr=0.03,
        multiscale=multiscale,
        tv_weight=tv_weight,
        fp16=fp16,
    )
    took = timer.elapsed()

    out_img = tensor_to_pil(out.squeeze(0), alpha=c_a)
    return out_img, {
        "device": str(device),
        "steps": steps,
        "size": size,
        "time_sec": took,
        "content_layers": list(content_layers.keys()),
        "style_layers": list(style_layers.keys()),
    }
