from __future__ import annotations

import io
import json
import math
import os
import time
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import numpy as np
from PIL import Image, ImageOps
import torch
from torchvision import transforms as T


DEFAULT_MEAN = torch.tensor([0.485, 0.456, 0.406])
DEFAULT_STD = torch.tensor([0.229, 0.224, 0.225])


def get_device(prefer: str = "auto") -> torch.device:
    if prefer == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(False)


@dataclass
class ImageSpec:
    width: int
    height: int


def read_image(path_or_bytes: Any, respect_exif: bool = True) -> Image.Image:
    if isinstance(path_or_bytes, (str, os.PathLike)):
        img = Image.open(path_or_bytes)
    else:
        img = Image.open(io.BytesIO(path_or_bytes))
    if respect_exif:
        img = ImageOps.exif_transpose(img)
    return img.convert("RGBA" if img.mode in ("RGBA", "LA") else "RGB")


def pil_to_tensor(img: Image.Image, size: Optional[int] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    has_alpha = img.mode == "RGBA"
    if size is not None:
        w, h = img.size
        scale = size / max(w, h)
        new_w, new_h = int(round(w * scale)), int(round(h * scale))
        img = img.resize((new_w, new_h), Image.LANCZOS)
    if has_alpha:
        rgb, a = img.split()[:3], img.split()[-1]
        img_rgb = Image.merge("RGB", rgb)
        alpha = T.ToTensor()(a)
    else:
        img_rgb = img.convert("RGB")
        alpha = None
    tensor = T.ToTensor()(img_rgb)
    return tensor, alpha


def tensor_to_pil(t: torch.Tensor, alpha: Optional[torch.Tensor] = None) -> Image.Image:
    t = t.clamp(0, 1).cpu()
    img = T.ToPILImage()(t)
    if alpha is not None:
        a = (alpha.clamp(0, 1).cpu() * 255).byte()
        img = img.convert("RGBA")
        img.putalpha(T.ToPILImage()(a))
    return img


def normalize(t: torch.Tensor, mean: torch.Tensor = DEFAULT_MEAN, std: torch.Tensor = DEFAULT_STD) -> torch.Tensor:
    return T.Normalize(mean.tolist(), std.tolist())(t)


def denormalize(t: torch.Tensor, mean: torch.Tensor = DEFAULT_MEAN, std: torch.Tensor = DEFAULT_STD) -> torch.Tensor:
    mean = mean.view(-1, 1, 1)
    std = std.view(-1, 1, 1)
    return t * std + mean


class Timer:
    def __init__(self) -> None:
        self.start_time = time.time()

    def elapsed(self) -> float:
        return time.time() - self.start_time


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def save_artifact(image: Image.Image, meta: Dict[str, Any], out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    image.save(out_path)
    meta_path = os.path.splitext(out_path)[0] + ".json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
