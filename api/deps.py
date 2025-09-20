from __future__ import annotations

from typing import Dict

import torch

from nst.core.utils import get_device


class ModelCache:
    def __init__(self) -> None:
        self.device = get_device("auto")
        self.cache: Dict[str, object] = {}

    def set_device(self, prefer: str) -> None:
        self.device = get_device(prefer)


model_cache = ModelCache()
