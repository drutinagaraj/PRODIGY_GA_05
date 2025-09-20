from __future__ import annotations

from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class StylizeParams(BaseModel):
    mode: str = Field("classic", pattern="^(classic|fast)$")
    size: int = 512
    steps: int = 400
    content_weight: float = 1.0
    style_weight: float = 5e2
    tv_weight: float = 1e-6
    device: str = "auto"
    fp16: bool = True
    preset: Optional[str] = None


class StylizeMeta(BaseModel):
    device: str
    steps: int
    size: int
    time_sec: float
    content_layers: list[str]
    style_layers: list[str]


class HealthResponse(BaseModel):
    status: str
    detail: Optional[str] = None
