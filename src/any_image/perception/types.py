from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class Detection:
    object_id: str
    label: str
    score: float
    bbox: list[float]
    center: tuple[float, float]
    area_ratio: float
    mask: Any = None
    attributes: dict[str, Any] = field(default_factory=dict)


@dataclass
class SceneGraph:
    image_path: str
    image_size: tuple[int, int]
    objects: list[Detection]
    relationships: dict[str, list[list[int]]]
    metadata: dict[str, Any] = field(default_factory=dict)

