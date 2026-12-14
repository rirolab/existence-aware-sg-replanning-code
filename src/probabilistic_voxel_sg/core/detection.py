"""Open-vocabulary 2D detection contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Detection2D:
    """One labeled axis-aligned image detection in xyxy pixel coordinates."""

    bbox_xyxy: tuple[float, float, float, float]
    label: str
    score: float

    def __post_init__(self) -> None:
        box = tuple(float(value) for value in self.bbox_xyxy)
        if len(box) != 4 or not np.isfinite(box).all():
            raise ValueError("bbox_xyxy must contain four finite values")
        if box[2] <= box[0] or box[3] <= box[1]:
            raise ValueError("bbox_xyxy must have positive width and height")
        if not str(self.label).strip():
            raise ValueError("detection label must be non-empty")
        if not np.isfinite(float(self.score)) or not 0.0 <= self.score <= 1.0:
            raise ValueError("detection score must be in [0, 1]")
        object.__setattr__(self, "bbox_xyxy", box)

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_xyxy": list(self.bbox_xyxy),
            "label": self.label,
            "score": float(self.score),
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "Detection2D":
        return cls(
            bbox_xyxy=tuple(value["bbox_xyxy"]),
            label=str(value["label"]),
            score=float(value["score"]),
        )
