"""Raw association measurements for later continuous identity fusion.

This module deliberately records measurements without deciding whether an
observation matches an object.  The continuous association model is calibrated
from these values instead of adding more hand-tuned acceptance thresholds.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def bbox_overlap_over_smaller_box(
    first: np.ndarray, second: tuple[float, float, float, float]
) -> float:
    """Return 2D overlap in [0, 1], normalized by the smaller box area."""

    previous = np.asarray(first, dtype=np.float64)
    current = np.asarray(second, dtype=np.float64)
    intersection_min = np.maximum(previous[:2], current[:2])
    intersection_max = np.minimum(previous[2:], current[2:])
    intersection_size = np.maximum(0.0, intersection_max - intersection_min)
    intersection = float(np.prod(intersection_size))
    previous_area = float(np.prod(previous[2:] - previous[:2]))
    current_area = float(np.prod(current[2:] - current[:2]))
    smaller_area = min(previous_area, current_area)
    return 0.0 if smaller_area <= 0.0 else float(np.clip(intersection / smaller_area, 0.0, 1.0))


def cosine_similarity(
    first: np.ndarray | None, second: np.ndarray | None
) -> float | None:
    """Return DINOv3 cosine similarity, or None when a feature is unavailable."""

    if first is None or second is None:
        return None
    value = float(np.asarray(first, dtype=np.float64) @ np.asarray(second, dtype=np.float64))
    return float(np.clip(value, -1.0, 1.0))


@dataclass(frozen=True)
class AssociationMeasurement:
    """Unthresholded evidence for one object-observation pair."""

    identity_id: str
    label: str
    observation_track_id: int
    same_masa_track_id: bool
    bbox_overlap: float
    dino_cosine_similarity: float | None

    def to_dict(self) -> dict[str, object]:
        return {
            "identity_id": self.identity_id,
            "label": self.label,
            "observation_track_id": self.observation_track_id,
            "same_masa_track_id": self.same_masa_track_id,
            "bbox_overlap": self.bbox_overlap,
            "dino_cosine_similarity": self.dino_cosine_similarity,
        }
