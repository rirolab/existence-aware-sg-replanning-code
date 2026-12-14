"""Stability gates for capturing an object's fixed-view RGB-D reference.

These are operational assumptions, not calibrated statistical guarantees.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path


@dataclass(frozen=True)
class ReferenceConfig:
    # Initial detections are bound to registered objects within this distance.
    binding_max_distance_m: float = .10
    # Consecutive stable observations needed before a reference is captured.
    anchor_stable_frames: int = 3
    # Largest per-frame position step that still counts as stationary.
    anchor_maximum_step_m: float = .01
    # Smallest mask-area ratio between consecutive observations.
    anchor_minimum_mask_ratio: float = .8
    # Processed frames without a detection that do not reset stability.
    anchor_maximum_missed_frames: int = 0

    def __post_init__(self):
        if type(self.anchor_stable_frames) is not int or self.anchor_stable_frames < 2:
            raise ValueError('anchor_stable_frames must be >= 2')
        if type(self.anchor_maximum_missed_frames) is not int or self.anchor_maximum_missed_frames < 0:
            raise ValueError('anchor_maximum_missed_frames must be a non-negative int')
        if not math.isfinite(self.anchor_maximum_step_m) or self.anchor_maximum_step_m <= 0:
            raise ValueError('invalid anchor_maximum_step_m')
        if not math.isfinite(self.anchor_minimum_mask_ratio) or not 0 < self.anchor_minimum_mask_ratio <= 1:
            raise ValueError('invalid anchor_minimum_mask_ratio')
        if not math.isfinite(self.binding_max_distance_m) or self.binding_max_distance_m <= 0:
            raise ValueError('invalid binding_max_distance_m')

    @classmethod
    def from_json(cls, path):
        return cls(**json.loads(Path(path).read_text()))
