"""Depth-only object likelihoods; calibration is supplied, never inferred online."""
from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import math
from pathlib import Path

import numpy as np



@dataclass(frozen=True)
class ObjectDepthParameters:
    zero_point_m: float = 0.0
    observation_variance_m2: float = 0.0009
    zero_point_variance_m2: float = 0.0001

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError("object depth parameters must be finite")
        if self.observation_variance_m2 <= 0 or self.zero_point_variance_m2 < 0:
            raise ValueError("observation variance must be positive; zero-point variance nonnegative")


@dataclass(frozen=True)
class ObjectDepthBeliefConfig:
    parameters: ObjectDepthParameters = ObjectDepthParameters()
    removed_support_m: tuple[float, float] = (-2.5, 0.071)
    occlusion_threshold_m: float = 0.071
    minimum_coverage: float = 0.10
    maximum_occluded_fraction: float = 0.20
    minimum_visible_fraction: float = 0.50
    minimum_valid_pixels: int = 1
    sensor_depth_range_m: tuple[float, float] = (0.5, 3.0)
    contamination_epsilon: float = 0.01
    maximum_change_evidence_nats: float = 2.0
    deletion_log_odds: float = -2.2
    fit_status: str = "provisional_not_fitted"
    object_parameters: dict[str, ObjectDepthParameters] | None = None
    defer_reassociation_absence_evidence: bool = True

    def __post_init__(self):
        if not isinstance(self.defer_reassociation_absence_evidence, bool):
            raise ValueError("defer_reassociation_absence_evidence must be a boolean")
        scalars = (self.occlusion_threshold_m, self.minimum_coverage,
                   self.contamination_epsilon, self.maximum_change_evidence_nats,
                   self.deletion_log_odds, self.maximum_occluded_fraction, self.minimum_visible_fraction, *self.removed_support_m, *self.sensor_depth_range_m)
        if not all(math.isfinite(v) for v in scalars):
            raise ValueError("object depth policy values must be finite")
        if len(self.removed_support_m) != 2 or self.removed_support_m[0] >= self.removed_support_m[1]:
            raise ValueError("removed support must have increasing bounds")
        if len(self.sensor_depth_range_m) != 2 or not 0 < self.sensor_depth_range_m[0] < self.sensor_depth_range_m[1]:
            raise ValueError("sensor depth range must have positive increasing bounds")
        if not 0 <= self.minimum_coverage <= 1 or self.occlusion_threshold_m <= 0:
            raise ValueError("invalid coverage or occlusion threshold")
        if not 0 <= self.maximum_occluded_fraction <= 1 or not 0 < self.minimum_visible_fraction <= 1:
            raise ValueError('invalid object visibility fractions')
        if isinstance(self.minimum_valid_pixels, bool) or not isinstance(self.minimum_valid_pixels, int) or self.minimum_valid_pixels < 1:
            raise ValueError("minimum_valid_pixels must be a positive integer")
        if not 0 < self.contamination_epsilon < 1 or not 0 < self.maximum_change_evidence_nats <= 100:
            raise ValueError("epsilon must lie in (0,1); evidence cap must lie in (0,100]")
        if self.deletion_log_odds >= 0:
            raise ValueError("deletion log-odds must be negative")

    @classmethod
    def from_json(cls, path: str | Path) -> "ObjectDepthBeliefConfig":
        data = json.loads(Path(path).read_text())
        if data.pop("model", None) != "object_depth_gaussian_uniform_v1":
            raise ValueError("expected object_depth_gaussian_uniform_v1 config")
        data.pop("notes", None)
        defaults = ObjectDepthParameters(**data.pop("parameters", {}))
        overrides = data.pop("object_parameters", {})
        data["object_parameters"] = {key: replace(defaults, **value) for key, value in overrides.items()}
        data["parameters"] = defaults
        for key in ("removed_support_m", "sensor_depth_range_m"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def parameters_for(self, object_id: str, label: str) -> ObjectDepthParameters:
        overrides = self.object_parameters or {}
        return overrides.get(object_id, overrides.get(label, self.parameters))

    def log_likelihoods(self, residual_m: float, object_id: str, label: str) -> tuple[float, float]:
        """Shared floor caps a frame's removal evidence."""
        if not math.isfinite(residual_m):
            raise ValueError("depth residual must be finite")
        params = self.parameters_for(object_id, label)
        variance = params.observation_variance_m2 + params.zero_point_variance_m2
        log_pr = -.5 * (math.log(2 * math.pi * variance)
                         + (residual_m - params.zero_point_m) ** 2 / variance)
        lo, hi = self.removed_support_m
        log_uniform = -math.log(hi - lo)
        log_rm = log_uniform if lo <= residual_m <= hi else -math.inf
        log_scale = math.log1p(-self.contamination_epsilon)
        log_floor = log_scale + log_uniform - math.log(math.expm1(self.maximum_change_evidence_nats))
        return (float(np.logaddexp(log_scale + log_pr, log_floor)),
                float(np.logaddexp(log_scale + log_rm, log_floor)))

    def to_dict(self) -> dict:
        return {"model": "object_depth_gaussian_uniform_v1", **asdict(self),
                "prediction": "identity", "temporal_weight": 1.0,
                "associated_policy": "freeze", "voxel_absence_updates": False}
