"""Explicit depth validity policy applied inside one instance mask."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.core import InstanceMask


class InsufficientDepthError(ValueError):
    """Raised when an instance has too few trustworthy depth pixels."""


@dataclass(frozen=True)
class DepthFilterConfig:
    min_depth_m: float = 0.10
    max_depth_m: float = 5.00
    min_valid_pixels: int = 1
    max_median_deviation_m: float | None = None

    def validate(self) -> None:
        if not np.isfinite(self.min_depth_m) or self.min_depth_m <= 0.0:
            raise ValueError("min_depth_m must be positive and finite")
        if not np.isfinite(self.max_depth_m) or self.max_depth_m <= self.min_depth_m:
            raise ValueError("max_depth_m must be greater than min_depth_m")
        if self.min_valid_pixels < 1:
            raise ValueError("min_valid_pixels must be positive")
        if self.max_median_deviation_m is not None and (
            not np.isfinite(self.max_median_deviation_m)
            or self.max_median_deviation_m <= 0.0
        ):
            raise ValueError("max_median_deviation_m must be positive when enabled")


def valid_instance_depth_mask(
    depth_m: np.ndarray,
    instance: InstanceMask,
    config: DepthFilterConfig = DepthFilterConfig(),
) -> np.ndarray:
    """Return pixels that belong to an instance and have trusted metric depth.

    Median filtering is deliberately optional. The default preserves thin objects and
    large sloped surfaces instead of assuming one compact object-depth band.
    """

    config.validate()
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2 or depth.shape != instance.mask.shape:
        raise ValueError("depth image and instance mask must have the same 2D shape")
    valid = (
        instance.mask
        & np.isfinite(depth)
        & (depth >= config.min_depth_m)
        & (depth <= config.max_depth_m)
    )
    if config.max_median_deviation_m is not None and valid.any():
        median = float(np.median(depth[valid]))
        valid &= np.abs(depth - median) <= config.max_median_deviation_m
    count = int(np.count_nonzero(valid))
    if count < config.min_valid_pixels:
        raise InsufficientDepthError(
            f"instance {instance.detection.label!r} has {count} valid depth pixels; "
            f"requires at least {config.min_valid_pixels}"
        )
    valid.setflags(write=False)
    return valid
