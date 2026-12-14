"""Mask-internal depth-layer selection for object geometry only."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class InstanceDepthComponentConfig:
    enabled: bool = True
    minimum_band_m: float = 0.06
    maximum_band_m: float = 0.25
    mad_scale: float = 4.0
    minimum_component_pixels: int = 30

    def validate(self) -> None:
        if not 0.0 < self.minimum_band_m <= self.maximum_band_m:
            raise ValueError("depth component bands must be positive and ordered")
        if self.mad_scale <= 0.0 or self.minimum_component_pixels < 1:
            raise ValueError("depth component parameters must be positive")


@dataclass(frozen=True)
class InstanceDepthComponentResult:
    mask: np.ndarray
    input_pixels: int
    valid_depth_pixels: int
    retained_pixels: int
    median_depth_m: float | None
    depth_band_m: float | None
    reason: str


def load_instance_depth_component_config(path: str | Path) -> InstanceDepthComponentConfig:
    try:
        import yaml
    except ImportError as error:  # pragma: no cover - runtime dependency
        raise ImportError("PyYAML is required for instance depth geometry") from error
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    values = payload.get("instance_depth_component", {}) if isinstance(payload, dict) else {}
    config = InstanceDepthComponentConfig(
        enabled=bool(values.get("enabled", True)),
        minimum_band_m=float(values.get("minimum_band_m", 0.06)),
        maximum_band_m=float(values.get("maximum_band_m", 0.25)),
        mad_scale=float(values.get("mad_scale", 4.0)),
        minimum_component_pixels=int(values.get("minimum_component_pixels", 30)),
    )
    config.validate()
    return config


def select_instance_depth_component(
    depth_m: np.ndarray,
    instance_mask: np.ndarray,
    config: InstanceDepthComponentConfig,
) -> InstanceDepthComponentResult:
    """Keep the largest mask-connected surface near its robust depth layer.

    The detector/track mask is intentionally not changed.  This output is
    used only for 3-D position and local voxel geometry, so a robot or table
    depth accidentally covered by MobileSAM cannot enter the object submap.
    """

    config.validate()
    depth = np.asarray(depth_m, dtype=np.float32)
    mask = np.asarray(instance_mask, dtype=bool)
    if depth.ndim != 2 or mask.shape != depth.shape:
        raise ValueError("depth_m and instance_mask must have matching HxW shape")
    input_pixels = int(np.count_nonzero(mask))
    if not config.enabled:
        return InstanceDepthComponentResult(mask.copy(), input_pixels, input_pixels, input_pixels, None, None, "disabled")
    if not input_pixels:
        return InstanceDepthComponentResult(np.zeros_like(mask), 0, 0, 0, None, None, "empty_mask")
    try:
        import cv2
    except ImportError as error:  # pragma: no cover - runtime dependency
        raise ImportError("OpenCV is required for depth-component selection") from error
    x, y, width, height = cv2.boundingRect(mask.astype(np.uint8))
    roi_mask = mask[y:y + height, x:x + width]
    roi_depth = depth[y:y + height, x:x + width]
    valid = roi_mask & np.isfinite(roi_depth) & (roi_depth > 0.0)
    valid_count = int(np.count_nonzero(valid))
    if not valid_count:
        return InstanceDepthComponentResult(np.zeros_like(mask), input_pixels, 0, 0, None, None, "no_valid_depth")
    values = roi_depth[valid]
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    band = float(np.clip(config.mad_scale * 1.4826 * mad, config.minimum_band_m, config.maximum_band_m))
    depth_layer = valid & (np.abs(roi_depth - median) <= band)
    labels_count, labels, stats, _ = cv2.connectedComponentsWithStats(depth_layer.astype(np.uint8), connectivity=8)
    if labels_count <= 1:
        return InstanceDepthComponentResult(np.zeros_like(mask), input_pixels, valid_count, 0, median, band, "no_depth_component")
    areas = stats[1:, cv2.CC_STAT_AREA]
    label = 1 + int(np.argmax(areas))
    selected_roi = labels == label
    retained = int(np.count_nonzero(selected_roi))
    if retained < config.minimum_component_pixels:
        selected_roi[:] = False
        retained = 0
        reason = "component_too_small"
    else:
        reason = "ok"
    selected = np.zeros_like(mask)
    selected[y:y + height, x:x + width] = selected_roi
    return InstanceDepthComponentResult(selected, input_pixels, valid_count, retained, median, band, reason)


__all__ = [
    "InstanceDepthComponentConfig",
    "InstanceDepthComponentResult",
    "load_instance_depth_component_config",
    "select_instance_depth_component",
]
