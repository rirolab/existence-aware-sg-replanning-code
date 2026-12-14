"""Object-level depth measurements shared by replay, future fitting and runtime."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from ..occupancy.depth_residual import project_old_map_to_depth, frontmost_reference_indices
from .depth_likelihood import ObjectDepthBeliefConfig


@dataclass(frozen=True)
class ObjectDepthObservation:
    object_id: str
    reference_voxel_count: int
    projected_pixel_count: int
    valid_pixel_count: int
    occluded_pixel_count: int
    coverage: float
    residual_median_m: float | None
    gate_reason: str
    excluded_pixel_count: int
    invalid_pixel_count: int
    visible_fraction: float
    occluded_fraction: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ObjectDepthMeasurement:
    """Scalar observation and shared pixel support from one map projection."""
    observation: ObjectDepthObservation
    projected_mask: np.ndarray
    valid_mask: np.ndarray
    occluded_mask: np.ndarray


def measure_object_depth(snapshot: Any, frame: Any, *, T_world_object: np.ndarray,
                          exclusion_mask: np.ndarray | None,
                          config: ObjectDepthBeliefConfig) -> ObjectDepthObservation:
    return measure_object_depth_visibility(
        snapshot, frame, T_world_object=T_world_object,
        exclusion_mask=exclusion_mask, config=config,
    ).observation


def measure_object_depth_visibility(snapshot: Any, frame: Any, *, T_world_object: np.ndarray,
                                    exclusion_mask: np.ndarray | None,
                                    config: ObjectDepthBeliefConfig) -> ObjectDepthMeasurement:
    """One object median and masks over unique, valid, nonoccluded map rays.

    Reads no RGB and changes neither voxels nor object belief. Coverage uses the
    frozen whole-object voxel count, as in the existing conservative live gate.
    """
    points = snapshot.reference_points_world(T_world_object)
    projection = project_old_map_to_depth(points, frame.depth_m, frame.intrinsics,
                                           frame.pose, patch_radius_px=0)
    inside = np.flatnonzero(projection.pixels_uv[:, 0] >= 0)
    selected = inside[frontmost_reference_indices(projection.pixels_uv[inside],
                                         projection.projected_depth_m[inside])]
    residual = projection.residual_m[selected]
    sensor_depth = projection.measured_depth_m[selected]
    valid = (np.isfinite(residual) & (sensor_depth >= config.sensor_depth_range_m[0])
             & (sensor_depth <= config.sensor_depth_range_m[1]))
    excluded = np.zeros(len(selected), dtype=bool)
    sensor_valid = valid.copy()
    if exclusion_mask is not None:
        mask = np.asarray(exclusion_mask, dtype=bool)
        if mask.shape != frame.depth_m.shape:
            raise ValueError("exclusion mask must match depth shape")
        pixels = projection.pixels_uv[selected]
        excluded = mask[pixels[:, 1], pixels[:, 0]]
        valid &= ~excluded
    occluded = valid & (residual >= config.occlusion_threshold_m)
    valid &= ~occluded
    count = int(np.count_nonzero(valid))
    coverage = count / len(points) if len(points) else 0.0
    visible_fraction = count / max(len(selected), 1)
    occluded_fraction = int(np.count_nonzero(occluded | excluded)) / max(len(selected), 1)
    median = float(np.median(residual[valid])) if count else None
    reason = "updated"
    if not len(points):
        reason = "empty_reference"
    elif not count:
        reason = "no_valid_unoccluded_depth"
    elif occluded_fraction > config.maximum_occluded_fraction:
        reason = 'object_occluded'
    elif visible_fraction < config.minimum_visible_fraction:
        reason = 'insufficient_visible_fraction'
    elif count < config.minimum_valid_pixels or coverage < config.minimum_coverage:
        reason = "insufficient_coverage"
    elif not config.removed_support_m[0] <= median <= config.removed_support_m[1]:
        reason = "outside_residual_support"
    observation = ObjectDepthObservation(
        object_id=str(snapshot.object_id), reference_voxel_count=len(points),
        projected_pixel_count=len(selected), valid_pixel_count=count,
        occluded_pixel_count=int(np.count_nonzero(occluded)), coverage=coverage,
        residual_median_m=median, gate_reason=reason,
        excluded_pixel_count=int(np.count_nonzero(excluded)),
        invalid_pixel_count=int(np.count_nonzero(~sensor_valid)),
        visible_fraction=visible_fraction, occluded_fraction=occluded_fraction,
    )
    projected_mask = np.zeros(frame.depth_m.shape, dtype=bool)
    valid_mask = np.zeros_like(projected_mask)
    occluded_mask = np.zeros_like(projected_mask)
    pixels = projection.pixels_uv[selected]
    projected_mask[pixels[:, 1], pixels[:, 0]] = True
    valid_mask[pixels[valid, 1], pixels[valid, 0]] = True
    occluded_mask[pixels[occluded, 1], pixels[occluded, 0]] = True
    return ObjectDepthMeasurement(observation, projected_mask, valid_mask, occluded_mask)
