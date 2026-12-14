"""Continuous visibility of current object-local voxels in an RGB-D frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.core import RGBDFrame
from probabilistic_voxel_sg.mapping.occupancy import (
    depth_observation_probabilities,
    project_old_map_to_depth,
)

from .map import ObjectSubmapSnapshot


@dataclass(frozen=True)
class ObjectVisibility:
    """Explainable components of one current-object visibility probability."""

    visibility_probability: float
    field_of_view_fraction: float
    valid_depth_fraction: float
    mean_unoccluded_probability: float
    mean_surface_probability: float
    mean_empty_probability: float
    mean_occluded_probability: float
    voxel_count: int
    in_view_voxel_count: int
    evaluated_ray_count: int
    projected_depth_median_m: float | None = None
    measured_depth_median_m: float | None = None
    residual_depth_median_m: float | None = None
    residual_depth_p10_m: float | None = None
    residual_depth_p90_m: float | None = None

    @property
    def foreground_occlusion_is_most_likely(self) -> bool:
        """Whether a closer foreground surface is the most likely outcome.

        Empty space is deliberately *not* an occlusion hold: an object that
        truly moved also leaves empty depth at its former pose.
        """
        return bool(
            self.mean_occluded_probability > self.mean_surface_probability
            and self.mean_occluded_probability >= self.mean_empty_probability
        )


def occlusion_protected_position(
    previous_position_world_m: np.ndarray,
    measured_position_world_m: np.ndarray,
    occlusion_probability: float,
) -> np.ndarray:
    """Fade a depth position toward the saved pose when its surface is hidden.

    The probability comes from projecting the stored local voxels into the
    current depth image.  It is deliberately continuous: no occlusion
    threshold decides whether a position is accepted or rejected.
    """
    previous = np.asarray(previous_position_world_m, dtype=np.float64)
    measured = np.asarray(measured_position_world_m, dtype=np.float64)
    if previous.shape != (3,) or measured.shape != (3,):
        raise ValueError("positions must be finite 3-vectors")
    if not np.isfinite(previous).all() or not np.isfinite(measured).all():
        raise ValueError("positions must be finite 3-vectors")
    occlusion = float(np.clip(occlusion_probability, 0.0, 1.0))
    return previous + (1.0 - occlusion) * (measured - previous)


def _frontmost_indices(pixels_uv: np.ndarray, depth_m: np.ndarray) -> np.ndarray:
    candidates = np.flatnonzero((pixels_uv[:, 0] >= 0) & np.isfinite(depth_m))
    if candidates.size == 0:
        return candidates
    pixels = pixels_uv[candidates]
    width = int(np.max(pixels[:, 0])) + 1
    linear = pixels[:, 1].astype(np.int64) * width + pixels[:, 0]
    order = np.lexsort((depth_m[candidates], linear))
    ordered_pixels = linear[order]
    first = np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]
    return candidates[order[first]]


def object_visibility_probability(
    snapshot: ObjectSubmapSnapshot,
    frame: RGBDFrame,
    *,
    T_world_object: np.ndarray | None = None,
    depth_standard_deviation_m: float = 0.03,
    patch_radius_px: int = 1,
) -> ObjectVisibility:
    """Estimate whether the object's current location can be checked by depth.

    Camera coverage is multiplied by valid, non-occluded depth evidence. A
    matching surface and empty space are both observable. A closer measured
    surface means that another surface occludes the object and contributes zero.
    """

    points_world = snapshot.points_world(T_world_object)
    count = len(points_world)
    if count == 0:
        return ObjectVisibility(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0)
    residual = project_old_map_to_depth(
        points_world,
        frame.depth_m,
        frame.intrinsics,
        frame.pose,
        patch_radius_px=patch_radius_px,
    )
    in_view = residual.pixels_uv[:, 0] >= 0
    in_view_count = int(np.count_nonzero(in_view))
    field_of_view_fraction = in_view_count / count
    in_view_indices = np.flatnonzero(in_view)
    frontmost = _frontmost_indices(
        residual.pixels_uv[in_view], residual.projected_depth_m[in_view]
    )
    evaluated_indices = in_view_indices[frontmost]
    if evaluated_indices.size == 0:
        return ObjectVisibility(
            0.0,
            field_of_view_fraction,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            count,
            in_view_count,
            0,
        )
    probabilities = depth_observation_probabilities(
        residual.residual_m[evaluated_indices], depth_standard_deviation_m
    )
    valid_depth_fraction = float(np.mean(probabilities.valid))
    unoccluded = probabilities.surface + probabilities.empty
    mean_unoccluded_probability = (
        float(np.mean(unoccluded[probabilities.valid]))
        if np.any(probabilities.valid)
        else 0.0
    )
    mean_surface_probability = (
        float(np.mean(probabilities.surface[probabilities.valid]))
        if np.any(probabilities.valid)
        else 0.0
    )
    mean_empty_probability = (
        float(np.mean(probabilities.empty[probabilities.valid]))
        if np.any(probabilities.valid)
        else 0.0
    )
    mean_occluded_probability = (
        float(np.mean(probabilities.occluded[probabilities.valid]))
        if np.any(probabilities.valid)
        else 0.0
    )
    visibility = (
        field_of_view_fraction
        * valid_depth_fraction
        * mean_unoccluded_probability
    )
    valid_indices = evaluated_indices[probabilities.valid]
    if valid_indices.size:
        projected_depth = residual.projected_depth_m[valid_indices]
        measured_depth = residual.measured_depth_m[valid_indices]
        residual_depth = residual.residual_m[valid_indices]
        projected_depth_median = float(np.median(projected_depth))
        measured_depth_median = float(np.median(measured_depth))
        residual_depth_median = float(np.median(residual_depth))
        residual_depth_p10 = float(np.percentile(residual_depth, 10.0))
        residual_depth_p90 = float(np.percentile(residual_depth, 90.0))
    else:
        projected_depth_median = None
        measured_depth_median = None
        residual_depth_median = None
        residual_depth_p10 = None
        residual_depth_p90 = None
    return ObjectVisibility(
        visibility_probability=float(np.clip(visibility, 0.0, 1.0)),
        field_of_view_fraction=float(field_of_view_fraction),
        valid_depth_fraction=valid_depth_fraction,
        mean_unoccluded_probability=mean_unoccluded_probability,
        mean_surface_probability=mean_surface_probability,
        mean_empty_probability=mean_empty_probability,
        mean_occluded_probability=mean_occluded_probability,
        voxel_count=count,
        in_view_voxel_count=in_view_count,
        evaluated_ray_count=int(evaluated_indices.size),
        projected_depth_median_m=projected_depth_median,
        measured_depth_median_m=measured_depth_median,
        residual_depth_median_m=residual_depth_median,
        residual_depth_p10_m=residual_depth_p10,
        residual_depth_p90_m=residual_depth_p90,
    )
