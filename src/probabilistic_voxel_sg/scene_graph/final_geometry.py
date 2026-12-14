"""Authoritative world geometry shared by relations and visualization."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.geometry.workspace import (
    WorkspaceModel,
    filter_workspace_points,
)

from .aabb import WorldAABB, world_voxel_points_aabb
from .object_boxes import clean_box_points


@dataclass(frozen=True)
class FinalWorldGeometry:
    """Filtered points and the authoritative relation/display AABB."""

    points_world: np.ndarray
    aabb: WorldAABB | None
    unconstrained_aabb: WorldAABB | None
    workspace_removed_count: int
    countertop_xy_removed_count: int
    percentile_removed_count: int
    aabb_clipped_count: int
    box_outlier_removed_count: int = 0


def _coordinate_percentile_filter(
    points: np.ndarray,
    percentiles: tuple[float, float],
    minimum_points: int,
) -> tuple[np.ndarray, int]:
    lower_percentile, upper_percentile = (float(value) for value in percentiles)
    if not 0.0 <= lower_percentile < upper_percentile <= 100.0:
        raise ValueError("coordinate percentiles must increase within [0, 100]")
    if minimum_points < 1:
        raise ValueError("minimum percentile point count must be positive")
    if len(points) < minimum_points:
        return points, 0
    lower, upper = np.percentile(
        points, (lower_percentile, upper_percentile), axis=0
    )
    keep = np.all((points >= lower) & (points <= upper), axis=1)
    if not np.any(keep):
        return points, 0
    return points[keep], int(np.count_nonzero(~keep))


def _bounds_world_xy(
    workspace_model: WorkspaceModel,
    bounds_xy: tuple[np.ndarray, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    lower, upper = bounds_xy
    local_corners = np.asarray([
        (x, y, 0.0)
        for x in (lower[0], upper[0])
        for y in (lower[1], upper[1])
    ], dtype=np.float64)
    world_corners = (
        workspace_model.origin_world_m
        + local_corners @ workspace_model.axes_world.T
    )
    return np.min(world_corners[:, :2], axis=0), np.max(
        world_corners[:, :2], axis=0
    )


def _intersect_aabb_with_xy_bounds(
    aabb: WorldAABB | None,
    workspace_model: WorkspaceModel,
    bounds_xy: tuple[np.ndarray, np.ndarray],
) -> WorldAABB | None:
    """Clamp a robust world AABB to a workspace rectangle's world-XY envelope."""

    if aabb is None:
        return None
    world_lower, world_upper = _bounds_world_xy(workspace_model, bounds_xy)
    minimum = aabb.min_xyz.copy()
    maximum = aabb.max_xyz.copy()
    minimum[:2] = np.maximum(minimum[:2], world_lower)
    maximum[:2] = np.minimum(maximum[:2], world_upper)
    if np.any(maximum[:2] <= minimum[:2]):
        return None
    return WorldAABB(
        object_id=aabb.object_id,
        label=aabb.label,
        min_xyz=minimum,
        max_xyz=maximum,
        source_voxel_count=aabb.source_voxel_count,
    )


def _countertop_bounds_before_sink(
    workspace_model: WorkspaceModel,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return the largest countertop slab that does not overlap the sink."""

    if workspace_model.sink_xy_bounds_m is None:
        return None
    counter_lower, counter_upper = workspace_model.countertop_xy_bounds_m
    sink_lower, sink_upper = workspace_model.sink_xy_bounds_m
    sink_lower = np.maximum(sink_lower, counter_lower)
    sink_upper = np.minimum(sink_upper, counter_upper)
    candidates = (
        (counter_lower, np.asarray([sink_lower[0], counter_upper[1]])),
        (np.asarray([sink_upper[0], counter_lower[1]]), counter_upper),
        (counter_lower, np.asarray([counter_upper[0], sink_lower[1]])),
        (np.asarray([counter_lower[0], sink_upper[1]]), counter_upper),
    )
    valid = [
        (lower.copy(), upper.copy())
        for lower, upper in candidates
        if np.all(upper > lower)
    ]
    if not valid:
        return None
    return max(valid, key=lambda item: float(np.prod(item[1] - item[0])))


def finalize_world_geometry(
    object_id: str,
    label: str,
    points_world_m: np.ndarray,
    voxel_size_m: float,
    *,
    workspace_model: WorkspaceModel | None = None,
    clip_countertop_xy_when_anchored: bool = False,
    coordinate_percentiles: tuple[float, float] = (2.0, 98.0),
    minimum_percentile_points: int = 50,
    aabb_xy_margin_m: float = 0.0,
    intersect_aabb_with_countertop_xy: bool = False,
    countertop_xy_intersection_margin_m: float = 0.0,
    intersect_aabb_with_sink_xy: bool = False,
    exclude_sink_from_countertop_aabb: bool = False,
    apply_workspace_point_filter: bool = True,
    clip_points_to_final_aabb: bool = False,
    remove_box_outliers: bool = False,
) -> FinalWorldGeometry:
    """Filter world points once, then derive the relation/display AABB.

    Movable callers enable remove_box_outliers for every receptacle role.
    This only filters derived geometry, never persistent voxel beliefs.
    Fixed structures retain their existing filtering policy.

    Live mapping leaves both countertop XY clipping options disabled: the
    countertop footprint is not a boundary for shelves or raised objects.
    Explicit legacy callers can still request clipping as described below.

    XY clipping is conditional on the robust object anchor lying inside the
    calibrated countertop. Objects anchored in another workspace are not
    incorrectly pulled onto the countertop by a few crossed-boundary points.
    Fixed structures instead retain their samples, compute a robust AABB, and
    optionally intersect only that box with the countertop's XY envelope.
    """

    points = np.asarray(points_world_m, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world_m must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world_m must be finite")
    countertop_xy_intersection_margin_m = float(
        countertop_xy_intersection_margin_m
    )
    if (
        not np.isfinite(countertop_xy_intersection_margin_m)
        or countertop_xy_intersection_margin_m < 0.0
    ):
        raise ValueError(
            "countertop XY intersection margin must be finite and non-negative"
        )
    workspace_removed = 0
    xy_removed = 0
    if workspace_model is not None and len(points) and apply_workspace_point_filter:
        filtered = filter_workspace_points(points, workspace_model)
        workspace_removed = len(points) - len(filtered.kept_indices)
        points = points[filtered.kept_indices]
        if clip_countertop_xy_when_anchored and len(points):
            local = workspace_model.to_countertop(points)
            lower, upper = workspace_model.countertop_xy_bounds_m
            anchor = np.median(local[:, :2], axis=0)
            if np.all((anchor >= lower) & (anchor <= upper)):
                inside = np.all(
                    (local[:, :2] >= lower) & (local[:, :2] <= upper), axis=1
                )
                xy_removed = int(np.count_nonzero(~inside))
                points = points[inside]
    box_outlier_removed = 0
    if remove_box_outliers:
        cleaned = clean_box_points(points, voxel_size_m)
        box_outlier_removed = len(points) - len(cleaned)
        points = cleaned
    points, percentile_removed = _coordinate_percentile_filter(
        points, coordinate_percentiles, minimum_percentile_points
    )
    points = np.array(points, dtype=np.float64, copy=True)
    aabb = world_voxel_points_aabb(
        object_id, label, points, voxel_size_m, xy_margin_m=aabb_xy_margin_m
    )
    unconstrained_aabb = aabb
    if (
        intersect_aabb_with_countertop_xy
        and workspace_model is not None
    ):
        lower, upper = workspace_model.countertop_xy_bounds_m
        margin = countertop_xy_intersection_margin_m
        aabb = _intersect_aabb_with_xy_bounds(
            aabb, workspace_model, (lower - margin, upper + margin)
        )
    if (
        intersect_aabb_with_sink_xy
        and workspace_model is not None
        and workspace_model.sink_xy_bounds_m is not None
    ):
        aabb = _intersect_aabb_with_xy_bounds(
            aabb, workspace_model, workspace_model.sink_xy_bounds_m
        )
    if exclude_sink_from_countertop_aabb and workspace_model is not None:
        countertop_bounds = _countertop_bounds_before_sink(workspace_model)
        if countertop_bounds is not None:
            aabb = _intersect_aabb_with_xy_bounds(
                aabb, workspace_model, countertop_bounds
            )
    aabb_clipped = 0
    if clip_points_to_final_aabb and len(points):
        if aabb is None:
            aabb_clipped = len(points)
            points = np.empty((0, 3), dtype=np.float64)
        else:
            inside = np.all(
                (points >= aabb.min_xyz) & (points <= aabb.max_xyz), axis=1
            )
            aabb_clipped = int(np.count_nonzero(~inside))
            points = points[inside]
            if len(points):
                voxel_count = len(np.unique(
                    np.floor(points / float(voxel_size_m)).astype(np.int64),
                    axis=0,
                ))
                aabb = WorldAABB(
                    object_id=aabb.object_id,
                    label=aabb.label,
                    min_xyz=aabb.min_xyz,
                    max_xyz=aabb.max_xyz,
                    source_voxel_count=voxel_count,
                )
            else:
                aabb = None
    points = np.array(points, dtype=np.float64, copy=True)
    points.setflags(write=False)
    return FinalWorldGeometry(
        points_world=points,
        aabb=aabb,
        unconstrained_aabb=unconstrained_aabb,
        workspace_removed_count=workspace_removed,
        countertop_xy_removed_count=xy_removed,
        percentile_removed_count=percentile_removed,
        aabb_clipped_count=aabb_clipped,
        box_outlier_removed_count=box_outlier_removed,
    )
