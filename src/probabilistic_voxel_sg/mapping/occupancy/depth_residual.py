"""Vectorized old-map projection and depth-residual observation states."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose


@dataclass(frozen=True)
class DepthObservationProbabilities:
    """Continuous surface, occlusion and empty-space evidence per depth ray."""

    surface: np.ndarray
    occluded: np.ndarray
    empty: np.ndarray
    valid: np.ndarray

    def __post_init__(self) -> None:
        arrays = tuple(np.asarray(value) for value in (
            self.surface, self.occluded, self.empty, self.valid
        ))
        if len({value.shape for value in arrays}) != 1:
            raise ValueError("depth probability arrays must be aligned")
        surface, occluded, empty, valid = arrays
        if valid.dtype != np.bool_:
            raise ValueError("depth probability validity must be boolean")
        probabilities = (surface, occluded, empty)
        if any(not np.isfinite(value).all() for value in probabilities):
            raise ValueError("depth probabilities must be finite")
        if any(np.any((value < 0.0) | (value > 1.0)) for value in probabilities):
            raise ValueError("depth probabilities must lie in [0, 1]")
        total = surface + occluded + empty
        if not np.allclose(total[valid], 1.0, atol=1e-6):
            raise ValueError("valid depth probabilities must sum to one")
        if np.any(total[~valid] != 0.0):
            raise ValueError("invalid depth samples must carry zero probability")
        for name, value in zip(
            ("surface", "occluded", "empty", "valid"), arrays
        ):
            copied = np.array(value, copy=True)
            copied.setflags(write=False)
            object.__setattr__(self, name, copied)


def depth_observation_probabilities(
    residual_m: np.ndarray,
    standard_deviation_m: float | np.ndarray,
) -> DepthObservationProbabilities:
    """Interpret ``expected depth - measured depth`` without hard state boundaries."""

    residual = np.asarray(residual_m, dtype=np.float64)
    deviation = np.asarray(standard_deviation_m, dtype=np.float64)
    try:
        deviation = np.broadcast_to(deviation, residual.shape)
    except ValueError as error:
        raise ValueError("depth uncertainty must broadcast to residuals") from error
    if np.any(~np.isfinite(deviation)) or np.any(deviation <= 0.0):
        raise ValueError("depth uncertainty must be positive and finite")
    valid = np.isfinite(residual)
    normalized = np.zeros(residual.shape, dtype=np.float64)
    normalized[valid] = residual[valid] / deviation[valid]
    surface = np.zeros(residual.shape, dtype=np.float64)
    surface[valid] = np.exp(-0.5 * normalized[valid] ** 2)
    positive = normalized >= 0.0
    sigmoid = np.empty(residual.shape, dtype=np.float64)
    sigmoid[positive] = 1.0 / (1.0 + np.exp(-normalized[positive]))
    growth = np.exp(normalized[~positive])
    sigmoid[~positive] = growth / (1.0 + growth)
    remaining = 1.0 - surface
    occluded = np.zeros(residual.shape, dtype=np.float64)
    occluded[valid] = remaining[valid] * sigmoid[valid]
    empty = np.zeros(residual.shape, dtype=np.float64)
    empty[valid] = remaining[valid] - occluded[valid]
    return DepthObservationProbabilities(
        surface=surface.astype(np.float32),
        occluded=occluded.astype(np.float32),
        empty=empty.astype(np.float32),
        valid=valid,
    )


@dataclass(frozen=True)
class DepthResidualBatch:
    """Continuous depth residuals aligned with the input world points.

    This class deliberately contains no discrete ``visible / occluded /
    disappeared`` state.  Every live caller must turn ``residual_m`` into the
    continuous surface, foreground-occlusion and empty-space probabilities
    through :func:`depth_observation_probabilities`.
    """

    pixels_uv: np.ndarray
    projected_depth_m: np.ndarray
    measured_depth_m: np.ndarray
    residual_m: np.ndarray

    def __post_init__(self) -> None:
        pixels = np.array(self.pixels_uv, dtype=np.int32, copy=True)
        projected = np.array(self.projected_depth_m, dtype=np.float32, copy=True)
        measured = np.array(self.measured_depth_m, dtype=np.float32, copy=True)
        residual = np.array(self.residual_m, dtype=np.float32, copy=True)
        count = projected.shape[0]
        if pixels.shape != (count, 2):
            raise ValueError("pixels_uv must have shape (N, 2)")
        if any(values.shape != (count,) for values in (measured, residual)):
            raise ValueError("depth residual arrays must be point-aligned")
        for values in (pixels, projected, measured, residual):
            values.setflags(write=False)
        object.__setattr__(self, "pixels_uv", pixels)
        object.__setattr__(self, "projected_depth_m", projected)
        object.__setattr__(self, "measured_depth_m", measured)
        object.__setattr__(self, "residual_m", residual)


def project_old_map_to_depth(
    points_world: np.ndarray,
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    *,
    patch_radius_px: int = 1,
) -> DepthResidualBatch:
    """Project old world points and measure ``d_projected - d_sensor``.

    Interpretation is intentionally deferred to the one probabilistic
    likelihood function.  This keeps an arbitrary depth threshold from
    creating a second, contradictory visibility decision.
    """

    points = np.asarray(points_world, dtype=np.float64)
    depth = np.asarray(depth_m)
    patch_radius_px = int(patch_radius_px)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world must be finite")
    if depth.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("depth shape must match camera intrinsics")
    if patch_radius_px < 0:
        raise ValueError("patch_radius_px must be non-negative")

    point_count = points.shape[0]
    pixels = np.full((point_count, 2), -1, dtype=np.int32)
    measured = np.full(point_count, np.nan, dtype=np.float32)
    residual = np.full(point_count, np.nan, dtype=np.float32)
    points_camera = (points - pose.translation) @ pose.rotation
    projected = points_camera[:, 2].astype(np.float32)
    in_front = projected > 0.0
    if not np.any(in_front):
        return DepthResidualBatch(pixels, projected, measured, residual)

    candidate_indices = np.flatnonzero(in_front)
    candidate_points = points_camera[candidate_indices]
    candidate_depth = candidate_points[:, 2]
    u_float = intrinsics.fx * candidate_points[:, 0] / candidate_depth + intrinsics.cx
    v_float = intrinsics.fy * candidate_points[:, 1] / candidate_depth + intrinsics.cy
    u = np.floor(u_float + 0.5).astype(np.int64)
    v = np.floor(v_float + 0.5).astype(np.int64)
    inside = (
        (u >= 0)
        & (u < intrinsics.width)
        & (v >= 0)
        & (v < intrinsics.height)
    )
    visible_indices = candidate_indices[inside]
    if visible_indices.size == 0:
        return DepthResidualBatch(pixels, projected, measured, residual)

    visible_u = u[inside]
    visible_v = v[inside]
    pixels[visible_indices, 0] = visible_u
    pixels[visible_indices, 1] = visible_v
    if patch_radius_px == 0:
        sensor_depth = depth[visible_v, visible_u].astype(np.float32, copy=False)
    else:
        offsets = np.arange(-patch_radius_px, patch_radius_px + 1, dtype=np.int64)
        offset_u, offset_v = np.meshgrid(offsets, offsets)
        neighbor_u = visible_u[:, None] + offset_u.reshape(1, -1)
        neighbor_v = visible_v[:, None] + offset_v.reshape(1, -1)
        neighbor_inside = (
            (neighbor_u >= 0)
            & (neighbor_u < intrinsics.width)
            & (neighbor_v >= 0)
            & (neighbor_v < intrinsics.height)
        )
        clipped_u = np.clip(neighbor_u, 0, intrinsics.width - 1)
        clipped_v = np.clip(neighbor_v, 0, intrinsics.height - 1)
        neighbor_depth = depth[clipped_v, clipped_u].astype(np.float32, copy=True)
        neighbor_depth[~neighbor_inside] = np.nan
        neighbor_depth[
            ~np.isfinite(neighbor_depth) | (neighbor_depth <= 0.0)
        ] = np.nan
        valid_neighbor_count = np.count_nonzero(np.isfinite(neighbor_depth), axis=1)
        sensor_depth = np.full(visible_indices.size, np.nan, dtype=np.float32)
        has_neighbor = valid_neighbor_count > 0
        if np.any(has_neighbor):
            sensor_depth[has_neighbor] = np.nanmedian(
                neighbor_depth[has_neighbor], axis=1
            )
    sensor_valid = np.isfinite(sensor_depth) & (sensor_depth > 0.0)
    evaluated_indices = visible_indices[sensor_valid]
    if evaluated_indices.size == 0:
        return DepthResidualBatch(pixels, projected, measured, residual)

    evaluated_sensor_depth = sensor_depth[sensor_valid]
    measured[evaluated_indices] = evaluated_sensor_depth
    evaluated_residual = projected[evaluated_indices] - evaluated_sensor_depth
    residual[evaluated_indices] = evaluated_residual
    return DepthResidualBatch(pixels, projected, measured, residual)


def frontmost_reference_indices(pixels_uv: np.ndarray, projected_depth_m: np.ndarray) -> np.ndarray:
    """Choose one nearest old voxel per image ray."""

    pixels = np.asarray(pixels_uv, dtype=np.int32)
    depth = np.asarray(projected_depth_m, dtype=np.float64)
    candidates = np.flatnonzero(np.isfinite(depth))
    if not len(candidates):
        return candidates
    width = int(np.max(pixels[candidates, 0])) + 1
    linear = (
        pixels[candidates, 1].astype(np.int64) * width
        + pixels[candidates, 0]
    )
    order = np.lexsort((depth[candidates], linear))
    ordered_pixels = linear[order]
    first = np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]
    return candidates[order[first]]
