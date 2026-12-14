"""Bidirectional conversion between world coordinates and voxel coordinates."""

from __future__ import annotations

import numpy as np

from .types import VoxelGridSpec


def _coordinate_rows(values: np.ndarray, name: str) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != 2 or array.shape[1:] != (3,):
        raise ValueError(f"{name} must have shape (N, 3)")
    return array


def world_points_to_voxel_indices(
    points_world: np.ndarray,
    grid: VoxelGridSpec,
) -> np.ndarray:
    """Quantize world points with floor so negative coordinates remain correct."""

    points = _coordinate_rows(points_world, "points_world").astype(
        np.float64, copy=False
    )
    if not np.isfinite(points).all():
        raise ValueError("points_world must be finite")
    scaled = (points - grid.origin_array) / grid.voxel_size_m
    lower = float(np.iinfo(np.int64).min)
    upper = float(np.iinfo(np.int64).max)
    if np.any(scaled < lower) or np.any(scaled >= upper):
        raise OverflowError("world coordinate is outside int64 voxel-index range")
    return np.floor(scaled).astype(np.int64)


def voxel_indices_to_world_centers(
    voxel_indices: np.ndarray,
    grid: VoxelGridSpec,
) -> np.ndarray:
    """Return the metric center of each indexed voxel in the world frame."""

    indices = _coordinate_rows(voxel_indices, "voxel_indices")
    if not np.issubdtype(indices.dtype, np.integer):
        if not np.isfinite(indices).all() or not np.equal(indices, np.floor(indices)).all():
            raise ValueError("voxel_indices must contain integer values")
    indices = indices.astype(np.int64, copy=False)
    return (
        grid.origin_array
        + (indices.astype(np.float64) + 0.5) * grid.voxel_size_m
    )
