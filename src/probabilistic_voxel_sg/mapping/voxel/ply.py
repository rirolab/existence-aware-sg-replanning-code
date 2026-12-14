"""Dependency-free colored PLY export for sparse surface voxel inspection."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from .coordinates import voxel_indices_to_world_centers
from .types import VoxelGridSpec, VoxelizedObject


def aggregate_colored_surface_voxels(
    grid: VoxelGridSpec,
    observations: Sequence[VoxelizedObject],
) -> tuple[np.ndarray, np.ndarray]:
    """Return unique world centers and support-weighted RGB values."""

    items = list(observations)
    if not items:
        raise ValueError("at least one surface observation is required")
    if any(item.grid != grid for item in items):
        raise ValueError("surface observations must use the supplied voxel grid")
    indices = np.concatenate([item.voxel_indices for item in items], axis=0)
    supports = np.concatenate([item.point_counts for item in items]).astype(np.float64)
    colors = np.concatenate([item.mean_colors_rgb for item in items], axis=0)
    unique_indices, inverse = np.unique(indices, axis=0, return_inverse=True)
    support_sums = np.bincount(inverse, weights=supports)
    color_sums = np.column_stack(
        [
            np.bincount(inverse, weights=colors[:, channel] * supports)
            for channel in range(3)
        ]
    )
    mean_colors = np.rint(color_sums / support_sums[:, None]).astype(np.uint8)
    centers = voxel_indices_to_world_centers(unique_indices, grid).astype(np.float32)
    return centers, mean_colors


def save_colored_points_ply(
    path: str | Path,
    points_world: np.ndarray,
    colors_rgb: np.ndarray,
) -> Path:
    """Write a binary little-endian vertex PLY readable by Open3D and CloudCompare."""

    points = np.asarray(points_world, dtype=np.float32)
    colors = np.asarray(colors_rgb, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors_rgb must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world must be finite")
    vertex_dtype = np.dtype(
        [
            ("x", "<f4"),
            ("y", "<f4"),
            ("z", "<f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
        ]
    )
    vertices = np.empty(points.shape[0], dtype=vertex_dtype)
    vertices["x"], vertices["y"], vertices["z"] = points.T
    vertices["red"], vertices["green"], vertices["blue"] = colors.T
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment probabilistic_voxel_sg sparse surface centers\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n"
    ).encode("ascii")
    output = Path(path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        stream.write(header)
        vertices.tofile(stream)
    return output


def save_surface_voxels_ply(
    path: str | Path,
    grid: VoxelGridSpec,
    observations: Sequence[VoxelizedObject],
) -> Path:
    centers, colors = aggregate_colored_surface_voxels(grid, observations)
    return save_colored_points_ply(path, centers, colors)
