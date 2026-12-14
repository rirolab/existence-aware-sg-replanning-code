"""Validated contracts for one global voxel grid and object surface observations."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from probabilistic_voxel_sg.core import Detection2D


@dataclass(frozen=True)
class VoxelGridSpec:
    """World-aligned grid shared by every future global-map voxel."""

    voxel_size_m: float = 0.005
    origin_world: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        size = float(self.voxel_size_m)
        origin = tuple(float(value) for value in self.origin_world)
        if not np.isfinite(size) or size <= 0.0:
            raise ValueError("voxel_size_m must be positive and finite")
        if len(origin) != 3 or not np.isfinite(origin).all():
            raise ValueError("origin_world must contain three finite values")
        object.__setattr__(self, "voxel_size_m", size)
        object.__setattr__(self, "origin_world", origin)

    @property
    def origin_array(self) -> np.ndarray:
        return np.asarray(self.origin_world, dtype=np.float64)


@dataclass(frozen=True)
class VoxelizedObject:
    """Unique surface voxels contributed by one segmented object observation."""

    grid: VoxelGridSpec
    voxel_indices: np.ndarray
    point_counts: np.ndarray
    mean_colors_rgb: np.ndarray
    detection: Detection2D
    frame_id: str

    def __post_init__(self) -> None:
        indices = np.array(self.voxel_indices, dtype=np.int64, copy=True)
        counts = np.array(self.point_counts, dtype=np.int64, copy=True)
        colors = np.array(self.mean_colors_rgb, dtype=np.uint8, copy=True)
        if indices.ndim != 2 or indices.shape[1:] != (3,):
            raise ValueError("voxel_indices must have shape (N, 3)")
        voxel_count = indices.shape[0]
        if voxel_count < 1:
            raise ValueError("voxelized object must contain at least one voxel")
        if counts.shape != (voxel_count,) or (counts <= 0).any():
            raise ValueError("point_counts must contain one positive value per voxel")
        if colors.shape != (voxel_count, 3):
            raise ValueError("mean_colors_rgb must have shape (N, 3)")
        if np.unique(indices, axis=0).shape[0] != voxel_count:
            raise ValueError("voxel_indices must be unique within one object")
        if not str(self.frame_id).strip():
            raise ValueError("frame_id must be non-empty")
        for array in (indices, counts, colors):
            array.setflags(write=False)
        object.__setattr__(self, "voxel_indices", indices)
        object.__setattr__(self, "point_counts", counts)
        object.__setattr__(self, "mean_colors_rgb", colors)

    @property
    def voxel_count(self) -> int:
        return int(self.voxel_indices.shape[0])

    @property
    def observed_point_count(self) -> int:
        return int(self.point_counts.sum())
