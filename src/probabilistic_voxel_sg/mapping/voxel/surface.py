"""Aggregate world point-cloud samples into unique object surface voxels."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import ObjectPointCloud

from .coordinates import world_points_to_voxel_indices
from .types import VoxelGridSpec, VoxelizedObject


def voxelize_object_surface(
    cloud: ObjectPointCloud,
    grid: VoxelGridSpec,
) -> VoxelizedObject:
    """Collapse all points in one grid cell while retaining observation support."""

    point_indices = world_points_to_voxel_indices(cloud.points_world, grid)
    unique_indices, inverse, counts = np.unique(
        point_indices,
        axis=0,
        return_inverse=True,
        return_counts=True,
    )
    color_sums = np.zeros((unique_indices.shape[0], 3), dtype=np.float64)
    np.add.at(color_sums, inverse, cloud.colors_rgb.astype(np.float64))
    mean_colors = np.rint(color_sums / counts[:, None]).astype(np.uint8)
    return VoxelizedObject(
        grid=grid,
        voxel_indices=unique_indices,
        point_counts=counts,
        mean_colors_rgb=mean_colors,
        detection=cloud.detection,
        frame_id=cloud.frame_id,
    )
