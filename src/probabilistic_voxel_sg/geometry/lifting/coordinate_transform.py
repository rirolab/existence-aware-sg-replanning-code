"""Rigid coordinate conversion for lifted instance observations."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import (
    CameraPointCloud,
    CameraPose,
    ObjectPointCloud,
)


def transform_camera_cloud_to_world(
    cloud: CameraPointCloud,
    pose: CameraPose,
) -> ObjectPointCloud:
    """Apply ``T_world_camera`` to every row-vector camera point."""

    points_world = (
        cloud.points_camera.astype(np.float64) @ pose.rotation.T
        + pose.translation
    ).astype(np.float32)
    return ObjectPointCloud(
        points_world=points_world,
        pixels_uv=cloud.pixels_uv,
        colors_rgb=cloud.colors_rgb,
        detection=cloud.detection,
        frame_id=cloud.frame_id,
    )
