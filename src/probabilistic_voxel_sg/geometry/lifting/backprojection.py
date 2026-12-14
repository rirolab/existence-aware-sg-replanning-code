"""Pinhole backprojection from aligned depth pixels to camera coordinates."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import (
    CameraPointCloud,
    InstanceMask,
    RGBDFrame,
)


def backproject_valid_pixels(
    frame: RGBDFrame,
    instance: InstanceMask,
    valid_depth_mask: np.ndarray,
) -> CameraPointCloud:
    """Backproject valid instance pixels in row-major order.

    The camera convention is the common optical frame: x points right, y points
    down, and z points forward. Pixel coordinates are stored as ``(u, v)``.
    """

    valid = np.asarray(valid_depth_mask, dtype=bool)
    image_shape = frame.depth_m.shape
    if instance.mask.shape != image_shape or valid.shape != image_shape:
        raise ValueError("frame, instance mask, and valid depth mask must align")
    if np.any(valid & ~instance.mask):
        raise ValueError("valid depth mask must be a subset of the instance mask")
    rows_v, columns_u = np.nonzero(valid)
    if rows_v.size == 0:
        raise ValueError("valid depth mask must contain at least one pixel")
    depths = frame.depth_m[rows_v, columns_u].astype(np.float64)
    if not np.isfinite(depths).all() or (depths <= 0.0).any():
        raise ValueError("valid depth mask contains invalid depth values")
    intrinsics = frame.intrinsics
    points_camera = np.column_stack(
        (
            (columns_u - intrinsics.cx) * depths / intrinsics.fx,
            (rows_v - intrinsics.cy) * depths / intrinsics.fy,
            depths,
        )
    ).astype(np.float32)
    pixels_uv = np.column_stack((columns_u, rows_v)).astype(np.int32)
    colors_rgb = frame.rgb[rows_v, columns_u]
    return CameraPointCloud(
        points_camera=points_camera,
        pixels_uv=pixels_uv,
        colors_rgb=colors_rgb,
        detection=instance.detection,
        frame_id=frame.frame_id,
    )
