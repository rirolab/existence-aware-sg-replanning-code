"""Low-overhead strided depth sampling for the high-rate geometry map."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame


def sample_aligned_depth_to_world(
    depth_m: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
    *,
    pixel_stride: int = 2,
    min_depth_m: float = 0.10,
    max_depth_m: float = 3.00,
) -> np.ndarray:
    """Backproject aligned depth without allocating an RGBDFrame or RGB image."""

    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.ndim != 2 or depth.shape != (intrinsics.height, intrinsics.width):
        raise ValueError("depth_m must match camera intrinsics")
    pixel_stride = int(pixel_stride)
    min_depth = float(min_depth_m)
    max_depth = float(max_depth_m)
    if pixel_stride < 1:
        raise ValueError("pixel_stride must be positive")
    if not np.isfinite(min_depth) or min_depth <= 0.0:
        raise ValueError("min_depth_m must be positive and finite")
    if not np.isfinite(max_depth) or max_depth <= min_depth:
        raise ValueError("max_depth_m must be greater than min_depth_m")

    sampled_depth = depth[::pixel_stride, ::pixel_stride]
    valid = (
        np.isfinite(sampled_depth)
        & (sampled_depth >= min_depth)
        & (sampled_depth <= max_depth)
    )
    sampled_rows, sampled_columns = np.nonzero(valid)
    if sampled_rows.size == 0:
        return np.empty((0, 3), dtype=np.float32)
    rows = sampled_rows * pixel_stride
    columns = sampled_columns * pixel_stride
    depths = sampled_depth[sampled_rows, sampled_columns].astype(np.float64)
    points_camera = np.column_stack(
        (
            (columns - intrinsics.cx) * depths / intrinsics.fx,
            (rows - intrinsics.cy) * depths / intrinsics.fy,
            depths,
        )
    )
    points_world = points_camera @ pose.rotation.T + pose.translation
    return points_world.astype(np.float32)


def sample_depth_surface_to_world(
    frame: RGBDFrame,
    *,
    pixel_stride: int = 2,
    min_depth_m: float = 0.10,
    max_depth_m: float = 3.00,
) -> np.ndarray:
    """Backproject a regular depth subsample directly into world coordinates."""

    return sample_aligned_depth_to_world(
        frame.depth_m,
        frame.intrinsics,
        frame.pose,
        pixel_stride=pixel_stride,
        min_depth_m=min_depth_m,
        max_depth_m=max_depth_m,
    )
