"""Register wrist depth pixels in the wrist colour-camera image plane."""

from __future__ import annotations

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics


def align_wrist_depth_to_color(
    depth_m: np.ndarray,
    *,
    depth_intrinsics: CameraIntrinsics,
    color_intrinsics: CameraIntrinsics,
    rotation_depth_to_color: np.ndarray,
    translation_depth_to_color_m: np.ndarray,
) -> np.ndarray:
    """Align depth to colour with a nearest-surface z-buffer.

    This is the PVSG-local port of the previous holding stack's RealSense
    depth-to-colour registration; no parent repository import is required.
    """
    depth = np.asarray(depth_m, dtype=np.float32)
    if depth.shape != (depth_intrinsics.height, depth_intrinsics.width):
        raise ValueError("depth shape must match depth intrinsics")
    rotation = np.asarray(rotation_depth_to_color, dtype=np.float64)
    translation = np.asarray(translation_depth_to_color_m, dtype=np.float64)
    if rotation.shape != (3, 3) or not np.isfinite(rotation).all():
        raise ValueError("depth-to-color rotation must be finite 3x3")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("depth-to-color translation must be three finite values")
    valid = np.isfinite(depth) & (depth > 0.0)
    aligned = np.zeros((color_intrinsics.height, color_intrinsics.width), dtype=np.float32)
    if not np.any(valid):
        return aligned
    rows, columns = np.nonzero(valid)
    z = depth[rows, columns].astype(np.float64)
    points_depth = np.column_stack((
        (columns - depth_intrinsics.cx) * z / depth_intrinsics.fx,
        (rows - depth_intrinsics.cy) * z / depth_intrinsics.fy,
        z,
    ))
    points_color = points_depth @ rotation.T + translation
    z = points_color[:, 2]
    front = np.isfinite(points_color).all(axis=1) & (z > 0.0)
    points_color, z = points_color[front], z[front]
    if not len(z):
        return aligned
    u = np.rint(color_intrinsics.fx * points_color[:, 0] / z + color_intrinsics.cx).astype(np.int64)
    v = np.rint(color_intrinsics.fy * points_color[:, 1] / z + color_intrinsics.cy).astype(np.int64)
    inside = (u >= 0) & (u < color_intrinsics.width) & (v >= 0) & (v < color_intrinsics.height)
    flat = np.full(color_intrinsics.width * color_intrinsics.height, np.inf, dtype=np.float32)
    np.minimum.at(flat, v[inside] * color_intrinsics.width + u[inside], z[inside].astype(np.float32))
    aligned = flat.reshape(color_intrinsics.height, color_intrinsics.width)
    aligned[~np.isfinite(aligned)] = 0.0
    return aligned
