"""Pinhole projection helpers for TF-based robot-mask previews."""

from __future__ import annotations

import numpy as np


def projection_intrinsics(projection) -> tuple[float, float, float, float]:
    """Return ``fx, fy, cx, cy`` from a ROS CameraInfo projection matrix."""
    matrix = np.asarray(projection, dtype=np.float64)
    if matrix.size != 12:
        raise ValueError("camera projection matrix must contain 12 values")
    matrix = matrix.reshape(3, 4)
    fx, fy = float(matrix[0, 0]), float(matrix[1, 1])
    cx, cy = float(matrix[0, 2]), float(matrix[1, 2])
    if not np.isfinite([fx, fy, cx, cy]).all() or fx <= 0.0 or fy <= 0.0:
        raise ValueError("camera projection intrinsics must be finite with positive focal lengths")
    return fx, fy, cx, cy


def project_optical_points(points_xyz, projection, *, min_depth: float = 1e-6):
    """Project optical-frame XYZ points and return pixels plus a depth-valid mask."""
    points = np.asarray(points_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape Nx3")
    if not np.isfinite(points).all():
        raise ValueError("points_xyz contains a non-finite value")
    if not np.isfinite(min_depth) or min_depth <= 0.0:
        raise ValueError("min_depth must be positive and finite")

    fx, fy, cx, cy = projection_intrinsics(projection)
    valid = points[:, 2] > min_depth
    pixels = np.full((len(points), 2), np.nan, dtype=np.float64)
    pixels[valid, 0] = fx * points[valid, 0] / points[valid, 2] + cx
    pixels[valid, 1] = fy * points[valid, 1] / points[valid, 2] + cy
    return pixels, valid


def quaternion_rotation_matrix(quaternion_xyzw) -> np.ndarray:
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion_xyzw must contain 4 finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion_xyzw must not be zero")
    x, y, z, w = quaternion / norm
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * w), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def transform_points(points_xyz, translation_xyz, quaternion_xyzw) -> np.ndarray:
    points = np.asarray(points_xyz, dtype=np.float64)
    translation = np.asarray(translation_xyz, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points_xyz must have shape Nx3")
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("translation_xyz must contain 3 finite values")
    rotation = quaternion_rotation_matrix(quaternion_xyzw)
    return points @ rotation.T + translation
