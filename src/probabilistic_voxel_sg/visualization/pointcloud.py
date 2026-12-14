"""Packed XYZRGB PointCloud2 construction with lazy ROS imports."""

from __future__ import annotations

from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose


XYZRGB_DTYPE = np.dtype(
    [("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")]
)


def camera_frontmost_indices(
    points_world: np.ndarray,
    intrinsics: CameraIntrinsics,
    pose: CameraPose,
) -> np.ndarray:
    """Return one nearest PVSG point for each current camera pixel.

    This is a rendering operation only: it does not remove a rear object's
    local voxels.  A bowl in front of a tray therefore hides the tray in the
    camera-aligned cloud while both object maps remain available for 3-D and
    scene-graph use.
    """

    points = np.asarray(points_world, dtype=np.float64)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world must be finite")
    if len(points) == 0:
        return np.empty((0,), dtype=np.int64)
    points_camera = (points - pose.translation) @ pose.rotation
    depth = points_camera[:, 2]
    in_front = depth > 0.0
    candidate = np.flatnonzero(in_front)
    if not len(candidate):
        return candidate
    camera = points_camera[candidate]
    candidate_depth = depth[candidate]
    u = np.floor(intrinsics.fx * camera[:, 0] / candidate_depth + intrinsics.cx + 0.5).astype(np.int64)
    v = np.floor(intrinsics.fy * camera[:, 1] / candidate_depth + intrinsics.cy + 0.5).astype(np.int64)
    inside = (
        (u >= 0) & (u < intrinsics.width)
        & (v >= 0) & (v < intrinsics.height)
    )
    candidate, u, v, candidate_depth = (
        candidate[inside], u[inside], v[inside], candidate_depth[inside]
    )
    if not len(candidate):
        return candidate
    pixel = v * int(intrinsics.width) + u
    # lexsort's final key is primary: group by pixel, then choose minimum depth.
    order = np.lexsort((candidate_depth, pixel))
    ordered_pixel = pixel[order]
    first = np.r_[True, ordered_pixel[1:] != ordered_pixel[:-1]]
    return candidate[order[first]]


def pack_xyzrgb_vertices(
    points_world: np.ndarray,
    colors_rgb: np.ndarray,
) -> np.ndarray:
    points = np.asarray(points_world, dtype=np.float32)
    colors = np.asarray(colors_rgb, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1:] != (3,):
        raise ValueError("points_world must have shape (N, 3)")
    if colors.shape != points.shape:
        raise ValueError("colors_rgb must have shape (N, 3)")
    if not np.isfinite(points).all():
        raise ValueError("points_world must be finite")
    vertices = np.empty(points.shape[0], dtype=XYZRGB_DTYPE)
    vertices["x"], vertices["y"], vertices["z"] = points.T
    packed_rgb = (
        (colors[:, 0].astype(np.uint32) << 16)
        | (colors[:, 1].astype(np.uint32) << 8)
        | colors[:, 2].astype(np.uint32)
    )
    vertices["rgb"] = packed_rgb.view(np.float32)
    return vertices


def create_colored_pointcloud2(
    points_world: np.ndarray,
    colors_rgb: np.ndarray,
    *,
    frame_id: str,
    stamp: Any,
) -> Any:
    try:
        from sensor_msgs.msg import PointCloud2, PointField
        from std_msgs.msg import Header
    except ImportError as error:
        raise ImportError("ROS 2 sensor_msgs and std_msgs are required") from error
    frame_id = str(frame_id).strip()
    if not frame_id:
        raise ValueError("frame_id must be non-empty")
    vertices = pack_xyzrgb_vertices(points_world, colors_rgb)
    return PointCloud2(
        header=Header(stamp=stamp, frame_id=frame_id),
        height=1,
        width=vertices.shape[0],
        fields=[
            PointField(name="x", offset=0, datatype=PointField.FLOAT32, count=1),
            PointField(name="y", offset=4, datatype=PointField.FLOAT32, count=1),
            PointField(name="z", offset=8, datatype=PointField.FLOAT32, count=1),
            PointField(name="rgb", offset=12, datatype=PointField.FLOAT32, count=1),
        ],
        is_bigendian=False,
        point_step=16,
        row_step=16 * vertices.shape[0],
        data=vertices.tobytes(),
        is_dense=True,
    )
