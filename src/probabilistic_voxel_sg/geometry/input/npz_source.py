"""Portable NPZ input for synchronized RGB-D, intrinsics, and camera pose."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame


REQUIRED_KEYS = frozenset({"rgb", "depth_m", "K", "T_world_camera"})


def _scalar(data: np.lib.npyio.NpzFile, key: str, default: object) -> object:
    if key not in data:
        return default
    value = np.asarray(data[key])
    if value.size != 1:
        raise ValueError(f"{key} must be a scalar")
    return value.reshape(()).item()


def load_rgbd_pose_npz(path: str | Path) -> RGBDFrame:
    """Load the standalone packet schema without importing the legacy project."""

    packet_path = Path(path).expanduser().resolve()
    if not packet_path.is_file():
        raise FileNotFoundError(f"RGB-D pose packet not found: {packet_path}")
    with np.load(packet_path, allow_pickle=False) as data:
        missing = REQUIRED_KEYS.difference(data.files)
        if missing:
            raise ValueError(f"RGB-D pose packet is missing keys: {sorted(missing)}")
        rgb = np.asarray(data["rgb"])
        depth_m = np.asarray(data["depth_m"], dtype=np.float32)
        if rgb.ndim != 3:
            raise ValueError("packet rgb must have shape (height, width, 3)")
        intrinsics = CameraIntrinsics.from_matrix(
            data["K"], width=rgb.shape[1], height=rgb.shape[0]
        )
        pose = CameraPose(data["T_world_camera"])
        timestamp_s = float(_scalar(data, "timestamp_s", 0.0))
        frame_id = str(_scalar(data, "frame_id", packet_path.stem))
    return RGBDFrame(
        rgb=rgb,
        depth_m=depth_m,
        intrinsics=intrinsics,
        pose=pose,
        timestamp_s=timestamp_s,
        frame_id=frame_id,
    )


def save_rgbd_pose_npz(path: str | Path, frame: RGBDFrame) -> Path:
    """Write the portable input schema used by every downstream module."""

    packet_path = Path(path).expanduser().resolve()
    packet_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        packet_path,
        rgb=frame.rgb,
        depth_m=frame.depth_m,
        K=frame.intrinsics.matrix,
        T_world_camera=frame.pose.T_world_camera,
        timestamp_s=np.float64(frame.timestamp_s),
        frame_id=np.asarray(frame.frame_id),
    )
    return packet_path


class NpzRGBDPoseSource:
    """Read a finite ordered sequence of independently stored RGB-D packets."""

    def __init__(self, paths: Iterable[str | Path]):
        self._paths = iter(Path(path) for path in paths)

    def read(self) -> RGBDFrame | None:
        try:
            path = next(self._paths)
        except StopIteration:
            return None
        return load_rgbd_pose_npz(path)
