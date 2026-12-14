"""Synchronized RGB-D observation contract."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .camera import CameraIntrinsics
from .pose import CameraPose


@dataclass(frozen=True)
class RGBDFrame:
    """One aligned RGB-D frame and the camera calibration at capture time."""

    rgb: np.ndarray
    depth_m: np.ndarray
    intrinsics: CameraIntrinsics
    pose: CameraPose
    timestamp_s: float
    frame_id: str

    def __post_init__(self) -> None:
        rgb = np.array(self.rgb, copy=True)
        depth = np.array(self.depth_m, dtype=np.float32, copy=True)
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("rgb must have shape (height, width, 3)")
        if rgb.dtype != np.uint8:
            raise ValueError("rgb must use uint8 RGB values")
        if depth.ndim != 2 or depth.shape != rgb.shape[:2]:
            raise ValueError("depth_m must align with the RGB image")
        if rgb.shape[1] != self.intrinsics.width or rgb.shape[0] != self.intrinsics.height:
            raise ValueError("frame size must match camera intrinsics")
        if not np.isfinite(float(self.timestamp_s)):
            raise ValueError("timestamp_s must be finite")
        if not str(self.frame_id).strip():
            raise ValueError("frame_id must be non-empty")
        rgb.setflags(write=False)
        depth.setflags(write=False)
        object.__setattr__(self, "rgb", rgb)
        object.__setattr__(self, "depth_m", depth)

    @property
    def valid_depth_mask(self) -> np.ndarray:
        return np.isfinite(self.depth_m) & (self.depth_m > 0.0)
