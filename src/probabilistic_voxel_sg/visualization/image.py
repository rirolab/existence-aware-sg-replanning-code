"""ROS Image construction helpers with lazy message imports."""

from __future__ import annotations

from typing import Any

import numpy as np


def bgr_to_rgb8(frame_bgr: np.ndarray) -> np.ndarray:
    frame = np.asarray(frame_bgr)
    if frame.ndim != 3 or frame.shape[2] != 3:
        raise ValueError("BGR frame must have shape (H, W, 3)")
    if frame.dtype != np.uint8:
        raise ValueError("BGR frame must use uint8 pixels")
    return np.ascontiguousarray(frame[:, :, ::-1])


def create_rgb8_image(frame_rgb: np.ndarray, *, frame_id: str, stamp: Any) -> Any:
    try:
        from sensor_msgs.msg import Image
        from std_msgs.msg import Header
    except ImportError as error:
        raise ImportError("ROS 2 sensor_msgs and std_msgs are required") from error
    frame = np.asarray(frame_rgb)
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError("RGB frame must be a uint8 array with shape (H, W, 3)")
    frame = np.ascontiguousarray(frame)
    height, width = frame.shape[:2]
    return Image(
        header=Header(stamp=stamp, frame_id=str(frame_id)),
        height=height,
        width=width,
        encoding="rgb8",
        is_bigendian=False,
        step=width * 3,
        data=frame.tobytes(),
    )
