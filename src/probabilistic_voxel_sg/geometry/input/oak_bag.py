"""OAK-specific ROS bag contracts and dependency-free depth decoding."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import (
    CameraIntrinsics,
    CameraPose,
    RGBDFrame,
)

from .rgbd_sync import match_rgbd_timestamps


@dataclass(frozen=True)
class OakBagTopics:
    rgb: str = "/oak/rgb/image_rect/compressed"
    depth: str = "/oak/stereo/image_raw"
    camera_info: str = "/oak/rgb/camera_info_rect"
    tf: str = "/tf"
    tf_static: str = "/tf_static"
    world_frame: str = "world"
    camera_frame: str = "oak_rgb_camera_optical_frame"

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not str(value).strip():
                raise ValueError(f"{name} must be non-empty")


def decode_oak_depth_16uc1(
    data: bytes,
    *,
    width: int,
    height: int,
    step_bytes: int,
    is_bigendian: bool = False,
    unit_scale_m: float = 0.001,
    min_depth_m: float = 0.50,
    max_depth_m: float = 3.00,
) -> np.ndarray:
    """Decode OAK depth and globally invalidate values outside the work range."""

    width = int(width)
    height = int(height)
    step_bytes = int(step_bytes)
    unit_scale = float(unit_scale_m)
    min_depth = float(min_depth_m)
    max_depth = float(max_depth_m)
    if width <= 0 or height <= 0:
        raise ValueError("depth width and height must be positive")
    if step_bytes < width * 2 or step_bytes % 2:
        raise ValueError("16UC1 step_bytes must contain complete uint16 rows")
    if not np.isfinite(unit_scale) or unit_scale <= 0.0:
        raise ValueError("unit_scale_m must be positive and finite")
    if not np.isfinite(min_depth) or min_depth <= 0.0:
        raise ValueError("min_depth_m must be positive and finite")
    if not np.isfinite(max_depth) or max_depth <= min_depth:
        raise ValueError("max_depth_m must be greater than min_depth_m")
    expected_size = height * step_bytes
    if len(data) != expected_size:
        raise ValueError(
            f"depth data size must be {expected_size} bytes, got {len(data)}"
        )

    dtype = np.dtype(">u2" if is_bigendian else "<u2")
    row_width = step_bytes // 2
    raw = np.frombuffer(data, dtype=dtype).reshape(height, row_width)[:, :width]
    metric_depth = raw.astype(np.float64) * unit_scale
    depth_m = metric_depth.astype(np.float32)
    invalid = (
        (raw == 0)
        | (raw == np.iinfo(np.uint16).max)
        | (metric_depth < min_depth)
        | (metric_depth > max_depth)
    )
    depth_m[invalid] = 0.0
    depth_m.setflags(write=False)
    return depth_m


def transform_components_to_matrix(
    translation_xyz: tuple[float, float, float],
    quaternion_xyzw: tuple[float, float, float, float],
) -> np.ndarray:
    """Convert ROS translation and quaternion fields to a rigid transform."""

    translation = np.asarray(translation_xyz, dtype=np.float64)
    quaternion = np.asarray(quaternion_xyzw, dtype=np.float64)
    if translation.shape != (3,) or not np.isfinite(translation).all():
        raise ValueError("translation_xyz must contain three finite values")
    if quaternion.shape != (4,) or not np.isfinite(quaternion).all():
        raise ValueError("quaternion_xyzw must contain four finite values")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-12:
        raise ValueError("quaternion_xyzw must have non-zero norm")
    x, y, z, w = quaternion / norm
    rotation = np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = rotation
    transform[:3, 3] = translation
    return transform


def _stamp_ns(message: Any) -> int:
    return int(message.header.stamp.sec) * 1_000_000_000 + int(
        message.header.stamp.nanosec
    )


def extract_oak_rgbd_frame(
    bag: str | Path,
    *,
    start_offset_s: float = 0.0,
    max_sync_delta_s: float = 0.020,
    topics: OakBagTopics = OakBagTopics(),
) -> RGBDFrame:
    """Extract the first valid synchronized OAK frame after a bag-relative offset."""

    if start_offset_s < 0.0:
        raise ValueError("start_offset_s must be non-negative")
    if max_sync_delta_s <= 0.0:
        raise ValueError("max_sync_delta_s must be positive")
    try:
        import cv2
        import rosbag2_py
        import tf2_ros
        from builtin_interfaces.msg import Time as TimeMessage
        from rclpy.duration import Duration
        from rclpy.serialization import deserialize_message
        from rclpy.time import Time
        from sensor_msgs.msg import CameraInfo, CompressedImage, Image
        from tf2_msgs.msg import TFMessage
    except ImportError as error:
        raise ImportError("ROS 2, tf2_ros and OpenCV are required for OAK bag input") from error

    bag_path = Path(bag).expanduser().resolve()
    if not bag_path.exists():
        raise FileNotFoundError(f"rosbag not found: {bag_path}")
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag_path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    topic_types = {item.name: item.type for item in reader.get_all_topics_and_types()}
    expected_types = {
        topics.rgb: "sensor_msgs/msg/CompressedImage",
        topics.depth: "sensor_msgs/msg/Image",
        topics.camera_info: "sensor_msgs/msg/CameraInfo",
        topics.tf: "tf2_msgs/msg/TFMessage",
        topics.tf_static: "tf2_msgs/msg/TFMessage",
    }
    for topic, expected_type in expected_types.items():
        if topic_types.get(topic) != expected_type:
            raise ValueError(f"bag topic {topic} must have type {expected_type}")
    reader.set_filter(rosbag2_py.StorageFilter(topics=list(expected_types)))

    tf_buffer = tf2_ros.Buffer(cache_time=Duration(seconds=1_000.0))
    rgb_messages: list[Any] = []
    depth_messages: list[Any] = []
    info_messages: list[Any] = []
    origin_rgb_ns = None
    selected_rgb_bag_ns = None
    target_rgb_ns = None
    collection_margin_ns = round(max_sync_delta_s * 1e9)
    while reader.has_next():
        topic, serialized, bag_timestamp_ns = reader.read_next()
        if topic in (topics.tf, topics.tf_static):
            tf_message = deserialize_message(serialized, TFMessage)
            for transform in tf_message.transforms:
                if topic == topics.tf_static:
                    tf_buffer.set_transform_static(transform, "rosbag")
                else:
                    tf_buffer.set_transform(transform, "rosbag")
            continue
        message_type = {
            topics.rgb: CompressedImage,
            topics.depth: Image,
            topics.camera_info: CameraInfo,
        }[topic]
        message = deserialize_message(serialized, message_type)
        timestamp_ns = _stamp_ns(message)
        if topic == topics.rgb and origin_rgb_ns is None:
            origin_rgb_ns = timestamp_ns
            target_rgb_ns = origin_rgb_ns + round(start_offset_s * 1e9)
        if target_rgb_ns is None or timestamp_ns < target_rgb_ns - collection_margin_ns:
            continue
        if topic == topics.rgb:
            rgb_messages.append(message)
            if timestamp_ns >= target_rgb_ns and selected_rgb_bag_ns is None:
                selected_rgb_bag_ns = int(bag_timestamp_ns)
        elif topic == topics.depth:
            depth_messages.append(message)
        else:
            info_messages.append(message)
        if (
            selected_rgb_bag_ns is not None
            and int(bag_timestamp_ns) - selected_rgb_bag_ns > 200_000_000
        ):
            break

    if selected_rgb_bag_ns is None:
        raise ValueError("bag ended before the requested OAK RGB frame")
    rgb_messages.sort(key=_stamp_ns)
    depth_messages.sort(key=_stamp_ns)
    info_messages.sort(key=_stamp_ns)
    matches = match_rgbd_timestamps(
        [_stamp_ns(message) for message in rgb_messages],
        [_stamp_ns(message) for message in depth_messages],
        [_stamp_ns(message) for message in info_messages],
        max_delta_ns=collection_margin_ns,
    )
    assert target_rgb_ns is not None
    matches = [
        match for match in matches if match.rgb_timestamp_ns >= target_rgb_ns
    ]
    if not matches:
        raise ValueError("no synchronized OAK RGB-D frame was found within tolerance")
    match = matches[0]
    rgb_message = rgb_messages[match.rgb_index]
    depth_message = depth_messages[match.depth_index]
    info_message = info_messages[match.camera_info_index]
    if rgb_message.header.frame_id != topics.camera_frame:
        raise ValueError("OAK RGB message does not use the configured camera frame")
    if depth_message.header.frame_id != topics.camera_frame:
        raise ValueError("OAK depth is not aligned to the configured RGB camera frame")
    if depth_message.encoding != "16UC1":
        raise ValueError("OAK aligned depth must use 16UC1 encoding")

    bgr = cv2.imdecode(
        np.frombuffer(rgb_message.data, dtype=np.uint8), cv2.IMREAD_COLOR
    )
    if bgr is None:
        raise ValueError("failed to decode OAK compressed RGB frame")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    depth_m = decode_oak_depth_16uc1(
        bytes(depth_message.data),
        width=depth_message.width,
        height=depth_message.height,
        step_bytes=depth_message.step,
        is_bigendian=bool(depth_message.is_bigendian),
    )
    if rgb.shape[:2] != depth_m.shape:
        raise ValueError("OAK RGB and depth dimensions must be aligned")
    intrinsics = CameraIntrinsics.from_matrix(
        np.asarray(info_message.k, dtype=np.float64).reshape(3, 3),
        width=info_message.width,
        height=info_message.height,
    )

    stamp = TimeMessage(
        sec=int(match.rgb_timestamp_ns // 1_000_000_000),
        nanosec=int(match.rgb_timestamp_ns % 1_000_000_000),
    )
    resolved = tf_buffer.lookup_transform(
        topics.world_frame,
        topics.camera_frame,
        Time.from_msg(stamp),
        timeout=Duration(seconds=0.0),
    )
    translation = resolved.transform.translation
    rotation = resolved.transform.rotation
    pose = CameraPose(
        transform_components_to_matrix(
            (translation.x, translation.y, translation.z),
            (rotation.x, rotation.y, rotation.z, rotation.w),
        )
    )
    return RGBDFrame(
        rgb=rgb,
        depth_m=depth_m,
        intrinsics=intrinsics,
        pose=pose,
        timestamp_s=match.rgb_timestamp_ns * 1e-9,
        frame_id=f"oak:{match.rgb_timestamp_ns}",
    )
