"""RGB-D and pose input adapters."""

from .npz_source import NpzRGBDPoseSource, load_rgbd_pose_npz, save_rgbd_pose_npz
from .oak_bag import (
    OakBagTopics,
    decode_oak_depth_16uc1,
    extract_oak_rgbd_frame,
    transform_components_to_matrix,
)
from .rgbd_sync import RGBDMatch, match_rgbd_timestamps
from .source import RGBDPoseSource
from .transform_chain import resolve_transform_chain

__all__ = [
    "NpzRGBDPoseSource",
    "OakBagTopics",
    "RGBDMatch",
    "RGBDPoseSource",
    "load_rgbd_pose_npz",
    "decode_oak_depth_16uc1",
    "extract_oak_rgbd_frame",
    "transform_components_to_matrix",
    "resolve_transform_chain",
    "match_rgbd_timestamps",
    "save_rgbd_pose_npz",
]
