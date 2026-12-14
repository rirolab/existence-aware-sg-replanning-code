"""Stable data contracts shared by otherwise independent modules."""

from .camera import CameraIntrinsics
from .detection import Detection2D
from .frame import RGBDFrame
from .point_cloud import CameraPointCloud, ObjectPointCloud
from .pose import CameraPose
from .segmentation import InstanceMask

__all__ = [
    "CameraIntrinsics",
    "CameraPose",
    "CameraPointCloud",
    "Detection2D",
    "InstanceMask",
    "ObjectPointCloud",
    "RGBDFrame",
]
