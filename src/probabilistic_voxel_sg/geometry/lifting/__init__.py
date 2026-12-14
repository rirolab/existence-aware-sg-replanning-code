"""Lift instance masks and aligned depth into world-coordinate geometry."""

from .backprojection import backproject_valid_pixels
from .coordinate_transform import transform_camera_cloud_to_world
from .depth_filter import (
    DepthFilterConfig,
    InsufficientDepthError,
    valid_instance_depth_mask,
)
from .pipeline import (
    lift_full_depth_surface_to_world,
    lift_instance_to_world,
    lift_instances_to_world,
)
from .io import load_object_clouds_npz, save_object_clouds_npz
from .sampling import sample_aligned_depth_to_world, sample_depth_surface_to_world

__all__ = [
    "DepthFilterConfig",
    "InsufficientDepthError",
    "backproject_valid_pixels",
    "lift_instance_to_world",
    "lift_instances_to_world",
    "lift_full_depth_surface_to_world",
    "load_object_clouds_npz",
    "save_object_clouds_npz",
    "sample_depth_surface_to_world",
    "sample_aligned_depth_to_world",
    "transform_camera_cloud_to_world",
    "valid_instance_depth_mask",
]
