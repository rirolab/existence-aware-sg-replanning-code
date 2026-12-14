"""Thin orchestration layer for one-frame instance lifting."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from probabilistic_voxel_sg.core import (
    Detection2D,
    InstanceMask,
    ObjectPointCloud,
    RGBDFrame,
)

from .backprojection import backproject_valid_pixels
from .coordinate_transform import transform_camera_cloud_to_world
from .depth_filter import DepthFilterConfig, valid_instance_depth_mask


def lift_instance_to_world(
    frame: RGBDFrame,
    instance: InstanceMask,
    depth_filter: DepthFilterConfig = DepthFilterConfig(),
) -> ObjectPointCloud:
    """Filter, backproject, and transform one instance without hidden state."""

    valid_depth = valid_instance_depth_mask(frame.depth_m, instance, depth_filter)
    camera_cloud = backproject_valid_pixels(frame, instance, valid_depth)
    return transform_camera_cloud_to_world(camera_cloud, frame.pose)


def lift_instances_to_world(
    frame: RGBDFrame,
    instances: Sequence[InstanceMask],
    depth_filter: DepthFilterConfig = DepthFilterConfig(),
) -> list[ObjectPointCloud]:
    """Lift instances in input order; an invalid instance remains an explicit error."""

    return [
        lift_instance_to_world(frame, instance, depth_filter)
        for instance in instances
    ]


def lift_full_depth_surface_to_world(
    frame: RGBDFrame,
    depth_filter: DepthFilterConfig = DepthFilterConfig(),
) -> ObjectPointCloud:
    """Lift all valid depth pixels as one semantic-unknown geometry surface."""

    height, width = frame.depth_m.shape
    full_frame = InstanceMask(
        detection=Detection2D(
            bbox_xyxy=(0.0, 0.0, float(width), float(height)),
            label="unknown",
            score=1.0,
        ),
        mask=np.ones((height, width), dtype=bool),
    )
    return lift_instance_to_world(frame, full_frame, depth_filter)
