"""Depth-aware image-space margins for robot exclusion masks."""

from __future__ import annotations

import math

import cv2
import numpy as np


def horizontal_focal_length_px(width: int, hfov_deg: float) -> float:
    """Recover the horizontal focal length in pixels from image width/HFOV."""
    width = int(width)
    hfov_deg = float(hfov_deg)
    if width < 1:
        raise ValueError("image width must be positive")
    if not np.isfinite(hfov_deg) or not 0.0 < hfov_deg < 180.0:
        raise ValueError("hfov_deg must be finite and between 0 and 180")
    return width / (2.0 * math.tan(math.radians(hfov_deg) / 2.0))


def expand_robot_mask_metric(
    robot_mask: np.ndarray,
    depth_m: np.ndarray,
    hfov_deg: float,
    margin_m: float,
) -> np.ndarray:
    """Expand a robot mask by an approximately metric lateral margin.

    The nearest-mask distance is measured in pixels. For each valid-depth
    pixel, the requested metric margin is converted to pixels using
    ``radius_px = margin_m * focal_length_px / depth_m``. This keeps a 5 mm
    margin approximately 5 mm wide as the robot moves toward/away from the
    camera instead of using one fixed dilation kernel.
    """
    mask = np.asarray(robot_mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float32)
    if mask.ndim != 2:
        raise ValueError(f"robot_mask must be HxW, got {mask.shape}")
    if depth.shape != mask.shape:
        raise ValueError(
            f"depth shape {depth.shape} does not match robot mask {mask.shape}"
        )

    margin_m = float(margin_m)
    if not np.isfinite(margin_m) or margin_m < 0.0:
        raise ValueError("margin_m must be a non-negative finite value")
    if margin_m == 0.0 or not np.any(mask):
        return mask.copy()

    focal_px = horizontal_focal_length_px(mask.shape[1], hfov_deg)
    valid_depth = np.isfinite(depth) & (depth > 0.0)
    if not np.any(valid_depth):
        return mask.copy()

    # distanceTransform measures each nonzero pixel's distance to the nearest
    # zero pixel. Robot pixels are therefore the zero-valued seed region.
    outside_robot = (~mask).astype(np.uint8)
    distance_px = cv2.distanceTransform(outside_robot, cv2.DIST_L2, 5)
    radius_px = np.zeros_like(depth, dtype=np.float32)
    radius_px[valid_depth] = margin_m * focal_px / depth[valid_depth]

    expanded = mask | (valid_depth & (distance_px <= radius_px))
    return np.asarray(expanded, dtype=bool)


def exclude_robot_from_depth_mask(
    valid_depth_mask: np.ndarray,
    robot_mask: np.ndarray,
    depth_m: np.ndarray,
    hfov_deg: float,
    margin_m: float,
):
    """Return the ObjectMemory depth mask and expanded robot exclusion mask."""
    valid = np.asarray(valid_depth_mask, dtype=bool)
    depth = np.asarray(depth_m)
    if valid.shape != depth.shape:
        raise ValueError(
            f"valid depth mask {valid.shape} does not match depth {depth.shape}"
        )
    exclusion = expand_robot_mask_metric(
        robot_mask,
        depth,
        hfov_deg,
        margin_m,
    )
    return valid & ~exclusion, exclusion


def dilate_robot_mask_pixels(robot_mask: np.ndarray, margin_px: int) -> np.ndarray:
    """Return a fixed-pixel robot margin for object-geometry extraction only.

    This is deliberately separate from the metric mask used by robot
    occlusion decisions.  Its job is to remove segmentation/depth leakage at
    the robot silhouette before an object's 3D bbox is estimated.
    """
    mask = np.asarray(robot_mask, dtype=bool)
    if mask.ndim != 2:
        raise ValueError(f"robot_mask must be HxW, got {mask.shape}")
    margin_px = int(margin_px)
    if margin_px < 0:
        raise ValueError("margin_px must be non-negative")
    if margin_px == 0 or not np.any(mask):
        return mask.copy()

    kernel_size = 2 * margin_px + 1
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (kernel_size, kernel_size),
    )
    dilated = cv2.dilate(mask.astype(np.uint8), kernel, iterations=1)
    return dilated.astype(bool)
