"""Raw external-OAK gripper overlap measurements for the holding gate.

These functions are a dependency-free port of task2_10's mask arithmetic.
They deliberately return measurements only: whether a measurement may identify
an object remains the responsibility of :class:`HoldingEvaluator`.
"""

from __future__ import annotations

import cv2
import numpy as np


def measure_grasp_overlap(
    grasp_mask: np.ndarray,
    object_mask: np.ndarray,
    *,
    min_overlap_ratio: float = 0.05,
    min_overlap_pixels: int = 16,
) -> dict[str, object]:
    """Measure a raw gripper-mask intersection with one object region."""
    grasp = np.asarray(grasp_mask, dtype=bool)
    region = np.asarray(object_mask, dtype=bool)
    if grasp.ndim != 2 or region.ndim != 2:
        raise ValueError("grasp and object masks must be 2D")
    if grasp.shape != region.shape:
        raise ValueError("grasp and object masks must have the same shape")
    ratio_threshold = float(min_overlap_ratio)
    pixel_threshold = int(min_overlap_pixels)
    if not 0.0 <= ratio_threshold <= 1.0:
        raise ValueError("minimum grasp overlap ratio must be in [0, 1]")
    if pixel_threshold < 1:
        raise ValueError("minimum grasp overlap pixels must be positive")
    object_pixels = int(np.count_nonzero(region))
    overlap_pixels = int(np.count_nonzero(grasp & region))
    overlap_ratio = 0.0 if object_pixels == 0 else overlap_pixels / float(object_pixels)
    return {
        "available": object_pixels > 0,
        "object_pixels": object_pixels,
        "overlap_pixels": overlap_pixels,
        "overlap_ratio": overlap_ratio,
        "accepted": bool(
            object_pixels > 0
            and overlap_pixels >= pixel_threshold
            and overlap_ratio >= ratio_threshold
        ),
    }


def measure_preocclusion_grasp_overlap(
    grasp_mask: np.ndarray,
    predicted_object_mask: np.ndarray,
    robot_mask: np.ndarray,
    *,
    dilation_px: int = 12,
    min_overlap_ratio: float = 0.05,
    min_overlap_pixels: int = 16,
) -> dict[str, object]:
    """Measure gripper proximity to a pre-occlusion object projection.

    The expanded gripper overlap is accepted only if the same projected region
    is also covered by the raw robot silhouette.  This prevents a nearby but
    unrelated object from becoming OAK-only held evidence.
    """
    grasp = np.asarray(grasp_mask, dtype=bool)
    predicted = np.asarray(predicted_object_mask, dtype=bool)
    robot = np.asarray(robot_mask, dtype=bool)
    if grasp.ndim != 2 or predicted.ndim != 2 or robot.ndim != 2:
        raise ValueError("grasp, predicted object, and robot masks must be 2D")
    if grasp.shape != predicted.shape or robot.shape != predicted.shape:
        raise ValueError("grasp, predicted object, and robot masks must match")
    radius = int(dilation_px)
    if radius < 0:
        raise ValueError("pre-occlusion grasp dilation must be non-negative")
    expanded = grasp.copy()
    if radius:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        expanded = cv2.dilate(grasp.astype(np.uint8), kernel).astype(bool)
    kwargs = {
        "min_overlap_ratio": min_overlap_ratio,
        "min_overlap_pixels": min_overlap_pixels,
    }
    raw = measure_grasp_overlap(grasp, predicted, **kwargs)
    expanded_overlap = measure_grasp_overlap(expanded, predicted, **kwargs)
    robot_occlusion = measure_grasp_overlap(robot, predicted, **kwargs)
    return {
        "accepted": bool(expanded_overlap["accepted"] and robot_occlusion["accepted"]),
        "dilation_px": radius,
        "raw_overlap": raw,
        "expanded_overlap": expanded_overlap,
        "robot_occlusion": robot_occlusion,
    }
