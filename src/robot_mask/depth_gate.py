"""CPU helpers for pruning a projected robot mask with aligned depth."""

from __future__ import annotations

import numpy as np
import cv2

from robot_mask.tf_projection import project_optical_points


def rasterize_point_depth(
    optical_points,
    projection,
    image_shape,
    *,
    splat_radius_px: int = 1,
) -> np.ndarray:
    """Z-buffer optical-frame surface points into a float32 depth image."""
    points = np.asarray(optical_points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("optical_points must have shape Nx3")
    height, width = [int(value) for value in image_shape[:2]]
    if height <= 0 or width <= 0:
        raise ValueError("image_shape must have positive height and width")
    radius = int(splat_radius_px)
    if radius < 0:
        raise ValueError("splat_radius_px must be non-negative")

    pixels, in_front = project_optical_points(points, projection)
    rounded = np.rint(pixels[in_front]).astype(np.int32)
    depths = points[in_front, 2].astype(np.float32)
    predicted = np.full(height * width, np.inf, dtype=np.float32)
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            if dx * dx + dy * dy > radius * radius:
                continue
            x = rounded[:, 0] + dx
            y = rounded[:, 1] + dy
            inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
            flat_indices = y[inside] * width + x[inside]
            np.minimum.at(predicted, flat_indices, depths[inside])
    predicted = predicted.reshape(height, width)
    predicted[~np.isfinite(predicted)] = np.nan
    return predicted


def classify_depth_gate(
    predicted_depth,
    observed_depth,
    *,
    tolerance_m: float = 0.04,
) -> dict[str, np.ndarray]:
    """Classify projected pixels using RGB-aligned observed depth."""
    predicted = np.asarray(predicted_depth, dtype=np.float32)
    observed = np.asarray(observed_depth, dtype=np.float32)
    if predicted.shape != observed.shape or predicted.ndim != 2:
        raise ValueError("predicted_depth and observed_depth must have equal HxW shape")
    tolerance = float(tolerance_m)
    if not np.isfinite(tolerance) or tolerance <= 0.0:
        raise ValueError("tolerance_m must be positive and finite")

    projected = np.isfinite(predicted) & (predicted > 0.0)
    observed_valid = np.isfinite(observed) & (observed > 0.0)
    comparable = projected & observed_valid
    delta = np.full(predicted.shape, np.nan, dtype=np.float32)
    delta[comparable] = observed[comparable] - predicted[comparable]
    matched = comparable & (np.abs(delta) <= tolerance)
    observed_closer = comparable & (delta < -tolerance)
    observed_farther = comparable & (delta > tolerance)
    depth_missing = projected & ~observed_valid
    # Preserve projected pixels when passive stereo has no measurement on the
    # robot's dark/glossy surface. Valid contradictory depth is always pruned.
    gated = matched | depth_missing
    return {
        "projected": projected,
        "matched": matched,
        "observed_closer": observed_closer,
        "observed_farther": observed_farther,
        "depth_missing": depth_missing,
        "gated": gated,
        "delta_m": delta,
    }


def refine_depth_gate(
    classes,
    *,
    missing_support_radius_px: int = 6,
    close_radius_px: int = 2,
) -> np.ndarray:
    """Keep only supported missing-depth pixels and close small interior holes."""
    projected = np.asarray(classes["projected"], dtype=bool)
    matched = np.asarray(classes["matched"], dtype=bool)
    missing = np.asarray(classes["depth_missing"], dtype=bool)
    if projected.shape != matched.shape or projected.shape != missing.shape:
        raise ValueError("depth gate class masks must have equal shape")
    support_radius = int(missing_support_radius_px)
    close_radius = int(close_radius_px)
    if support_radius < 0 or close_radius < 0:
        raise ValueError("refinement radii must be non-negative")

    if support_radius:
        size = 2 * support_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        support = cv2.dilate(matched.astype(np.uint8), kernel) > 0
    else:
        support = matched
    supported_missing = missing & support
    gated = matched | supported_missing
    if close_radius:
        size = 2 * close_radius + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        gated = cv2.morphologyEx(gated.astype(np.uint8), cv2.MORPH_CLOSE, kernel) > 0
    # Refinement may fill gaps but must never grow beyond the geometric prior.
    classes["supported_missing"] = supported_missing
    classes["gated"] = gated & projected
    return classes["gated"]
