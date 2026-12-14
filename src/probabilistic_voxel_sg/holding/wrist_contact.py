"""Raw wrist-camera jaw geometry measurements for holding identity evidence."""

from __future__ import annotations

import cv2
import numpy as np


def _mask_centroid(mask: np.ndarray) -> np.ndarray | None:
    rows, cols = np.nonzero(np.asarray(mask, dtype=bool))
    if rows.size == 0:
        return None
    return np.asarray((float(np.mean(cols)), float(np.mean(rows))))


def build_inner_finger_contact_bands(
    left_finger_mask: np.ndarray,
    right_finger_mask: np.ndarray,
    *,
    dilation_px: int,
) -> dict[str, np.ndarray | list[float]] | None:
    """Expand each finger's inward edge only toward the other finger.

    This is the task2_10 jaw-contact construction.  It avoids treating the
    outer side of a finger as physical evidence for an object being grasped.
    """
    left = np.asarray(left_finger_mask, dtype=bool)
    right = np.asarray(right_finger_mask, dtype=bool)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("left/right finger masks must be same-shape 2D masks")
    radius = int(dilation_px)
    if radius < 0:
        raise ValueError("contact dilation must be non-negative")
    left_center = _mask_centroid(left)
    right_center = _mask_centroid(right)
    if left_center is None or right_center is None:
        return None
    direction = right_center - left_center
    norm = float(np.linalg.norm(direction))
    if norm <= 1e-6:
        return None
    direction /= norm
    kernel3 = np.ones((3, 3), dtype=np.uint8)

    def inward_boundary(mask: np.ndarray, center: np.ndarray, toward: np.ndarray):
        boundary = mask & ~cv2.erode(mask.astype(np.uint8), kernel3).astype(bool)
        rows, cols = np.nonzero(boundary)
        inward = np.zeros_like(mask)
        if rows.size:
            vectors = np.column_stack((cols, rows)) - center
            inward[rows[(vectors @ toward) >= 0.0], cols[(vectors @ toward) >= 0.0]] = True
        edge = inward.copy()
        if radius:
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
            )
            inward = cv2.dilate(inward.astype(np.uint8), kernel).astype(bool)
            grid_y, grid_x = np.indices(mask.shape)
            inward &= ((grid_x - center[0]) * toward[0] + (grid_y - center[1]) * toward[1]) >= 0.0
        return edge, inward

    left_edge, left_band = inward_boundary(left, left_center, direction)
    right_edge, right_band = inward_boundary(right, right_center, -direction)
    return {
        "left": left_band,
        "right": right_band,
        "left_inner_edge": left_edge,
        "right_inner_edge": right_edge,
        "left_center_xy": left_center.tolist(),
        "right_center_xy": right_center.tolist(),
    }


def build_jaw_corridor(
    left_inner_edge: np.ndarray,
    right_inner_edge: np.ndarray,
    *,
    margin_px: int = 0,
) -> np.ndarray:
    """Fill the image-space area bounded by both inward finger edges."""
    left = np.asarray(left_inner_edge, dtype=bool)
    right = np.asarray(right_inner_edge, dtype=bool)
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("jaw inner edges must be same-shape 2D masks")
    rows, cols = np.nonzero(left | right)
    corridor = np.zeros(left.shape, dtype=np.uint8)
    if rows.size < 3 or not np.any(left) or not np.any(right):
        return corridor.astype(bool)
    cv2.fillConvexPoly(corridor, cv2.convexHull(np.column_stack((cols, rows)).astype(np.int32)), 1)
    radius = int(margin_px)
    if radius < 0:
        raise ValueError("jaw corridor margin must be non-negative")
    if radius:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        corridor = cv2.dilate(corridor, kernel)
    return corridor.astype(bool)


def measure_jaw_corridor_overlap(
    object_mask: np.ndarray,
    corridor_mask: np.ndarray,
    depth_m: np.ndarray,
    *,
    min_overlap_pixels: int = 16,
    min_object_overlap_ratio: float = 0.01,
    min_depth_valid_ratio: float = 0.25,
    min_depth_m: float = 0.05,
    max_depth_m: float = 0.25,
) -> dict[str, object]:
    """Measure depth-validated object coverage inside the jaw corridor."""
    mask = np.asarray(object_mask, dtype=bool)
    corridor = np.asarray(corridor_mask, dtype=bool)
    depth = np.asarray(depth_m, dtype=np.float32)
    if mask.shape != corridor.shape or depth.shape != mask.shape:
        raise ValueError("object, corridor, and depth arrays must match")
    intersection = mask & corridor
    overlap_pixels = int(np.count_nonzero(intersection))
    object_pixels = int(np.count_nonzero(mask))
    object_overlap_ratio = 0.0 if object_pixels == 0 else overlap_pixels / float(object_pixels)
    sampled = depth[intersection]
    valid = np.isfinite(sampled) & (sampled > 0.0)
    valid_pixels = int(np.count_nonzero(valid))
    depth_valid_ratio = 0.0 if overlap_pixels == 0 else valid_pixels / float(overlap_pixels)
    in_range = valid & (sampled >= float(min_depth_m)) & (sampled <= float(max_depth_m))
    in_range_pixels = int(np.count_nonzero(in_range))
    depth_in_range_ratio = 0.0 if valid_pixels == 0 else in_range_pixels / float(valid_pixels)
    return {
        "accepted": bool(
            overlap_pixels >= int(min_overlap_pixels)
            and object_overlap_ratio >= float(min_object_overlap_ratio)
            and depth_valid_ratio >= float(min_depth_valid_ratio)
            and depth_in_range_ratio >= 0.5
        ),
        "overlap_pixels": overlap_pixels,
        "object_pixels": object_pixels,
        "object_overlap_ratio": object_overlap_ratio,
        "depth_valid_pixels": valid_pixels,
        "depth_valid_ratio": depth_valid_ratio,
        "depth_in_range_pixels": in_range_pixels,
        "depth_in_range_ratio": depth_in_range_ratio,
    }
