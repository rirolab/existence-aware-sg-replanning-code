"""Convert PVSG raw mask measurements into evaluator candidate records."""

from __future__ import annotations

import numpy as np

from .oak_overlap import measure_preocclusion_grasp_overlap
from .wrist_contact import measure_jaw_corridor_overlap


def build_wrist_projected_contact_candidate(
    *,
    object_id: str,
    label: str,
    projected_object_mask: np.ndarray,
    left_contact_band: np.ndarray,
    right_contact_band: np.ndarray,
    jaw_corridor_mask: np.ndarray,
    depth_m: np.ndarray,
    projection_valid: bool,
    corridor_options: dict[str, object] | None = None,
) -> dict[str, object] | None:
    """Build one task2_10 wrist raw-evidence candidate.

    No identity ranking happens here.  Direct one- or two-finger contact and
    depth-validated jaw-corridor fallback are both preserved as candidates.
    """
    mask = np.asarray(projected_object_mask, dtype=bool)
    left = np.asarray(left_contact_band, dtype=bool)
    right = np.asarray(right_contact_band, dtype=bool)
    if mask.shape != left.shape or right.shape != mask.shape:
        raise ValueError("object mask and contact bands must share an image shape")
    options = dict(corridor_options or {})
    corridor = measure_jaw_corridor_overlap(
        mask, jaw_corridor_mask, depth_m, **options
    )
    left_band_pixels = int(np.count_nonzero(left))
    right_band_pixels = int(np.count_nonzero(right))
    left_pixels = int(np.count_nonzero(mask & left))
    right_pixels = int(np.count_nonzero(mask & right))
    direct_contact = bool(left_pixels or right_pixels)
    if not direct_contact and not corridor["accepted"]:
        return None
    left_coverage = 0.0 if left_band_pixels == 0 else left_pixels / float(left_band_pixels)
    right_coverage = 0.0 if right_band_pixels == 0 else right_pixels / float(right_band_pixels)
    return {
        "object_id": str(object_id),
        "class": str(label),
        "source": "wrist_projected_contact",
        "projection_valid": bool(projection_valid),
        "wrist_contact": {
            "left_coverage": left_coverage,
            "right_coverage": right_coverage,
            "bilateral": bool(left_pixels and right_pixels),
            "jaw_corridor_overlap": float(corridor["object_overlap_ratio"]),
            "jaw_corridor_overlap_pixels": int(corridor["overlap_pixels"]),
            "jaw_corridor_eligible": bool(corridor["accepted"]),
            "jaw_corridor_depth_valid_ratio": float(corridor["depth_valid_ratio"]),
            "jaw_corridor_depth_in_range_ratio": float(corridor["depth_in_range_ratio"]),
            "contact_source": (
                "direct_finger_contact" if direct_contact else "jaw_corridor_fallback"
            ),
        },
    }


def build_external_oak_grasp_mask_candidate(
    *,
    object_id: str,
    label: str,
    grasp_mask: np.ndarray,
    pre_occlusion_object_mask: np.ndarray,
    robot_mask: np.ndarray,
    overlap_options: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build one OAK temporal-corroboration candidate from raw masks."""
    measurement = measure_preocclusion_grasp_overlap(
        grasp_mask,
        pre_occlusion_object_mask,
        robot_mask,
        **dict(overlap_options or {}),
    )
    expanded = dict(measurement["expanded_overlap"])
    robot = dict(measurement["robot_occlusion"])
    raw = dict(measurement["raw_overlap"])
    return {
        "object_id": str(object_id),
        "class": str(label),
        "source": "external_oak_grasp_mask",
        "projection_valid": bool(expanded["available"]),
        "oak_overlap": {
            "overlap_pixels": int(expanded["overlap_pixels"]),
            "object_region_pixels": int(expanded["object_pixels"]),
            "object_region_overlap_ratio": float(expanded["overlap_ratio"]),
            "raw_overlap_pixels": int(raw["overlap_pixels"]),
            "raw_overlap_ratio": float(raw["overlap_ratio"]),
            "predicted_expanded_overlap_pixels": int(expanded["overlap_pixels"]),
            "predicted_expanded_overlap_ratio": float(expanded["overlap_ratio"]),
            "predicted_robot_occlusion_pixels": int(robot["overlap_pixels"]),
            "predicted_robot_occlusion_ratio": float(robot["overlap_ratio"]),
            "dilation_px": int(measurement["dilation_px"]),
            "accepted": bool(measurement["accepted"]),
        },
    }
