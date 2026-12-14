"""Read-only per-voxel summaries for evaluating the empirical ``g(Z,V)``.

This module deliberately does not change a submap or an object existence
belief.  It is the bridge used to validate a fitted inverse sensor function
against a replay before it is allowed to affect live mapping.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import RGBDFrame
from probabilistic_voxel_sg.mapping.occupancy.depth_residual import (
    project_old_map_to_depth,
)
from .z_likelihood_lookup import ZLikelihoodLookup
from .gaussian_uniform_likelihood import GaussianUniformLikelihood


@dataclass(frozen=True)
class ZLikelihoodShadowSummary:
    """JSON-ready evidence summary for one object's saved local voxels."""

    object_id: str
    label: str
    stored_voxel_count: int
    in_view_voxel_count: int
    evaluated_voxel_count: int
    valid_depth_voxel_count: int
    gated_voxel_count: int
    updated_voxel_count: int
    positive_evidence_voxel_count: int
    negative_evidence_voxel_count: int
    zero_evidence_voxel_count: int
    depth_residual_median_cm: float | None
    color_residual_median: float | None
    g_sum: float
    g_mean: float | None
    g_median: float | None
    g_p10: float | None
    g_p90: float | None

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def evaluate_z_likelihood_shadow(
    snapshot: Any,
    frame: RGBDFrame,
    *,
    T_world_object: np.ndarray,
    lookup: ZLikelihoodLookup | GaussianUniformLikelihood,
) -> ZLikelihoodShadowSummary:
    """Evaluate the fitted evidence on the current front-most old-map rays.

    A rear old voxel projecting onto the same pixel is not measured separately:
    only the front-most saved voxel on each ray is evaluated.  The current RGB
    is sampled at the same aligned pixel as current depth.
    """
    object_id, label = str(snapshot.object_id), str(snapshot.label)
    stored_count = int(snapshot.voxel_count)
    if stored_count == 0:
        return _empty_summary(object_id, label, 0, 0)
    points_world = snapshot.reference_points_world(T_world_object)
    frontmost_indices = _frontmost_indices(points_world, frame)
    in_view_count = int(len(frontmost_indices))
    if not in_view_count:
        return _empty_summary(object_id, label, stored_count, 0)
    projection = project_old_map_to_depth(
        points_world[frontmost_indices],
        frame.depth_m,
        frame.intrinsics,
        frame.pose,
        # Shadow evaluation must use the same one-pixel residual definition
        # as the likelihood fitting and the unassociated apply path.
        patch_radius_px=0,
    )
    pixels = projection.pixels_uv
    in_view = pixels[:, 0] >= 0
    selected = np.flatnonzero(in_view)
    if not len(selected):
        return _empty_summary(object_id, label, stored_count, in_view_count)
    selected_pixels = pixels[selected]
    reference_rgb = np.asarray(
        snapshot.reference_colors_rgb[frontmost_indices[selected]], dtype=np.float64
    )
    current_rgb = np.asarray(
        frame.rgb[selected_pixels[:, 1], selected_pixels[:, 0]], dtype=np.float64
    )
    color_residual = np.linalg.norm(current_rgb - reference_rgb, axis=1)
    depth_cm = np.asarray(projection.residual_m[selected], dtype=np.float64) * 100.0
    depth_m = np.asarray(projection.residual_m[selected], dtype=np.float64)
    depth_valid = np.isfinite(depth_m)
    evidence = lookup.evaluate(depth_m, color_residual, depth_valid)
    gate = (
        ~depth_valid
        | ~np.isfinite(color_residual)
        | (depth_m >= lookup.occlusion_threshold_m)
    )
    updated = ~gate
    positive = updated & (evidence > 0.0)
    negative = updated & (evidence < 0.0)
    zero = evidence == 0.0
    return ZLikelihoodShadowSummary(
        object_id=object_id,
        label=label,
        stored_voxel_count=stored_count,
        in_view_voxel_count=in_view_count,
        evaluated_voxel_count=int(len(selected)),
        valid_depth_voxel_count=int(np.count_nonzero(depth_valid)),
        gated_voxel_count=int(np.count_nonzero(gate)),
        updated_voxel_count=int(np.count_nonzero(updated)),
        positive_evidence_voxel_count=int(np.count_nonzero(positive)),
        negative_evidence_voxel_count=int(np.count_nonzero(negative)),
        zero_evidence_voxel_count=int(np.count_nonzero(zero)),
        depth_residual_median_cm=_finite_median(depth_cm),
        color_residual_median=_finite_median(color_residual),
        g_sum=float(np.sum(evidence)),
        g_mean=_finite_mean(evidence),
        g_median=_finite_median(evidence),
        g_p10=_finite_percentile(evidence, 10.0),
        g_p90=_finite_percentile(evidence, 90.0),
    )


def _empty_summary(
    object_id: str, label: str, stored_count: int, in_view_count: int
) -> ZLikelihoodShadowSummary:
    return ZLikelihoodShadowSummary(
        object_id=object_id, label=label,
        stored_voxel_count=stored_count, in_view_voxel_count=in_view_count,
        evaluated_voxel_count=0, valid_depth_voxel_count=0, gated_voxel_count=0,
        updated_voxel_count=0, positive_evidence_voxel_count=0,
        negative_evidence_voxel_count=0, zero_evidence_voxel_count=0,
        depth_residual_median_cm=None, color_residual_median=None,
        g_sum=0.0, g_mean=None, g_median=None, g_p10=None, g_p90=None,
    )


def _frontmost_indices(points_world: np.ndarray, frame: RGBDFrame) -> np.ndarray:
    """Choose one nearest old-map voxel per current camera pixel.

    Kept locally instead of importing visualization helpers: mapping must not
    depend on the visualization package, whose public imports include scene
    graph symbols that in turn depend on object submaps.
    """
    points = np.asarray(points_world, dtype=np.float64)
    points_camera = (points - frame.pose.translation) @ frame.pose.rotation
    depth = points_camera[:, 2]
    candidates = np.flatnonzero(depth > 0.0)
    if not len(candidates):
        return candidates
    camera = points_camera[candidates]
    candidate_depth = depth[candidates]
    u = np.floor(
        frame.intrinsics.fx * camera[:, 0] / candidate_depth
        + frame.intrinsics.cx + 0.5
    ).astype(np.int64)
    v = np.floor(
        frame.intrinsics.fy * camera[:, 1] / candidate_depth
        + frame.intrinsics.cy + 0.5
    ).astype(np.int64)
    inside = (
        (u >= 0) & (u < frame.intrinsics.width)
        & (v >= 0) & (v < frame.intrinsics.height)
    )
    candidates, u, v, candidate_depth = (
        candidates[inside], u[inside], v[inside], candidate_depth[inside]
    )
    if not len(candidates):
        return candidates
    pixel = v * int(frame.intrinsics.width) + u
    order = np.lexsort((candidate_depth, pixel))
    ordered_pixels = pixel[order]
    first_per_pixel = np.r_[True, ordered_pixels[1:] != ordered_pixels[:-1]]
    return candidates[order[first_per_pixel]]


def _finite_median(values: np.ndarray) -> float | None:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    return None if not len(valid) else float(np.median(valid))


def _finite_mean(values: np.ndarray) -> float | None:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    return None if not len(valid) else float(np.mean(valid))


def _finite_percentile(values: np.ndarray, percentile: float) -> float | None:
    valid = np.asarray(values, dtype=np.float64)
    valid = valid[np.isfinite(valid)]
    return None if not len(valid) else float(np.percentile(valid, percentile))
