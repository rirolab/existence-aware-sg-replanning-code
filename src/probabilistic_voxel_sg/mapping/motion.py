"""Continuous evidence that one direct 2-D track has moved in 3-D."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class BboxMotionDiagnostics:
    """Dimensionless 2-D motion evidence relative to a reliable box."""

    center_displacement_ratio: float
    scale_change: float
    motion_probability: float


def projected_mask_overlap(observed_mask: np.ndarray, projected_old_mask: np.ndarray) -> float:
    """Return IoU between a current detection and the old projected submap."""

    observed = np.asarray(observed_mask, dtype=bool)
    projected = np.asarray(projected_old_mask, dtype=bool)
    if observed.shape != projected.shape:
        raise ValueError("observed and projected masks must have the same shape")
    union = int(np.count_nonzero(observed | projected))
    if union == 0:
        return 0.0
    return float(np.count_nonzero(observed & projected) / union)


def bbox_iou(previous_box_xyxy: tuple[float, float, float, float], current_box_xyxy: tuple[float, float, float, float]) -> float:
    """Return ordinary IoU for two ``(x1, y1, x2, y2)`` detector boxes."""

    previous = np.asarray(previous_box_xyxy, dtype=np.float64)
    current = np.asarray(current_box_xyxy, dtype=np.float64)
    if previous.shape != (4,) or current.shape != (4,):
        raise ValueError("bounding boxes must contain four coordinates")
    lower = np.maximum(previous[:2], current[:2])
    upper = np.minimum(previous[2:], current[2:])
    intersection = np.maximum(0.0, upper - lower)
    intersection_area = float(intersection[0] * intersection[1])
    previous_area = float(np.prod(np.maximum(0.0, previous[2:] - previous[:2])))
    current_area = float(np.prod(np.maximum(0.0, current[2:] - current[:2])))
    union = previous_area + current_area - intersection_area
    return 0.0 if union <= 0.0 else float(np.clip(intersection_area / union, 0.0, 1.0))


def bbox_motion_diagnostics(
    reference_box_xyxy: tuple[float, float, float, float],
    current_box_xyxy: tuple[float, float, float, float],
    *,
    observation_reliability: float,
    moving_prior: float = 0.20,
) -> BboxMotionDiagnostics:
    """Infer 2-D motion from center and scale change without changing state.

    Robot/person/depth occlusion enters as observation noise. It therefore
    makes a changed box ambiguous instead of turning the change into certain
    motion. The returned probability is diagnostic until replay evidence shows
    that stationary receptacles and moved objects are separable.
    """

    reference = np.asarray(reference_box_xyxy, dtype=np.float64)
    current = np.asarray(current_box_xyxy, dtype=np.float64)
    if reference.shape != (4,) or current.shape != (4,):
        raise ValueError("bounding boxes must contain four coordinates")
    reference_size = reference[2:] - reference[:2]
    current_size = current[2:] - current[:2]
    if np.any(reference_size <= 0.0) or np.any(current_size <= 0.0):
        raise ValueError("bounding boxes must have positive width and height")
    reliability = float(np.clip(observation_reliability, 0.0, 1.0))
    prior = float(np.clip(moving_prior, 1e-6, 1.0 - 1e-6))
    reference_center = 0.5 * (reference[:2] + reference[2:])
    current_center = 0.5 * (current[:2] + current[2:])
    reference_diagonal = max(float(np.linalg.norm(reference_size)), 1e-6)
    center_delta = (current_center - reference_center) / reference_diagonal
    scale_delta = np.log(current_size / reference_size)
    feature = np.concatenate((center_delta, scale_delta))

    # Normalized center and log-scale noise grows continuously as foreground
    # reliability falls. Both hypotheses become less decisive under occlusion.
    observation_std = np.asarray((
        0.02 + 0.25 * (1.0 - reliability),
        0.02 + 0.25 * (1.0 - reliability),
        0.04 + 0.40 * (1.0 - reliability),
        0.04 + 0.40 * (1.0 - reliability),
    ))
    static_std = np.asarray((0.03, 0.03, 0.08, 0.08))
    moving_std = np.asarray((0.25, 0.25, 0.45, 0.45))

    def log_likelihood(model_std: np.ndarray) -> float:
        variance = model_std ** 2 + observation_std ** 2
        return float(-0.5 * np.sum(feature ** 2 / variance + np.log(2.0 * np.pi * variance)))

    moving_logit = np.log(prior) + log_likelihood(moving_std)
    static_logit = np.log1p(-prior) + log_likelihood(static_std)
    normalizer = max(moving_logit, static_logit)
    moving_mass = np.exp(moving_logit - normalizer)
    static_mass = np.exp(static_logit - normalizer)
    probability = float(moving_mass / (moving_mass + static_mass))
    return BboxMotionDiagnostics(
        center_displacement_ratio=float(np.linalg.norm(center_delta)),
        scale_change=float(np.linalg.norm(scale_delta)),
        motion_probability=probability,
    )


def update_reliable_bbox_reference(
    reference_box_xyxy: tuple[float, float, float, float],
    current_box_xyxy: tuple[float, float, float, float],
    *,
    observation_reliability: float,
    maximum_update_rate: float = 0.20,
) -> tuple[tuple[float, float, float, float], float]:
    """Update a diagnostic box reference continuously, without a clear gate."""

    if not 0.0 < maximum_update_rate <= 1.0:
        raise ValueError("maximum bbox reference update rate must be in (0, 1]")
    reference = np.asarray(reference_box_xyxy, dtype=np.float64)
    current = np.asarray(current_box_xyxy, dtype=np.float64)
    if reference.shape != (4,) or current.shape != (4,):
        raise ValueError("bounding boxes must contain four coordinates")
    rate = float(maximum_update_rate * np.clip(observation_reliability, 0.0, 1.0))
    updated = (1.0 - rate) * reference + rate * current
    return tuple(float(value) for value in updated), rate


def motion_consistency_probability(
    *,
    bbox_motion_probability: float,
    displacement_3d_m: float,
    stationary_scale_m: float = 0.03,
) -> float:
    """Report whether a 3-D displacement agrees with 2-D motion evidence."""

    if stationary_scale_m <= 0.0:
        raise ValueError("stationary displacement scale must be positive")
    moving = float(np.clip(bbox_motion_probability, 0.0, 1.0))
    displacement = max(0.0, float(displacement_3d_m))
    stationary_likelihood = float(np.exp(
        -0.5 * (displacement / stationary_scale_m) ** 2
    ))
    return float(moving + (1.0 - moving) * stationary_likelihood)


def apply_motion_consistency_weight(
    measurement_weight: float,
    motion_consistency: float | None,
) -> float:
    """Reduce a geometry update only when 2-D and 3-D motion disagree.

    A missing consistency value means that no temporal comparison is
    available yet, so the original measurement weight is preserved.
    """

    weight = float(np.clip(measurement_weight, 0.0, 1.0))
    if motion_consistency is None:
        return weight
    return float(weight * np.clip(motion_consistency, 0.0, 1.0))


def direct_track_motion_evidence(
    *,
    detector_score: float,
    tracking_score: float,
    dino_similarity: float | None,
    temporal_2d_overlap: float | None,
    position_displacement_m: float | None,
    displacement_scale_m: float = 0.05,
) -> float:
    """Score a real direct-track move from identity continuity and 3-D shift.

    Temporal raw-mask/box overlap says that the current observation is still
    the same 2-D object; it must not be inverted into a "no motion" score.
    Actual motion comes from the valid-depth 3-D displacement from the prior
    pose. A low/negative DINO cosine carries no positive identity evidence,
    so an arm-shaped false continuation cannot override foreground occlusion.
    """

    if displacement_scale_m <= 0.0:
        raise ValueError("displacement scale must be positive")
    detection = float(np.clip(detector_score, 0.0, 1.0))
    tracking = float(np.clip(tracking_score, 0.0, 1.0))
    appearance = 0.0 if dino_similarity is None else float(np.clip(dino_similarity, 0.0, 1.0))
    temporal = 0.0 if temporal_2d_overlap is None else float(np.clip(temporal_2d_overlap, 0.0, 1.0))
    displacement = 0.0 if position_displacement_m is None else max(0.0, float(position_displacement_m))
    identity_continuity = max(appearance, temporal)
    displacement_evidence = 1.0 - np.exp(
        -0.5 * (displacement / float(displacement_scale_m)) ** 2
    )
    return float(detection * tracking * identity_continuity * displacement_evidence)


def fast_relocalization_weight(
    *,
    detector_score: float,
    depth_quality: float,
    effective_direct_motion: float,
    is_receptacle: bool,
    response_gain: float = 1.0,
) -> float:
    """Return a bounded fast pose weight from continuous motion evidence.

    Foreground reliability is already part of ``effective_direct_motion``.
    Applying another binary occlusion gate here made pose recovery stop until
    an arbitrary overlap boundary was crossed. Receptacles remain excluded
    because their pose needs the separate protected-shell policy.
    """

    if response_gain <= 0.0:
        raise ValueError("response_gain must be positive")
    depth = float(np.clip(depth_quality, 0.0, 1.0))
    direct = float(np.clip(effective_direct_motion, 0.0, 1.0))
    if is_receptacle:
        return 0.0
    base_weight = float(
        np.clip(detector_score, 0.0, 1.0)
        * depth
        * min(0.85, 2.0 * direct)
    )
    return float(np.clip(float(response_gain) * base_weight, 0.0, 1.0))


def pose_and_shape_measurement_weights(
    *,
    detector_score: float,
    depth_quality: float,
    reliable_observation: float,
    surface_support: float,
    direct_motion: float,
    responsibility_support: float,
    has_pose_measurement: bool,
    has_shape_measurement: bool,
) -> tuple[float, float, float]:
    """Separate rigid pose recovery from conservative voxel integration.

    Foreground reliability contributes once to pose correction. Shape fusion
    deliberately receives it a second time, so a partially occluded object can
    move its retained submap without integrating foreground-contaminated depth.
    """

    detector = float(np.clip(detector_score, 0.0, 1.0))
    depth = float(np.clip(depth_quality, 0.0, 1.0))
    reliable = float(np.clip(reliable_observation, 0.0, 1.0))
    surface = float(np.clip(surface_support, 0.0, 1.0))
    motion = float(np.clip(direct_motion, 0.0, 1.0))
    responsibility = float(np.clip(responsibility_support, 0.0, 1.0))
    geometry_support = 1.0 - (1.0 - surface) * (1.0 - motion)
    pose_weight = float(np.clip(
        detector * depth * geometry_support * reliable
        * float(has_pose_measurement),
        0.0,
        1.0,
    ))
    shape_weight = float(np.clip(
        pose_weight * reliable * responsibility
        * float(has_shape_measurement),
        0.0,
        1.0,
    ))
    return pose_weight, shape_weight, float(geometry_support)
