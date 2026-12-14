"""Exclusive per-frame mask ownership for overlapping tracked objects."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..geometry.masks import dilate_foreground_mask
from .occupancy import depth_observation_probabilities


@dataclass(frozen=True)
class MaskOwnershipResult:
    masks_by_object_id: dict[str, np.ndarray]
    responsibilities_by_object_id: dict[str, np.ndarray]
    overlap_pixels: int
    assigned_pixels: int
    unassigned_pixels: int
    ambiguous_object_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class ReceptacleMaskResult:
    """Container/support masks after excluding currently observed contents."""

    masks_by_key: dict[str, np.ndarray]
    foreground_excluded_pixels_by_key: dict[str, int]
    foreign_masks_by_key: dict[str, np.ndarray]
    dilated_foreground_masks_by_key: dict[str, np.ndarray]


def exclude_receptacle_foreground_masks(
    masks_by_key: dict[str, np.ndarray],
    receptacle_role_by_key: dict[str, str],
    *,
    foreground_margin_px: int = 0,
) -> ReceptacleMaskResult:
    """Keep contents out of every support/container geometry update.

    The input masks remain the fresh detector/segmenter output.  A receptacle
    only uses its base surface in this frame: every other current object mask,
    plus an optional small boundary margin, is excluded before its local map
    is updated. This prevents a wide tray or basket mask from acquiring an
    item placed on or inside it, even before a clean 3-D template exists.
    """

    keys = tuple(masks_by_key)
    if not keys:
        return ReceptacleMaskResult({}, {}, {}, {})
    if int(foreground_margin_px) < 0:
        raise ValueError("foreground margin must be non-negative")
    masks = {key: np.asarray(mask, dtype=bool) for key, mask in masks_by_key.items()}
    shape = next(iter(masks.values())).shape
    if any(mask.shape != shape for mask in masks.values()):
        raise ValueError("all receptacle masks must have the same shape")
    output = {key: mask.copy() for key, mask in masks.items()}
    excluded: dict[str, int] = {key: 0 for key in keys}
    foreign_by_key = {key: np.zeros(shape, dtype=bool) for key in keys}
    dilated_by_key = {key: np.zeros(shape, dtype=bool) for key in keys}
    for key in keys:
        if receptacle_role_by_key.get(key, "none") == "none":
            continue
        foreign_masks = [masks[other] for other in keys if other != key]
        if not foreign_masks:
            continue
        foreground = np.logical_or.reduce(foreign_masks)
        dilated_foreground = dilate_foreground_mask(foreground, foreground_margin_px)
        foreign_by_key[key] = foreground
        dilated_by_key[key] = dilated_foreground
        excluded[key] = int(np.count_nonzero(masks[key] & dilated_foreground))
        output[key] = masks[key] & ~dilated_foreground
    return ReceptacleMaskResult(output, excluded, foreign_by_key, dilated_by_key)


def resolve_mask_ownership(
    masks_by_object_id: dict[str, np.ndarray],
    expected_depth_by_object_id: dict[str, np.ndarray],
    observed_depth_m: np.ndarray,
    *,
    depth_standard_deviation_m: float,
    receptacle_role_by_object_id: dict[str, str] | None = None,
    motion_evidence_by_object_id: dict[str, float] | None = None,
) -> MaskOwnershipResult:
    """Give every overlapping image pixel to at most one saved object.

    A normal movable object (role ``none``) has priority over a support or
    container at shared pixels. Equal-priority objects receive continuous
    responsibilities proportional to ``P(same surface) * (1 + motion)``.
    The legacy exclusive masks are retained only for diagnostics; live shape
    fusion uses the responsibilities and never cuts an object's 2-D mask.
    """
    object_ids = tuple(sorted(masks_by_object_id))
    if not object_ids:
        return MaskOwnershipResult({}, {}, 0, 0, 0)
    depth = np.asarray(observed_depth_m, dtype=np.float32)
    if depth.ndim != 2:
        raise ValueError("observed depth must be HxW")
    masks = []
    predictions = []
    for object_id in object_ids:
        mask = np.asarray(masks_by_object_id[object_id], dtype=bool)
        prediction = np.asarray(expected_depth_by_object_id.get(object_id), dtype=np.float32)
        if mask.shape != depth.shape or prediction.shape != depth.shape:
            raise ValueError("ownership masks and expected depths must match observed depth")
        masks.append(mask)
        predictions.append(prediction)
    stacked_masks = np.stack(masks, axis=0)
    coverage = np.sum(stacked_masks, axis=0)
    overlap = coverage > 1
    resolved = [mask.copy() for mask in masks]
    responsibilities = [mask.astype(np.float32) for mask in masks]
    if not np.any(overlap):
        return MaskOwnershipResult(
            dict(zip(object_ids, resolved)),
            dict(zip(object_ids, responsibilities)), 0, 0, 0
        )
    roles = receptacle_role_by_object_id or {}
    movable = np.asarray([
        roles.get(object_id, "none") == "none" for object_id in object_ids
    ], dtype=bool)
    movable_coverage = np.sum(stacked_masks[movable], axis=0) if np.any(movable) else np.zeros_like(coverage)
    # A bowl/vegetable is the visible foreground when it overlaps a tray,
    # basket, fridge surface, or other non-movable support.  Do not require a
    # previous 3-D template for this semantic role decision.
    role_winner = np.argmax(np.where(stacked_masks & movable[:, None, None], 1, 0), axis=0)
    unique_movable = overlap & (movable_coverage == 1)

    predicted = np.stack(predictions, axis=0)
    residual = predicted - depth[None, :, :]
    probabilities = depth_observation_probabilities(
        residual, depth_standard_deviation_m
    )
    scores = probabilities.surface
    motion = motion_evidence_by_object_id or {}
    motion_likelihood = np.asarray([
        1.0 + float(np.clip(motion.get(object_id, 0.0), 0.0, 1.0))
        for object_id in object_ids
    ], dtype=np.float32)
    valid = probabilities.valid & stacked_masks
    # When a normal movable object is present, supports/containers do not get
    # to claim its foreground pixels through a stale depth prediction.
    valid[:, movable_coverage > 0] &= movable[:, None]
    scores = np.where(valid, scores * motion_likelihood[:, None, None], -np.inf)
    winner = np.argmax(scores, axis=0)
    depth_winner = np.argmax(scores, axis=0)
    has_depth_winner = np.isfinite(np.max(scores, axis=0)) & overlap
    winner = np.where(unique_movable, role_winner, depth_winner)
    has_winner = unique_movable | has_depth_winner
    for index, mask in enumerate(resolved):
        mask[overlap] = has_winner[overlap] & (winner[overlap] == index)
        responsibilities[index][overlap] = 0.0
    # A configured movable object visibly in front of a support/container has
    # full responsibility. Equal-role candidates split evidence continuously
    # instead of losing their complete mask to a hard winner.
    for index in range(len(object_ids)):
        responsibilities[index][unique_movable] = (
            role_winner[unique_movable] == index
        ).astype(np.float32)
    equal_role_overlap = overlap & ~unique_movable
    finite_scores = np.where(np.isfinite(scores), scores, 0.0)
    score_sum = np.sum(finite_scores, axis=0)
    has_soft_support = equal_role_overlap & (score_sum > 0.0)
    for index in range(len(object_ids)):
        values = np.zeros_like(score_sum, dtype=np.float32)
        values[has_soft_support] = (
            finite_scores[index, has_soft_support]
            / score_sum[has_soft_support]
        )
        responsibilities[index][equal_role_overlap] = values[equal_role_overlap]
    ambiguous = tuple(
        object_id for index, object_id in enumerate(object_ids)
        if np.any(masks[index] & overlap)
        and not np.any(resolved[index])
    )
    return MaskOwnershipResult(
        dict(zip(object_ids, resolved)),
        dict(zip(object_ids, responsibilities)),
        overlap_pixels=int(np.count_nonzero(overlap)),
        assigned_pixels=int(np.count_nonzero(has_winner)),
        unassigned_pixels=int(np.count_nonzero(overlap & ~has_winner)),
        ambiguous_object_ids=ambiguous,
    )
