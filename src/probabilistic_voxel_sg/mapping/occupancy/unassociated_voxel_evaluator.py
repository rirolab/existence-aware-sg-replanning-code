"""Read-only residual states for old voxels without an association."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

import numpy as np

from probabilistic_voxel_sg.core import RGBDFrame

from .depth_residual import (
    depth_observation_probabilities,
    frontmost_reference_indices,
    project_old_map_to_depth,
)
from .z_likelihood_lookup import ZLikelihoodLookup
from .gaussian_uniform_likelihood import GaussianUniformLikelihood

ResidualLikelihood = ZLikelihoodLookup | GaussianUniformLikelihood


class UnassociatedVoxelState(str, Enum):
    """One old voxel's current observation state.

    ``HEAD_EXCLUDED`` and ``SENSOR_INVALID`` are not observations.  A closer
    valid depth is ``OCCLUDED`` rather than absence, so it supplies no future
    deletion evidence.  Only ``EXISTS`` and ``ABSENT`` are eligible for a
    future inverse-sensor update.
    """

    HEAD_EXCLUDED = "head_excluded"
    SENSOR_INVALID = "sensor_invalid"
    OCCLUDED = "occluded"
    EXISTS = "exists"
    ABSENT = "absent"
    OUT_OF_VIEW = "out_of_view"


@dataclass(frozen=True)
class UnassociatedVoxelEvaluation:
    """Read-only current-frame states for front-most old object voxels."""

    object_id: str
    label: str
    stored_voxel_count: int
    in_view_voxel_count: int
    self_occluded_voxel_count: int
    voxel_indices_object: np.ndarray
    pixels_uv: np.ndarray
    residual_m: np.ndarray
    color_residual: np.ndarray
    states: tuple[UnassociatedVoxelState, ...]
    g_log_odds: np.ndarray
    lookup_enabled: bool

    def __post_init__(self) -> None:
        indices = np.array(self.voxel_indices_object, dtype=np.int64, copy=True)
        pixels = np.array(self.pixels_uv, dtype=np.int32, copy=True)
        residual = np.array(self.residual_m, dtype=np.float32, copy=True)
        color_residual = np.array(self.color_residual, dtype=np.float32, copy=True)
        evidence = np.array(self.g_log_odds, dtype=np.float32, copy=True)
        count = len(self.states)
        if indices.shape != (count, 3) or pixels.shape != (count, 2):
            raise ValueError("voxel states must align with voxel indices and pixels")
        if residual.shape != (count,):
            raise ValueError("voxel states must align with residuals")
        if color_residual.shape != (count,):
            raise ValueError("voxel states must align with color residuals")
        if evidence.shape != (count,):
            raise ValueError("voxel states must align with g_log_odds")
        if self.stored_voxel_count < 0 or self.in_view_voxel_count < 0:
            raise ValueError("voxel counts must be non-negative")
        if self.self_occluded_voxel_count < 0:
            raise ValueError("self-occluded voxel count must be non-negative")
        for values in (indices, pixels, residual, color_residual, evidence):
            values.setflags(write=False)
        object.__setattr__(self, "voxel_indices_object", indices)
        object.__setattr__(self, "pixels_uv", pixels)
        object.__setattr__(self, "residual_m", residual)
        object.__setattr__(self, "color_residual", color_residual)
        object.__setattr__(self, "g_log_odds", evidence)
        object.__setattr__(self, "states", tuple(self.states))

    @property
    def frontmost_voxel_count(self) -> int:
        return len(self.states)

    @property
    def out_of_view_voxel_count(self) -> int:
        return self.stored_voxel_count - self.in_view_voxel_count

    @property
    def evidence_eligible_voxel_count(self) -> int:
        return int(np.count_nonzero(self.evidence_eligible_mask))

    @property
    def evidence_eligible_mask(self) -> np.ndarray:
        return np.asarray([
            state in (UnassociatedVoxelState.EXISTS, UnassociatedVoxelState.ABSENT)
            for state in self.states
        ], dtype=bool)

    @property
    def g_evaluated_voxel_count(self) -> int:
        return self.evidence_eligible_voxel_count if self.lookup_enabled else 0

    def state_count(self, state: UnassociatedVoxelState) -> int:
        if state is UnassociatedVoxelState.OUT_OF_VIEW:
            return self.out_of_view_voxel_count
        return sum(item is state for item in self.states)

    def to_dict(self) -> dict[str, object]:
        return {
            "stored_voxel_count": self.stored_voxel_count,
            "in_view_voxel_count": self.in_view_voxel_count,
            "self_occluded_voxel_count": self.self_occluded_voxel_count,
            "frontmost_voxel_count": self.frontmost_voxel_count,
            "out_of_view_voxel_count": self.out_of_view_voxel_count,
            "head_excluded_voxel_count": self.state_count(
                UnassociatedVoxelState.HEAD_EXCLUDED
            ),
            "sensor_invalid_voxel_count": self.state_count(
                UnassociatedVoxelState.SENSOR_INVALID
            ),
            "occluded_voxel_count": self.state_count(
                UnassociatedVoxelState.OCCLUDED
            ),
            "exists_voxel_count": self.state_count(UnassociatedVoxelState.EXISTS),
            "absent_voxel_count": self.state_count(UnassociatedVoxelState.ABSENT),
            "evidence_eligible_voxel_count": self.evidence_eligible_voxel_count,
            "g_lookup_enabled": bool(self.lookup_enabled),
            "g_evaluated_voxel_count": self.g_evaluated_voxel_count,
            "g_sum": (
                None if not self.lookup_enabled else float(np.sum(self.g_log_odds))
            ),
            "g_mean": (
                None
                if not self.g_evaluated_voxel_count
                else float(np.mean(self.g_log_odds[self.evidence_eligible_mask]))
            ),
        }


def evaluate_unassociated_old_voxels(
    snapshot: Any,
    frame: RGBDFrame,
    *,
    T_world_object: np.ndarray,
    head_exclusion_mask: np.ndarray | None,
    lookup: ResidualLikelihood | None = None,
    depth_standard_deviation_m: float = 0.03,
) -> UnassociatedVoxelEvaluation:
    """Classify front-most old voxels without changing any belief state."""

    if depth_standard_deviation_m <= 0.0:
        raise ValueError("depth_standard_deviation_m must be positive")
    if head_exclusion_mask is None:
        head_mask = np.zeros(frame.depth_m.shape, dtype=bool)
    else:
        head_mask = np.asarray(head_exclusion_mask, dtype=bool)
        if head_mask.shape != frame.depth_m.shape:
            raise ValueError("head_exclusion_mask must match frame depth")

    points_world = snapshot.reference_points_world(T_world_object)
    stored_count = int(len(points_world))
    if not stored_count:
        return _empty_evaluation(snapshot, lookup_enabled=lookup is not None)
    projection = project_old_map_to_depth(
        points_world,
        frame.depth_m,
        frame.intrinsics,
        frame.pose,
        # The residual likelihood is fitted using the RGB-D value at the
        # representative voxel's projected pixel.  Do not mix neighbouring
        # surfaces into this measurement with the generic 3x3 depth median.
        patch_radius_px=0,
    )
    in_view = projection.pixels_uv[:, 0] >= 0
    in_view_indices = np.flatnonzero(in_view)
    frontmost_local = frontmost_reference_indices(
        projection.pixels_uv[in_view], projection.projected_depth_m[in_view]
    )
    selected_indices = in_view_indices[frontmost_local]
    self_occluded = int(len(in_view_indices) - len(selected_indices))
    if not len(selected_indices):
        return UnassociatedVoxelEvaluation(
            object_id=str(snapshot.object_id),
            label=str(snapshot.label),
            stored_voxel_count=stored_count,
            in_view_voxel_count=int(len(in_view_indices)),
            self_occluded_voxel_count=self_occluded,
            voxel_indices_object=np.empty((0, 3), dtype=np.int64),
            pixels_uv=np.empty((0, 2), dtype=np.int32),
            residual_m=np.empty(0, dtype=np.float32),
            color_residual=np.empty(0, dtype=np.float32),
            states=(),
            g_log_odds=np.empty(0, dtype=np.float32),
            lookup_enabled=lookup is not None,
        )

    pixels = projection.pixels_uv[selected_indices]
    residual = projection.residual_m[selected_indices]
    probabilities = depth_observation_probabilities(
        residual, depth_standard_deviation_m
    )
    states = []
    for row, (u, v) in enumerate(pixels):
        if head_mask[v, u]:
            states.append(UnassociatedVoxelState.HEAD_EXCLUDED)
        elif not probabilities.valid[row]:
            states.append(UnassociatedVoxelState.SENSOR_INVALID)
        elif lookup is not None and residual[row] >= lookup.occlusion_threshold_m:
            states.append(UnassociatedVoxelState.OCCLUDED)
        elif lookup is None and probabilities.occluded[row] >= max(
            probabilities.surface[row], probabilities.empty[row]
        ):
            states.append(UnassociatedVoxelState.OCCLUDED)
        elif probabilities.surface[row] >= probabilities.empty[row]:
            states.append(UnassociatedVoxelState.EXISTS)
        else:
            states.append(UnassociatedVoxelState.ABSENT)
    eligible = np.asarray([
        state in (UnassociatedVoxelState.EXISTS, UnassociatedVoxelState.ABSENT)
        for state in states
    ], dtype=bool)
    reference_rgb = np.asarray(
        snapshot.reference_colors_rgb[selected_indices], dtype=np.float64
    )
    current_rgb = np.asarray(
        frame.rgb[pixels[:, 1], pixels[:, 0]], dtype=np.float64
    )
    color_residual = np.linalg.norm(
        current_rgb - reference_rgb, axis=1
    )
    evidence = np.zeros(len(states), dtype=np.float32)
    if lookup is not None:
        evidence = lookup.evaluate(
            residual,
            color_residual,
            eligible,
        ).astype(np.float32)
    return UnassociatedVoxelEvaluation(
        object_id=str(snapshot.object_id),
        label=str(snapshot.label),
        stored_voxel_count=stored_count,
        in_view_voxel_count=int(len(in_view_indices)),
        self_occluded_voxel_count=self_occluded,
        voxel_indices_object=np.asarray(
            snapshot.voxel_indices_object[selected_indices], dtype=np.int64
        ),
        pixels_uv=pixels,
        residual_m=residual,
        color_residual=color_residual,
        states=tuple(states),
        g_log_odds=evidence,
        lookup_enabled=lookup is not None,
    )


def _empty_evaluation(
    snapshot: Any, *, lookup_enabled: bool
) -> UnassociatedVoxelEvaluation:
    return UnassociatedVoxelEvaluation(
        object_id=str(snapshot.object_id),
        label=str(snapshot.label),
        stored_voxel_count=0,
        in_view_voxel_count=0,
        self_occluded_voxel_count=0,
        voxel_indices_object=np.empty((0, 3), dtype=np.int64),
        pixels_uv=np.empty((0, 2), dtype=np.int32),
        residual_m=np.empty(0, dtype=np.float32),
        color_residual=np.empty(0, dtype=np.float32),
        states=(),
        g_log_odds=np.empty(0, dtype=np.float32),
        lookup_enabled=lookup_enabled,
    )




__all__ = [
    "UnassociatedVoxelEvaluation",
    "UnassociatedVoxelState",
    "evaluate_unassociated_old_voxels",
]
