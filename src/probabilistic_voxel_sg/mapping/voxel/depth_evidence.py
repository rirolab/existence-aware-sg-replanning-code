"""Depth-residual classification and gradual occupancy belief updates."""

from __future__ import annotations

from dataclasses import replace
from enum import Enum

import numpy as np

from .belief import VoxelBeliefState


class DepthObservationState(str, Enum):
    OBSERVABLE = "observable"
    UNOBSERVABLE = "unobservable"
    DISAPPEARED = "disappeared"


def classify_depth_residual(
    depth_residual_m: float,
    noise_threshold_m: float,
) -> DepthObservationState:
    """Classify d_projected - d_sensor using the paper's sign convention."""

    residual = float(depth_residual_m)
    threshold = float(noise_threshold_m)
    if not np.isfinite(residual):
        raise ValueError("depth_residual_m must be finite")
    if not np.isfinite(threshold) or threshold <= 0.0:
        raise ValueError("noise_threshold_m must be positive and finite")
    if abs(residual) <= threshold:
        return DepthObservationState.OBSERVABLE
    if residual > threshold:
        return DepthObservationState.UNOBSERVABLE
    return DepthObservationState.DISAPPEARED


def update_occupancy_belief(
    prior: VoxelBeliefState,
    observation: DepthObservationState,
    *,
    frame_id: str,
    observable_increment: float = 0.85,
    disappeared_decrement: float = 0.85,
    minimum_log_odds: float = -10.0,
    maximum_log_odds: float = 10.0,
) -> VoxelBeliefState:
    """Update occupancy while preserving semantic belief unchanged."""

    try:
        observation = DepthObservationState(observation)
    except ValueError as error:
        raise ValueError("observation must be a valid depth observation state") from error
    frame_id = str(frame_id).strip()
    observable_increment = float(observable_increment)
    disappeared_decrement = float(disappeared_decrement)
    minimum_log_odds = float(minimum_log_odds)
    maximum_log_odds = float(maximum_log_odds)
    if not frame_id:
        raise ValueError("frame_id must be non-empty")
    if not np.isfinite(observable_increment) or observable_increment <= 0.0:
        raise ValueError("observable_increment must be positive and finite")
    if not np.isfinite(disappeared_decrement) or disappeared_decrement <= 0.0:
        raise ValueError("disappeared_decrement must be positive and finite")
    if (
        not np.isfinite(minimum_log_odds)
        or not np.isfinite(maximum_log_odds)
        or minimum_log_odds >= maximum_log_odds
    ):
        raise ValueError("log-odds bounds must be finite and increasing")

    if observation is DepthObservationState.UNOBSERVABLE:
        return prior
    if observation is DepthObservationState.OBSERVABLE:
        log_odds = prior.occupancy_log_odds + observable_increment
        return replace(
            prior,
            occupancy_log_odds=float(
                np.clip(log_odds, minimum_log_odds, maximum_log_odds)
            ),
            observation_count=prior.observation_count + 1,
            last_observed_frame=frame_id,
        )

    log_odds = prior.occupancy_log_odds - disappeared_decrement
    return replace(
        prior,
        occupancy_log_odds=float(
            np.clip(log_odds, minimum_log_odds, maximum_log_odds)
        ),
    )
