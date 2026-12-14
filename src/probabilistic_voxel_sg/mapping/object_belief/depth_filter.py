"""Object-depth likelihood ratio, recursive belief and removal decision.

This module does not update geometry or inspect voxel occupancy beliefs.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np

from .depth_likelihood import ObjectDepthBeliefConfig
from .depth_observation import ObjectDepthObservation, measure_object_depth


@dataclass(frozen=True)
class ObjectDepthEvidence(ObjectDepthObservation):
    log_likelihood_persisted: float | None
    log_likelihood_removed: float | None
    log_odds_evidence: float


def evaluate_object_depth(snapshot: Any, frame: Any, *, T_world_object: np.ndarray,
                          exclusion_mask: np.ndarray | None,
                          config: ObjectDepthBeliefConfig) -> ObjectDepthEvidence:
    observation = measure_object_depth(
        snapshot, frame, T_world_object=T_world_object,
        exclusion_mask=exclusion_mask, config=config,
    )
    log_pr = log_rm = None
    evidence = 0.0
    if observation.gate_reason == "updated":
        log_pr, log_rm = config.log_likelihoods(
            observation.residual_median_m, observation.object_id, str(snapshot.label),
        )
        evidence = log_pr - log_rm
    return ObjectDepthEvidence(**observation.to_dict(), log_likelihood_persisted=log_pr,
                               log_likelihood_removed=log_rm, log_odds_evidence=evidence)


def update_object_log_odds(prior: float, evidence: float, *, maximum_absolute: float) -> float:
    """L_t = clip(L_(t-1) + log p(depth|pr) - log p(depth|rm))."""
    if not all(math.isfinite(value) for value in (prior, evidence, maximum_absolute)):
        raise ValueError("object log-odds and evidence must be finite")
    if maximum_absolute <= 0:
        raise ValueError("maximum absolute log-odds must be positive")
    return float(np.clip(prior + evidence, -maximum_absolute, maximum_absolute))


def should_remove_object(log_odds: float, evidence: float, *, deletion_log_odds: float) -> bool:
    """Remove only when fresh negative evidence crosses the object threshold."""
    return evidence < 0.0 and log_odds < deletion_log_odds
