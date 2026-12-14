"""Persistent probability state carried by one global-map surface voxel."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def probability_to_log_odds(probability: float) -> float:
    """Convert a strict Bernoulli probability into finite log-odds."""

    value = float(probability)
    if not np.isfinite(value) or not 0.0 < value < 1.0:
        raise ValueError("probability must be finite and in (0, 1)")
    return float(np.log(value) - np.log1p(-value))


def _unknown_log_probability() -> np.ndarray:
    return np.asarray([0.0], dtype=np.float64)


@dataclass(frozen=True)
class SemanticBelief:
    """Normalized categorical belief represented in the log domain."""

    labels: tuple[str, ...] = ("unknown",)
    log_probabilities: np.ndarray = field(default_factory=_unknown_log_probability)

    def __post_init__(self) -> None:
        labels = tuple(str(label).strip() for label in self.labels)
        log_probabilities = np.array(
            self.log_probabilities, dtype=np.float64, copy=True
        )
        if not labels or any(not label for label in labels):
            raise ValueError("semantic labels must be non-empty")
        if len(set(labels)) != len(labels):
            raise ValueError("semantic labels must be unique")
        if log_probabilities.shape != (len(labels),):
            raise ValueError("log_probabilities must contain one value per label")
        if np.isnan(log_probabilities).any() or np.isposinf(log_probabilities).any():
            raise ValueError("log_probabilities must not contain NaN or positive infinity")
        if not np.isfinite(log_probabilities).any():
            raise ValueError("at least one semantic label must have finite probability")

        maximum = float(np.max(log_probabilities))
        log_normalizer = maximum + float(
            np.log(np.exp(log_probabilities - maximum).sum())
        )
        log_probabilities -= log_normalizer
        log_probabilities.setflags(write=False)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "log_probabilities", log_probabilities)

    @classmethod
    def from_probabilities(
        cls,
        probabilities: dict[str, float],
    ) -> "SemanticBelief":
        """Build a belief from non-negative, not-necessarily-normalized weights."""

        if not probabilities:
            raise ValueError("probabilities must contain at least one semantic label")
        labels = tuple(probabilities)
        weights = np.asarray(tuple(probabilities.values()), dtype=np.float64)
        if not np.isfinite(weights).all() or (weights < 0.0).any():
            raise ValueError("semantic probabilities must be finite and non-negative")
        if not (weights > 0.0).any():
            raise ValueError("at least one semantic probability must be positive")
        with np.errstate(divide="ignore"):
            return cls(labels=labels, log_probabilities=np.log(weights))

    @property
    def probabilities(self) -> np.ndarray:
        return np.exp(self.log_probabilities)

    def probability(self, label: str) -> float:
        try:
            index = self.labels.index(label)
        except ValueError:
            return 0.0
        return float(np.exp(self.log_probabilities[index]))


@dataclass(frozen=True)
class VoxelBeliefState:
    """Geometry and semantics kept separate for one persistent voxel."""

    occupancy_log_odds: float = 0.0
    semantics: SemanticBelief = field(default_factory=SemanticBelief)
    observation_count: int = 0
    last_observed_frame: Optional[str] = None

    def __post_init__(self) -> None:
        log_odds = float(self.occupancy_log_odds)
        observation_count = int(self.observation_count)
        if not np.isfinite(log_odds):
            raise ValueError("occupancy_log_odds must be finite")
        if observation_count < 0 or observation_count != self.observation_count:
            raise ValueError("observation_count must be a non-negative integer")
        if self.last_observed_frame is not None and not str(
            self.last_observed_frame
        ).strip():
            raise ValueError("last_observed_frame must be non-empty when provided")
        object.__setattr__(self, "occupancy_log_odds", log_odds)
        object.__setattr__(self, "observation_count", observation_count)

    @property
    def occupancy_probability(self) -> float:
        if self.occupancy_log_odds >= 0.0:
            decay = np.exp(-self.occupancy_log_odds)
            return float(1.0 / (1.0 + decay))
        growth = np.exp(self.occupancy_log_odds)
        return float(growth / (1.0 + growth))


def update_semantic_belief(
    prior: SemanticBelief,
    observed_label: str,
    detector_confidence: float,
    *,
    tempering: float = 0.25,
    observation_weight: float = 1.0,
    new_label_prior: float = 0.5,
    likelihood_floor: float = 1e-6,
) -> SemanticBelief:
    """Apply one tempered categorical Bayes update from a detector result.

    Until a measured detector confusion matrix is available, confidence is used
    as the observed-label likelihood and the remaining mass is shared between
    all other labels.
    """

    label = str(observed_label).strip()
    confidence = float(detector_confidence)
    tempering = float(tempering)
    observation_weight = float(observation_weight)
    new_label_prior = float(new_label_prior)
    likelihood_floor = float(likelihood_floor)
    if not label:
        raise ValueError("observed_label must be non-empty")
    if not np.isfinite(confidence) or not 0.0 <= confidence <= 1.0:
        raise ValueError("detector_confidence must be between zero and one")
    if not np.isfinite(tempering) or not 0.0 < tempering <= 1.0:
        raise ValueError("tempering must be in (0, 1]")
    if not np.isfinite(observation_weight) or not 0.0 <= observation_weight <= 1.0:
        raise ValueError("observation_weight must be between zero and one")
    if not np.isfinite(new_label_prior) or not 0.0 < new_label_prior < 1.0:
        raise ValueError("new_label_prior must be in (0, 1)")
    if not np.isfinite(likelihood_floor) or not 0.0 < likelihood_floor < 0.5:
        raise ValueError("likelihood_floor must be in (0, 0.5)")
    if observation_weight == 0.0:
        return prior

    labels = prior.labels
    prior_probabilities = prior.probabilities
    if label not in labels:
        labels = labels + (label,)
        prior_probabilities = np.concatenate(
            (prior_probabilities * (1.0 - new_label_prior), [new_label_prior])
        )

    label_count = len(labels)
    if label_count == 1:
        return SemanticBelief(labels=labels, log_probabilities=np.asarray([0.0]))

    matched_likelihood = np.clip(
        confidence, likelihood_floor, 1.0 - likelihood_floor
    )
    other_likelihood = max(
        (1.0 - matched_likelihood) / (label_count - 1), likelihood_floor
    )
    likelihoods = np.full(label_count, other_likelihood, dtype=np.float64)
    likelihoods[labels.index(label)] = matched_likelihood
    update_strength = tempering * observation_weight
    with np.errstate(divide="ignore"):
        posterior_logs = np.log(prior_probabilities) + update_strength * np.log(
            likelihoods
        )
    return SemanticBelief(labels=labels, log_probabilities=posterior_logs)
