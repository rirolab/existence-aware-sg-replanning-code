"""Probabilistic multi-instance registration for movable object observations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import math
from pathlib import Path
import re
from typing import Sequence

import numpy as np

from .association import AssociationMeasurement, bbox_overlap_over_smaller_box, cosine_similarity
from .registry import ObjectRegistry
from ..object_belief.depth_filter import update_object_log_odds


def _logit(probability: float) -> float:
    return math.log(probability / (1.0 - probability))


def _probability(log_odds: float) -> float:
    return 1.0 / (1.0 + math.exp(-log_odds))


@dataclass(frozen=True)
class CandidateRegistrationConfig:
    """All tunable candidate evidence, association and lifetime parameters."""

    initial_existence_probability: float = 0.50
    active_existence_probability: float = 0.85
    candidate_rejection_probability: float = 0.20
    minimum_new_object_score: float = 0.35
    # None preserves the admission boundary as the evidence neutral point.
    existence_evidence_neutral_score: float | None = None
    maximum_observation_log_likelihood_ratio: float = 1.00
    missed_observation_log_likelihood_ratio: float = -0.35
    maximum_absolute_log_odds: float = 6.00
    maximum_unseen_time_s: float = 0.75
    # None keeps legacy wall-clock expiry for older configurations.
    maximum_consecutive_candidate_misses: int | None = None
    maximum_consecutive_recovery_misses: int = 3
    # Missed frames of an unregistered candidate that carry no penalty
    # (a short detection gap of a weak but real object). 0: every miss counts.
    candidate_miss_grace_frames: int = 0
    position_similarity_std_m: float = 0.10
    minimum_appearance_similarity: float = 0.45
    minimum_association_score: float = 0.40
    minimum_2d_reassociation_overlap: float = 0.50
    position_weight: float = 0.50
    bbox_overlap_weight: float = 0.20
    appearance_weight: float = 0.30
    position_update_rate: float = 0.35
    bbox_update_rate: float = 0.35
    prototype_update_rate: float = 0.20
    initial_depth_stability_probability: float = 0.50
    require_depth_for_registration: bool = True
    depth_stability_probability: float = 0.80
    depth_stability_scale_m: float = 0.03
    maximum_depth_observation_log_likelihood_ratio: float = 1.00
    reassociation_dino_similarity_center: float = 0.65
    reassociation_dino_similarity_transition: float = 0.10

    def validate(self) -> None:
        probabilities = (
            self.initial_existence_probability,
            self.active_existence_probability,
            self.candidate_rejection_probability,
            self.minimum_new_object_score,
            self.initial_depth_stability_probability,
        )
        if any(not 0.0 < value < 1.0 for value in probabilities):
            raise ValueError("candidate probabilities must be inside (0, 1)")
        neutral = self.existence_evidence_neutral_score
        if neutral is not None and not 0.0 <= neutral <= self.minimum_new_object_score:
            raise ValueError("existence evidence neutral score must lie between zero and admission score")
        if not (
            self.candidate_rejection_probability < self.initial_existence_probability
            < self.active_existence_probability
        ):
            raise ValueError("candidate probability thresholds are not ordered")
        if self.maximum_observation_log_likelihood_ratio <= 0.0:
            raise ValueError("maximum observation evidence must be positive")
        if self.missed_observation_log_likelihood_ratio >= 0.0:
            raise ValueError("missed-observation evidence must be negative")
        if self.maximum_absolute_log_odds <= 0.0:
            raise ValueError("maximum absolute log-odds must be positive")
        if self.maximum_unseen_time_s <= 0.0:
            raise ValueError("maximum unseen time must be positive")
        for name in ("maximum_consecutive_candidate_misses", "maximum_consecutive_recovery_misses"):
            limit = getattr(self, name)
            if limit is None and name == "maximum_consecutive_candidate_misses":
                continue
            if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
                raise ValueError(f"{name} must be a positive integer")
        grace = self.candidate_miss_grace_frames
        if isinstance(grace, bool) or not isinstance(grace, int) or grace < 0:
            raise ValueError("candidate_miss_grace_frames must be a non-negative integer")
        if self.position_similarity_std_m <= 0.0:
            raise ValueError("position similarity deviation must be positive")
        if not -1.0 <= self.minimum_appearance_similarity <= 1.0:
            raise ValueError("minimum appearance similarity must be in [-1, 1]")
        if not 0.0 <= self.minimum_association_score <= 1.0:
            raise ValueError("minimum association score must be in [0, 1]")
        if not 0.0 <= self.minimum_2d_reassociation_overlap <= 1.0:
            raise ValueError("2D reassociation overlap must be in [0, 1]")
        if not 0.0 < self.depth_stability_probability < 1.0:
            raise ValueError("depth stability probability must be inside (0, 1)")
        if self.depth_stability_scale_m <= 0.0:
            raise ValueError("depth stability scale must be positive")
        if self.maximum_depth_observation_log_likelihood_ratio <= 0.0:
            raise ValueError("maximum depth evidence must be positive")
        if not -1.0 <= self.reassociation_dino_similarity_center <= 1.0:
            raise ValueError("reassociation DINO similarity center must be in [-1, 1]")
        if self.reassociation_dino_similarity_transition <= 0.0:
            raise ValueError("reassociation DINO similarity transition must be positive")
        rates = (
            self.position_update_rate,
            self.bbox_update_rate,
            self.prototype_update_rate,
        )
        if any(not 0.0 < value <= 1.0 for value in rates):
            raise ValueError("candidate update rates must be in (0, 1]")
        association_weights = (
            self.position_weight,
            self.bbox_overlap_weight,
            self.appearance_weight,
        )
        if any(value < 0.0 for value in association_weights):
            raise ValueError("candidate weights must be non-negative")
        if sum(association_weights) <= 0.0:
            raise ValueError("association weights require a positive sum")

    def to_dict(self) -> dict[str, object]:
        self.validate()
        return {
            key: (None if value is None else bool(value) if key == "require_depth_for_registration"
                  else int(value) if key in ("maximum_consecutive_candidate_misses", "maximum_consecutive_recovery_misses",
                                             "candidate_miss_grace_frames")
                  else float(value))
            for key, value in asdict(self).items()
        }

    @classmethod
    def from_dict(cls, values: dict[str, object]) -> "CandidateRegistrationConfig":
        known_fields = {field.name for field in fields(cls)}
        config = cls(**{
            key: (None if key in ("existence_evidence_neutral_score", "maximum_consecutive_candidate_misses") and value is None
                  else bool(value) if key == "require_depth_for_registration"
                  else value if key in ("maximum_consecutive_candidate_misses", "maximum_consecutive_recovery_misses",
                                        "candidate_miss_grace_frames")
                  else float(value))
            for key, value in values.items()
            if key in known_fields
        })
        config.validate()
        return config


def load_candidate_registration_config(
    path: str | Path,
) -> CandidateRegistrationConfig:
    try:
        import yaml
    except ImportError as error:
        raise ImportError("PyYAML is required to read candidate-policy YAML") from error
    payload = yaml.safe_load(Path(path).expanduser().read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("candidate-policy config must be a YAML mapping")
    if int(payload.get("schema_version", -1)) != 1:
        raise ValueError("unsupported candidate-registration config schema")
    return CandidateRegistrationConfig.from_dict(dict(payload["registration"]))


@dataclass(frozen=True)
class MovableObjectObservation:
    """One detector/tracker observation eligible for movable registration."""

    track_id: int
    label: str
    position_world_m: np.ndarray | None
    bbox_xyxy: tuple[float, float, float, float]
    detection_confidence: float
    tracking_confidence: float  # Diagnostic only; not existence evidence.
    depth_quality: float
    dino_feature: np.ndarray | None = None
    median_depth_m: float | None = None

    def __post_init__(self) -> None:
        position = self.position_world_m
        if position is not None:
            position = np.asarray(position, dtype=np.float64)
        bbox = tuple(float(value) for value in self.bbox_xyxy)
        label = str(self.label).strip()
        if int(self.track_id) < 0 or not label:
            raise ValueError("observation track ID and label are invalid")
        if position is not None and (
            position.shape != (3,) or not np.isfinite(position).all()
        ):
            raise ValueError("observation position must be a finite 3-vector")
        if (
            len(bbox) != 4
            or not np.isfinite(bbox).all()
            or bbox[2] <= bbox[0]
            or bbox[3] <= bbox[1]
        ):
            raise ValueError("observation bounding box is invalid")
        qualities = (
            self.detection_confidence,
            self.tracking_confidence,
            self.depth_quality,
        )
        if any(
            not np.isfinite(value) or not 0.0 <= value <= 1.0
            for value in qualities
        ):
            raise ValueError("observation qualities must be in [0, 1]")
        feature = self.dino_feature
        if feature is not None:
            feature = np.asarray(feature, dtype=np.float32)
            if feature.ndim != 1 or feature.size == 0 or not np.isfinite(feature).all():
                raise ValueError("DINO feature must be a finite non-empty vector")
            norm = float(np.linalg.norm(feature))
            if norm <= 0.0:
                raise ValueError("DINO feature must have a positive norm")
            feature = feature / norm
            feature.setflags(write=False)
        if position is not None:
            position = position.copy()
            position.setflags(write=False)
        median_depth = self.median_depth_m
        if median_depth is not None and (
            not np.isfinite(median_depth) or median_depth <= 0.0
        ):
            raise ValueError("median depth must be positive and finite")
        object.__setattr__(self, "track_id", int(self.track_id))
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "position_world_m", position)
        object.__setattr__(self, "bbox_xyxy", bbox)
        object.__setattr__(self, "dino_feature", feature)
        object.__setattr__(self, "median_depth_m", median_depth)


@dataclass(frozen=True)
class CandidateSnapshot:
    candidate_id: int
    label: str
    existence_probability: float
    observation_count: int
    first_frame_index: int
    last_frame_index: int
    last_track_id: int
    position_world_m: np.ndarray | None
    depth_stability_probability: float
    depth_observation_count: int


@dataclass(frozen=True)
class RegisteredMovableObject:
    candidate_id: int
    object_id: str
    label: str
    existence_log_odds: float
    frame_index: int
    track_id: int
    position_world_m: np.ndarray | None
    dino_prototype: np.ndarray | None
    memory_bbox_xyxy: tuple[float, float, float, float] | None = None
    retired: bool = False

    @property
    def existence_probability(self) -> float:
        return _probability(self.existence_log_odds)


@dataclass(frozen=True)
class ReassociationSnapshot:
    """An ID-changed observation kept away from confirmed object geometry."""

    object_id: str
    label: str
    track_id: int
    first_frame_index: int
    last_frame_index: int
    observation_count: int
    same_object_probability: float


@dataclass(frozen=True)
class ReassociationTrajectoryDiagnostic:
    """Counterfactual 2D trajectory evidence; never changes association."""

    object_id: str
    label: str
    observation_track_id: int
    history_length: int
    prediction_gap_s: float
    predicted_bbox_xyxy: tuple[float, float, float, float]
    observed_bbox_xyxy: tuple[float, float, float, float]
    center_prediction_error_ratio: float
    log_scale_prediction_error: float
    trajectory_likelihood: float
    visual_same_object_probability: float
    fused_same_object_probability: float
    dino_cosine_similarity: float | None


@dataclass(frozen=True)
class RegistrationUpdate:
    frame_index: int
    promotions: tuple[RegisteredMovableObject, ...]
    direct_matches: tuple[tuple[int, str], ...]
    confirmed_reassociations: tuple[tuple[int, str], ...]
    candidate_matches: tuple[tuple[int, int], ...]
    candidates: tuple[CandidateSnapshot, ...]
    reassociation_hypotheses: tuple[ReassociationSnapshot, ...]
    reassociation_trajectory_diagnostics: tuple[ReassociationTrajectoryDiagnostic, ...]
    rejected_candidate_ids: tuple[int, ...]
    association_measurements: tuple[AssociationMeasurement, ...]
    reactivated_object_ids: tuple[str, ...] = ()

    @property
    def geometry_matches(self) -> tuple[tuple[int, str], ...]:
        """Only matches authorised to modify a confirmed object's geometry."""

        return self.direct_matches + self.confirmed_reassociations

    @property
    def missing_evidence_hold_object_ids(self) -> frozenset[str]:
        """Objects protected by an actual observation or reassociation belief.

        This deliberately does *not* protect every object sharing a class
        label.  Another "purple bowl" elsewhere is not evidence that this
        particular purple bowl is still at its saved location.
        """

        return frozenset(
            object_id for _, object_id in self.geometry_matches
        ) | frozenset(
            item.object_id for item in self.reassociation_hypotheses
        )


@dataclass
class _IdentityEvidence:
    internal_id: int
    label: str
    log_odds: float
    first_frame_index: int
    last_frame_index: int
    last_timestamp_s: float
    last_track_id: int
    position_world_m: np.ndarray | None
    bbox_xyxy: np.ndarray
    prototype: np.ndarray | None
    depth_quality: float
    depth_values_m: list[float]
    depth_qualities: list[float]
    depth_stability_log_odds: float
    observation_count: int
    consecutive_misses: int = 0
    object_id: str | None = None
    retired: bool = False
    trajectory_previous_bbox_xyxy: np.ndarray | None = None
    trajectory_previous_timestamp_s: float | None = None
    trajectory_last_bbox_xyxy: np.ndarray | None = None
    trajectory_last_timestamp_s: float | None = None


@dataclass
class _ReassociationEvidence:
    object_id: str
    label: str
    track_id: int
    first_frame_index: int
    last_frame_index: int
    last_timestamp_s: float
    observation_count: int
    log_odds: float
    last_observation: MovableObjectObservation
    consecutive_misses: int = 0


@dataclass
class _ReactivationEvidence:
    candidate: _IdentityEvidence
    identity_log_odds: float
    last_observation: MovableObjectObservation
    consecutive_misses: int = 0


class MovableObjectCandidateRegistrar:
    """Associate observations, accumulate existence and emit persistent IDs."""

    def __init__(
        self,
        movable_labels: Sequence[str],
        *,
        registry: ObjectRegistry = ObjectRegistry(()),
        config: CandidateRegistrationConfig = CandidateRegistrationConfig(),
        freeze_registered_existence: bool = False,
    ) -> None:
        config.validate()
        labels = tuple(str(value).strip() for value in movable_labels)
        if not labels or any(not value for value in labels):
            raise ValueError("movable labels must be non-empty")
        if len(set(labels)) != len(labels):
            raise ValueError("movable labels must be unique")
        self.movable_labels = frozenset(labels)
        self.config = config
        self.freeze_registered_existence = bool(freeze_registered_existence)
        self._known_object_ids = {record.object_id for record in registry.records}
        self._candidates: dict[int, _IdentityEvidence] = {}
        self._registered: dict[str, _IdentityEvidence] = {}
        self._reassociation_hypotheses: dict[str, _ReassociationEvidence] = {}
        self._trajectory_diagnostics: tuple[ReassociationTrajectoryDiagnostic, ...] = ()
        self._memory_update_events: dict[str, MovableObjectObservation] = {}
        self._reactivations: dict[str, _ReactivationEvidence] = {}
        self._next_candidate_id = 1

    def retire_object(self, object_id: str) -> None:
        """Retain identity memory, but require fresh confirmation before reuse.

        Runtime calls this only after voxel absence crosses its active-object
        threshold. Mere missing observations or occlusion do not retire objects.
        """
        identity = self._registered[str(object_id)]
        if identity.retired:
            return
        identity.retired = True
        self._remove_reassociation_hypotheses(str(object_id))
        self._reactivations.pop(str(object_id), None)
        self._memory_update_events.pop(str(object_id), None)

    def registered_objects(self) -> tuple[RegisteredMovableObject, ...]:
        """Return the single authoritative belief for every registered object."""

        return tuple(
            self._promotion(identity, identity.last_frame_index)
            for _, identity in sorted(self._registered.items())
        )

    def registered_object(self, object_id: str) -> RegisteredMovableObject:
        """Look up one registered object's current existence belief."""

        try:
            identity = self._registered[str(object_id)]
        except KeyError as error:
            raise KeyError(f"registered movable object not found: {object_id}") from error
        return self._promotion(identity, identity.last_frame_index)

    def commit_registered_memory(
        self, object_id: str, observation: MovableObjectObservation, *,
        position_world_m: np.ndarray,
    ) -> bool:
        """Commit once for this frame's promotion or confirmed reassociation.

        Only the observation that produced the event can replace the reference.
        The live pose/shape and raw tracking information are separate state.
        """
        identity = self._registered[str(object_id)]
        position = np.asarray(position_world_m, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("memory pose must be a finite 3-vector")
        if observation.label != identity.label:
            raise ValueError("memory observation label must match registered object")
        if self._memory_update_events.get(str(object_id)) is not observation:
            return False
        identity.bbox_xyxy = np.asarray(observation.bbox_xyxy, dtype=np.float64).copy()
        if observation.dino_feature is not None:
            identity.prototype = observation.dino_feature.copy()
        identity.position_world_m = position.copy()
        identity.depth_quality = observation.depth_quality
        del self._memory_update_events[str(object_id)]
        return True

    def apply_voxel_evidence(
        self, object_id: str, *, log_odds_evidence: float
    ) -> RegisteredMovableObject:
        """Apply one already-aggregated signed old-voxel evidence value."""

        identity = self._registered[str(object_id)]
        evidence = float(log_odds_evidence)
        if not np.isfinite(evidence):
            raise ValueError("voxel log-odds evidence must be finite")
        identity.log_odds = float(np.clip(
            identity.log_odds + evidence,
            -self.config.maximum_absolute_log_odds,
            self.config.maximum_absolute_log_odds,
        ))
        return self._promotion(identity, identity.last_frame_index)

    def apply_object_depth_evidence(
        self, object_id: str, *, log_odds_evidence: float
    ) -> RegisteredMovableObject:
        """Apply one object-level likelihood ratio (depth or fused RGB-D)."""
        identity = self._registered[str(object_id)]
        identity.log_odds = update_object_log_odds(
            identity.log_odds, float(log_odds_evidence),
            maximum_absolute=self.config.maximum_absolute_log_odds,
        )
        return self._promotion(identity, identity.last_frame_index)

    def apply_depth_visibility_evidence(
        self,
        object_id: str,
        surface_probability: float,
        empty_space_probability: float,
    ) -> RegisteredMovableObject:
        """Apply the depth visibility log-likelihood ratio to one object.

        The input probabilities already include camera coverage and valid-depth
        support.  Their log ratio is the evidence itself: matching saved
        surface raises existence, while visible empty space lowers it.  A
        foreground occluder supplies neither probability, hence no update.
        """
        identity = self._registered[str(object_id)]
        surface = float(surface_probability)
        empty = float(empty_space_probability)
        if (
            not np.isfinite(surface)
            or not np.isfinite(empty)
            or not 0.0 <= surface <= 1.0
            or not 0.0 <= empty <= 1.0
        ):
            raise ValueError("depth visibility probabilities must be in [0, 1]")
        observable = surface + empty
        if observable <= 0.0:
            return self._promotion(identity, identity.last_frame_index)
        # Renormalise within checkable rays and weight by their image coverage.
        # epsilon prevents a finite sensor probability from producing infinity;
        # it is numerical protection, not a tuned deletion-speed parameter.
        epsilon = np.finfo(np.float64).eps
        conditional_surface = surface / observable
        conditional_empty = empty / observable
        evidence = observable * math.log(
            (conditional_surface + epsilon) / (conditional_empty + epsilon)
        )
        identity.log_odds = float(np.clip(
            identity.log_odds + evidence,
            -self.config.maximum_absolute_log_odds,
            self.config.maximum_absolute_log_odds,
        ))
        return self._promotion(identity, identity.last_frame_index)

    def observation_log_odds_evidence(
        self, observation: MovableObjectObservation
    ) -> float:
        """Expose the exact positive detection LLR used by the registrar."""

        return self._observation_evidence(observation)

    def update(
        self,
        *,
        frame_index: int,
        timestamp_s: float,
        observations: Sequence[MovableObjectObservation],
    ) -> RegistrationUpdate:
        timestamp = float(timestamp_s)
        items = tuple(observations)
        if frame_index < 0 or not np.isfinite(timestamp) or timestamp < 0.0:
            raise ValueError("registration frame and timestamp are invalid")
        if any(item.label not in self.movable_labels for item in items):
            raise ValueError("observation label is not a configured movable class")
        if len({item.track_id for item in items}) != len(items):
            raise ValueError("one frame cannot contain duplicate tracker IDs")

        measurements = self._association_measurements(items)
        # Expire uncommitted events: a later same-track frame cannot consume an
        # earlier reassociation and overwrite memory with a different detection.
        self._memory_update_events.clear()

        direct_matches, remaining = self._associate_registered(
            items, frame_index, timestamp
        )
        reactivated, reactivation_claims = self._update_reactivations(
            items, remaining, frame_index, timestamp
        )
        remaining -= reactivation_claims
        confirmed_reassociations, reassociation_claims = self._update_reassociation_hypotheses(
            items, remaining, frame_index, timestamp
        )
        remaining -= reassociation_claims
        candidate_matches, unmatched = self._associate_candidates(items, remaining)
        candidate_bindings = [
            (items[observation_index].track_id, candidate_id)
            for candidate_id, observation_index in candidate_matches.items()
        ]
        matched_candidate_ids = set(candidate_matches)
        for candidate_id, observation_index in candidate_matches.items():
            self._apply_observation(
                self._candidates[candidate_id], items[observation_index],
                frame_index, timestamp,
            )

        rejected = []
        for candidate_id, candidate in tuple(self._candidates.items()):
            if candidate_id in matched_candidate_ids:
                continue
            candidate.consecutive_misses += 1
            if candidate.consecutive_misses > self.config.candidate_miss_grace_frames:
                candidate.log_odds = float(np.clip(
                    candidate.log_odds
                    + self.config.missed_observation_log_likelihood_ratio,
                    -self.config.maximum_absolute_log_odds,
                    self.config.maximum_absolute_log_odds,
                ))
            miss_limit = self.config.maximum_consecutive_candidate_misses
            stale = (
                candidate.consecutive_misses >= miss_limit
                if miss_limit is not None else
                timestamp - candidate.last_timestamp_s > self.config.maximum_unseen_time_s
            )
            below_rejection = (
                _probability(candidate.log_odds)
                < self.config.candidate_rejection_probability
            )
            if below_rejection or stale:
                rejected.append(candidate_id)
                del self._candidates[candidate_id]

        for observation_index in unmatched:
            observation = items[observation_index]
            quality = self._observation_quality(observation)
            if quality < self.config.minimum_new_object_score:
                continue
            candidate = self._new_candidate(observation, frame_index, timestamp)
            self._candidates[candidate.internal_id] = candidate
            candidate_bindings.append(
                (observation.track_id, candidate.internal_id)
            )

        promotions = []
        for candidate_id, candidate in tuple(self._candidates.items()):
            if not self._ready_for_registration(candidate):
                continue
            promotions.append(self._promote_candidate(candidate, frame_index))
            promoted = promotions[-1]
            event_observation = next(
                (item for item in items if item.track_id == promoted.track_id), None,
            )
            if event_observation is not None:
                self._memory_update_events[promoted.object_id] = event_observation

        snapshots = tuple(
            self._snapshot(candidate)
            for candidate in sorted(
                self._candidates.values(), key=lambda item: item.internal_id
            )
        )
        return RegistrationUpdate(
            frame_index=int(frame_index),
            promotions=tuple(promotions),
            direct_matches=tuple(sorted(direct_matches)),
            confirmed_reassociations=tuple(sorted(confirmed_reassociations + reactivated)),
            candidate_matches=tuple(sorted(candidate_bindings)),
            candidates=snapshots,
            reassociation_hypotheses=self._reassociation_snapshots() + tuple(
                ReassociationSnapshot(
                    object_id=object_id, label=e.candidate.label,
                    track_id=e.candidate.last_track_id,
                    first_frame_index=e.candidate.first_frame_index,
                    last_frame_index=e.candidate.last_frame_index,
                    observation_count=e.candidate.observation_count,
                    same_object_probability=_probability(e.identity_log_odds),
                ) for object_id, e in sorted(self._reactivations.items())
            ),
            reassociation_trajectory_diagnostics=self._trajectory_diagnostics,
            rejected_candidate_ids=tuple(sorted(rejected)),
            association_measurements=measurements,
            reactivated_object_ids=tuple(sorted(object_id for _, object_id in reactivated)),
        )

    def _association_measurements(
        self, observations: tuple[MovableObjectObservation, ...]
    ) -> tuple[AssociationMeasurement, ...]:
        """Expose raw MASA, box and DINO signals without changing matching yet."""

        identities = tuple(self._registered.values()) + tuple(self._candidates.values())
        values = []
        for identity in identities:
            identity_id = (
                str(identity.object_id)
                if identity.object_id is not None
                else f"candidate_{identity.internal_id:04d}"
            )
            for observation in observations:
                if identity.label != observation.label:
                    continue
                values.append(AssociationMeasurement(
                    identity_id=identity_id,
                    label=identity.label,
                    observation_track_id=observation.track_id,
                    same_masa_track_id=(identity.last_track_id == observation.track_id),
                    bbox_overlap=bbox_overlap_over_smaller_box(
                        identity.bbox_xyxy, observation.bbox_xyxy
                    ),
                    dino_cosine_similarity=cosine_similarity(
                        identity.prototype, observation.dino_feature
                    ),
                ))
        return tuple(values)

    def _associate_registered(
        self,
        observations: tuple[MovableObjectObservation, ...],
        frame_index: int,
        timestamp_s: float,
    ) -> tuple[list[tuple[int, str]], set[int]]:
        """Apply only uninterrupted MASA tracks to confirmed identities.

        A changed track ID is an ambiguous observation, particularly after
        robot-arm occlusion.  It is recorded separately instead of mutating
        the registered object's position, shape or appearance prototype.
        """

        available = set(range(len(observations)))
        matches = []
        for object_id, identity in sorted(self._registered.items()):
            if identity.retired:
                continue
            observation_index = next(
                (
                    index for index in sorted(available)
                    if observations[index].label == identity.label
                    and observations[index].track_id == identity.last_track_id
                ),
                None,
            )
            if observation_index is None:
                continue
            observation = observations[observation_index]
            self._apply_observation(
                identity, observation, frame_index, timestamp_s,
            )
            matches.append((observation.track_id, object_id))
            available.remove(observation_index)
            self._remove_reassociation_hypotheses(object_id)
        return matches, available

    def _update_reactivations(
        self,
        observations: tuple[MovableObjectObservation, ...],
        available: set[int],
        frame_index: int,
        timestamp_s: float,
    ) -> tuple[list[tuple[int, str]], set[int]]:
        """Confirm identity plus fresh registration evidence, even for same IDs."""
        claims, matched_ids, confirmed = set(), set(), []
        for index in sorted(available):
            observation = observations[index]
            options = [
                (self._soft_reassociation_probability(identity, observation), object_id)
                for object_id, identity in self._registered.items()
                if identity.retired and identity.label == observation.label
                and object_id not in matched_ids
            ]
            if not options:
                continue
            probability, object_id = max(options)
            if probability < .5:
                continue
            claims.add(index)
            matched_ids.add(object_id)
            # A known-looking 2D detection is not enough to rebuild geometry.
            if (self._observation_evidence(observation) <= 0.
                    or observation.position_world_m is None
                    or observation.median_depth_m is None
                    or observation.depth_quality <= 0.):
                continue
            evidence = self._reactivations.get(object_id)
            if evidence is None or evidence.candidate.last_track_id != observation.track_id:
                evidence = _ReactivationEvidence(
                    candidate=self._new_candidate(observation, frame_index, timestamp_s),
                    identity_log_odds=0., last_observation=observation,
                )
                self._reactivations[object_id] = evidence
            else:
                self._apply_observation(evidence.candidate, observation, frame_index, timestamp_s)
                evidence.last_observation = observation
            evidence.identity_log_odds = float(np.clip(
                evidence.identity_log_odds + np.clip(
                    _logit(float(np.clip(probability, 1e-6, 1.-1e-6))),
                    -self.config.maximum_observation_log_likelihood_ratio,
                    self.config.maximum_observation_log_likelihood_ratio,
                ), -self.config.maximum_absolute_log_odds, self.config.maximum_absolute_log_odds,
            ))
            if (evidence.candidate.observation_count < 2
                    or _probability(evidence.identity_log_odds) < self.config.active_existence_probability
                    or not self._ready_for_registration(evidence.candidate)):
                continue
            identity = self._registered[object_id]
            self._apply_observation(identity, observation, frame_index, timestamp_s)
            # New presence evidence starts a new geometry episode, not a sum
            # with obsolete absence evidence at the previous location.
            identity.log_odds = evidence.candidate.log_odds
            identity.retired = False
            self._memory_update_events[object_id] = observation
            confirmed.append((observation.track_id, object_id))
            del self._reactivations[object_id]
        # Count only processed frames without a valid matching observation.
        # A slow processing interval is not evidence that the object was unseen.
        for object_id, evidence in tuple(self._reactivations.items()):
            if evidence.candidate.last_frame_index == frame_index:
                evidence.consecutive_misses = 0
            else:
                evidence.consecutive_misses += 1
            if evidence.consecutive_misses >= self.config.maximum_consecutive_recovery_misses:
                del self._reactivations[object_id]
        return confirmed, claims

    def _update_reassociation_hypotheses(
        self,
        observations: tuple[MovableObjectObservation, ...],
        available: set[int],
        frame_index: int,
        timestamp_s: float,
    ) -> tuple[list[tuple[int, str]], set[int]]:
        """Accumulate a soft object↔track belief after a MASA ID change.

        The object is not touched by the first changed-ID observation.  Only
        repeated evidence can turn this internal edge belief into a confirmed
        reassociation, which then authorises a geometry update.
        """

        claims: set[int] = set()
        diagnostics: list[ReassociationTrajectoryDiagnostic] = []
        trajectory_samples: dict[str, tuple[float, MovableObjectObservation]] = {}
        for observation_index in sorted(available):
            observation = observations[observation_index]
            options = [
                (self._soft_reassociation_probability(identity, observation), object_id, identity)
                for object_id, identity in self._registered.items()
                if identity.label == observation.label
                and not identity.retired
                and identity.last_track_id != observation.track_id
            ]
            if not options:
                continue
            probability, object_id, identity = max(options, key=lambda item: (item[0], item[1]))
            diagnostic = self._trajectory_diagnostic(
                identity, observation, probability, timestamp_s
            )
            if diagnostic is not None:
                diagnostics.append(diagnostic)
                previous = trajectory_samples.get(object_id)
                if previous is None or probability > previous[0]:
                    trajectory_samples[object_id] = (probability, observation)
            # 0.5 is not a tuned acceptance cutoff: it is the neutral point
            # of a probability.  Below it the observation remains available
            # for a genuinely new-object candidate.
            if probability < 0.5:
                continue
            claims.add(observation_index)
            evidence = self._reassociation_hypotheses.get(object_id)
            if evidence is None:
                evidence = _ReassociationEvidence(
                    object_id=object_id,
                    label=observation.label,
                    track_id=observation.track_id,
                    first_frame_index=int(frame_index),
                    last_frame_index=int(frame_index),
                    last_timestamp_s=float(timestamp_s),
                    observation_count=0,
                    log_odds=0.0,
                    last_observation=observation,
                )
                self._reassociation_hypotheses[object_id] = evidence
            evidence.track_id = observation.track_id
            evidence.last_frame_index = int(frame_index)
            evidence.last_timestamp_s = float(timestamp_s)
            evidence.observation_count += 1
            evidence.last_observation = observation
            evidence.log_odds = float(np.clip(
                evidence.log_odds + np.clip(
                    _logit(float(np.clip(probability, 1e-6, 1.0 - 1e-6))),
                    -self.config.maximum_observation_log_likelihood_ratio,
                    self.config.maximum_observation_log_likelihood_ratio,
                ),
                -self.config.maximum_absolute_log_odds,
                self.config.maximum_absolute_log_odds,
            ))

        # Keep a raw 2D history even when the existing visual-only posterior
        # is below 0.5.  This state is diagnostic only: it cannot claim an
        # observation, alter existence, or authorise a geometry update.
        for object_id, (_, observation) in trajectory_samples.items():
            self._remember_trajectory_sample(
                self._registered[object_id], observation.bbox_xyxy, timestamp_s
            )
        self._trajectory_diagnostics = tuple(diagnostics)

        confirmed = []
        for object_id, evidence in tuple(self._reassociation_hypotheses.items()):
            if _probability(evidence.log_odds) < self.config.active_existence_probability:
                continue
            identity = self._registered[object_id]
            self._apply_observation(
                identity, evidence.last_observation, frame_index, timestamp_s,
            )
            self._memory_update_events[object_id] = evidence.last_observation
            confirmed.append((evidence.last_observation.track_id, object_id))
            del self._reassociation_hypotheses[object_id]
        for object_id, evidence in tuple(self._reassociation_hypotheses.items()):
            if evidence.last_frame_index == frame_index:
                evidence.consecutive_misses = 0
            else:
                evidence.consecutive_misses += 1
            if evidence.consecutive_misses >= self.config.maximum_consecutive_recovery_misses:
                del self._reassociation_hypotheses[object_id]
        return confirmed, claims

    def _trajectory_diagnostic(
        self,
        identity: _IdentityEvidence,
        observation: MovableObjectObservation,
        visual_probability: float,
        timestamp_s: float,
    ) -> ReassociationTrajectoryDiagnostic | None:
        """Compare an observation with constant-velocity 2D box prediction.

        Centre error is normalised by the previous box diagonal, so the value
        is independent of image resolution.  Scale is compared in log-space.
        The Gaussian likelihood is deliberately counterfactual logging only;
        it does not participate in the current matcher.
        """

        last_bbox = identity.trajectory_last_bbox_xyxy
        last_timestamp = identity.trajectory_last_timestamp_s
        if last_bbox is None or last_timestamp is None:
            return None
        previous_bbox = identity.trajectory_previous_bbox_xyxy
        previous_timestamp = identity.trajectory_previous_timestamp_s
        last_state = self._bbox_motion_state(last_bbox)
        predicted_state = last_state.copy()
        history_length = 1
        if (
            previous_bbox is not None
            and previous_timestamp is not None
            and last_timestamp > previous_timestamp
        ):
            previous_state = self._bbox_motion_state(previous_bbox)
            velocity = (last_state - previous_state) / (last_timestamp - previous_timestamp)
            predicted_state += velocity * max(0.0, timestamp_s - last_timestamp)
            history_length = 2
        predicted_state[2:] = np.clip(predicted_state[2:], -20.0, 20.0)
        observed_state = self._bbox_motion_state(observation.bbox_xyxy)
        width = max(float(last_bbox[2] - last_bbox[0]), 1.0)
        height = max(float(last_bbox[3] - last_bbox[1]), 1.0)
        diagonal = math.hypot(width, height)
        center_error = float(np.linalg.norm(observed_state[:2] - predicted_state[:2]) / diagonal)
        scale_error = float(np.linalg.norm(observed_state[2:] - predicted_state[2:]) / math.sqrt(2.0))
        trajectory_likelihood = float(math.exp(-0.5 * (
            (center_error / 0.50) ** 2 + (scale_error / 0.35) ** 2
        )))
        epsilon = 1e-6
        visual = float(np.clip(visual_probability, epsilon, 1.0 - epsilon))
        trajectory = float(np.clip(trajectory_likelihood, epsilon, 1.0 - epsilon))
        fused = _probability(_logit(visual) + _logit(trajectory))
        predicted_bbox = self._bbox_from_motion_state(predicted_state)
        similarity = cosine_similarity(identity.prototype, observation.dino_feature)
        return ReassociationTrajectoryDiagnostic(
            object_id=str(identity.object_id),
            label=identity.label,
            observation_track_id=observation.track_id,
            history_length=history_length,
            prediction_gap_s=max(0.0, float(timestamp_s - last_timestamp)),
            predicted_bbox_xyxy=tuple(float(value) for value in predicted_bbox),
            observed_bbox_xyxy=tuple(float(value) for value in observation.bbox_xyxy),
            center_prediction_error_ratio=center_error,
            log_scale_prediction_error=scale_error,
            trajectory_likelihood=trajectory_likelihood,
            visual_same_object_probability=float(visual_probability),
            fused_same_object_probability=float(fused),
            dino_cosine_similarity=None if similarity is None else float(similarity),
        )

    @staticmethod
    def _bbox_motion_state(bbox_xyxy: Sequence[float]) -> np.ndarray:
        x1, y1, x2, y2 = (float(value) for value in bbox_xyxy)
        return np.asarray([
            0.5 * (x1 + x2),
            0.5 * (y1 + y2),
            math.log(max(x2 - x1, 1e-6)),
            math.log(max(y2 - y1, 1e-6)),
        ], dtype=np.float64)

    @staticmethod
    def _bbox_from_motion_state(state: np.ndarray) -> np.ndarray:
        center_x, center_y, log_width, log_height = state
        width = math.exp(float(log_width))
        height = math.exp(float(log_height))
        return np.asarray([
            center_x - 0.5 * width,
            center_y - 0.5 * height,
            center_x + 0.5 * width,
            center_y + 0.5 * height,
        ], dtype=np.float64)

    @staticmethod
    def _remember_trajectory_sample(
        identity: _IdentityEvidence,
        bbox_xyxy: Sequence[float],
        timestamp_s: float,
    ) -> None:
        bbox = np.asarray(bbox_xyxy, dtype=np.float64).copy()
        timestamp = float(timestamp_s)
        if identity.trajectory_last_timestamp_s == timestamp:
            identity.trajectory_last_bbox_xyxy = bbox
            return
        identity.trajectory_previous_bbox_xyxy = identity.trajectory_last_bbox_xyxy
        identity.trajectory_previous_timestamp_s = identity.trajectory_last_timestamp_s
        identity.trajectory_last_bbox_xyxy = bbox
        identity.trajectory_last_timestamp_s = timestamp

    def _soft_reassociation_probability(
        self,
        identity: _IdentityEvidence,
        observation: MovableObjectObservation,
    ) -> float:
        """Return visual same-object probability without hard feature gates."""

        bbox = bbox_overlap_over_smaller_box(identity.bbox_xyxy, observation.bbox_xyxy)
        appearance = None
        if identity.prototype is not None and observation.dino_feature is not None:
            similarity = cosine_similarity(identity.prototype, observation.dino_feature)
            scaled = (
                similarity - self.config.reassociation_dino_similarity_center
            ) / self.config.reassociation_dino_similarity_transition
            appearance = 1.0 / (1.0 + math.exp(-float(np.clip(scaled, -60.0, 60.0))))
        if appearance is None:
            # Without external appearance evidence, overlap is the only visual
            # support available for a changed tracker ID.
            return float(bbox)
        # A moved object naturally has zero overlap with its old image box.
        # Zero overlap is therefore neutral, not counter-evidence.  Overlap
        # can only strengthen the DINO appearance probability.
        return float(np.clip(appearance + (1.0 - appearance) * bbox, 0.0, 1.0))

    def _remove_reassociation_hypotheses(self, object_id: str) -> None:
        for key in tuple(self._reassociation_hypotheses):
            if key == object_id:
                del self._reassociation_hypotheses[key]

    def _reassociation_snapshots(self) -> tuple[ReassociationSnapshot, ...]:
        return tuple(
            ReassociationSnapshot(
                object_id=item.object_id,
                label=item.label,
                track_id=item.track_id,
                first_frame_index=item.first_frame_index,
                last_frame_index=item.last_frame_index,
                observation_count=item.observation_count,
                same_object_probability=_probability(item.log_odds),
            )
            for _, item in sorted(self._reassociation_hypotheses.items())
        )

    def _associate_candidates(
        self,
        observations: tuple[MovableObjectObservation, ...],
        available: set[int],
    ) -> tuple[dict[int, int], set[int]]:
        pairs = self._greedy_pairs(
            tuple(self._candidates.values()), observations, available
        )
        matches = {
            identity.internal_id: observation_index
            for identity, observation_index in pairs
        }
        return matches, available - set(matches.values())

    def _greedy_pairs(
        self,
        identities: tuple[_IdentityEvidence, ...],
        observations: tuple[MovableObjectObservation, ...],
        available: set[int],
    ) -> list[tuple[_IdentityEvidence, int]]:
        scored = []
        for identity in identities:
            for observation_index in available:
                score = self._association_score(
                    identity, observations[observation_index]
                )
                if score is not None:
                    scored.append(
                        (score, identity.internal_id, observation_index, identity)
                    )
        claimed_identities = set()
        claimed_observations = set()
        matches = []
        ordered = sorted(
            scored, key=lambda item: (item[0], item[1], item[2]), reverse=True
        )
        for _, identity_id, observation_index, identity in ordered:
            if (
                identity_id in claimed_identities
                or observation_index in claimed_observations
            ):
                continue
            claimed_identities.add(identity_id)
            claimed_observations.add(observation_index)
            matches.append((identity, observation_index))
        return matches

    def _association_score(
        self, identity: _IdentityEvidence, observation: MovableObjectObservation
    ) -> float | None:
        if identity.label != observation.label:
            return None
        # A live tracker identity is stronger than an occasionally corrupt
        # depth position, unless appearance provides contradictory evidence.
        if identity.last_track_id == observation.track_id:
            if identity.prototype is not None and observation.dino_feature is not None:
                similarity = float(np.clip(
                    identity.prototype @ observation.dino_feature, -1.0, 1.0
                ))
                if similarity < self.config.minimum_appearance_similarity:
                    return None
            return 1.0
        bbox_overlap = bbox_overlap_over_smaller_box(
            identity.bbox_xyxy, observation.bbox_xyxy
        )
        appearance_score = None
        if identity.prototype is not None and observation.dino_feature is not None:
            similarity = float(np.clip(
                identity.prototype @ observation.dino_feature, -1.0, 1.0
            ))
            if similarity < self.config.minimum_appearance_similarity:
                return None
            appearance_score = (similarity + 1.0) * 0.5

        # Identity association is visual first. A bad depth layer must not
        # split a reappearing object whose 2D box is still consistent.
        if bbox_overlap >= self.config.minimum_2d_reassociation_overlap:
            if appearance_score is None:
                return bbox_overlap
            visual_weight = (
                self.config.bbox_overlap_weight + self.config.appearance_weight
            )
            return float((
                self.config.bbox_overlap_weight * bbox_overlap
                + self.config.appearance_weight * appearance_score
            ) / visual_weight)
        components = [
            (
                self.config.bbox_overlap_weight,
                bbox_overlap,
            ),
        ]
        if (
            identity.position_world_m is not None
            and observation.position_world_m is not None
        ):
            distance = float(np.linalg.norm(
                identity.position_world_m - observation.position_world_m
            ))
            position = math.exp(
                -0.5 * (distance / self.config.position_similarity_std_m) ** 2
            )
            position_reliability = math.sqrt(
                max(0.0, identity.depth_quality * observation.depth_quality)
            )
            components.append(
                (self.config.position_weight * position_reliability, position)
            )
        if appearance_score is not None:
            components.append(
                (self.config.appearance_weight, appearance_score)
            )
        denominator = sum(weight for weight, _ in components)
        if denominator <= 0.0:
            return None
        score = sum(weight * value for weight, value in components) / denominator
        return score if score >= self.config.minimum_association_score else None

    def _observation_quality(self, observation: MovableObjectObservation) -> float:
        """One semantic observation contributes its detector score exactly once.

        MASA decides whether a box continues an existing 2D track.  Its
        current output score is the detector score forwarded through MASA,
        not an independent association likelihood, so it must not be fused
        here again.  Depth is evaluated separately for 3D registration.
        """

        return float(np.clip(observation.detection_confidence, 0.0, 1.0))

    def _observation_evidence(self, observation: MovableObjectObservation) -> float:
        """Convert an accepted detection into non-negative existence evidence.

        Admission uses ``minimum_new_object_score`` independently. The optional
        ``existence_evidence_neutral_score`` lets accepted low-score candidates
        accumulate positive evidence without admitting weaker detections.
        Without it, the admission boundary remains the neutral point.
        """
        score = self._observation_quality(observation)
        boundary = (self.config.minimum_new_object_score
                    if self.config.existence_evidence_neutral_score is None
                    else self.config.existence_evidence_neutral_score)
        relative_quality = float(np.clip(
            (score - boundary) / (1.0 - boundary), 0.0, 1.0
        ))
        # Map [boundary, 1] to [0.5, 1] before log-odds conversion.  Thus the
        # boundary has LLR 0 and any accepted score above it has LLR > 0.
        evidence_probability = float(np.clip(
            0.5 + 0.5 * relative_quality, 1e-6, 1.0 - 1e-6
        ))
        return float(np.clip(
            _logit(evidence_probability),
            0.0,
            self.config.maximum_observation_log_likelihood_ratio,
        ))

    def _new_candidate(
        self,
        observation: MovableObjectObservation,
        frame_index: int,
        timestamp_s: float,
    ) -> _IdentityEvidence:
        candidate = _IdentityEvidence(
            internal_id=self._next_candidate_id,
            label=observation.label,
            log_odds=_logit(self.config.initial_existence_probability),
            first_frame_index=int(frame_index),
            last_frame_index=int(frame_index),
            last_timestamp_s=float(timestamp_s),
            last_track_id=observation.track_id,
            position_world_m=(
                None
                if observation.position_world_m is None
                else observation.position_world_m.copy()
            ),
            bbox_xyxy=np.asarray(observation.bbox_xyxy, dtype=np.float64),
            prototype=(
                None
                if observation.dino_feature is None
                else observation.dino_feature.copy()
            ),
            depth_quality=observation.depth_quality,
            depth_values_m=[],
            depth_qualities=[],
            depth_stability_log_odds=_logit(
                self.config.initial_depth_stability_probability
            ),
            observation_count=0,
        )
        self._next_candidate_id += 1
        self._apply_observation(candidate, observation, frame_index, timestamp_s)
        return candidate

    def _apply_observation(
        self,
        identity: _IdentityEvidence,
        observation: MovableObjectObservation,
        frame_index: int,
        timestamp_s: float,
    ) -> None:
        # Raw trajectory is diagnostic tracking history, not reference memory.
        self._remember_trajectory_sample(identity, observation.bbox_xyxy, timestamp_s)
        # Candidate admission still accumulates detector evidence. Once
        # registered, object-depth mode freezes existence on associated frames.
        if identity.object_id is None or not self.freeze_registered_existence:
            identity.log_odds = float(np.clip(
                identity.log_odds + self._observation_evidence(observation),
                -self.config.maximum_absolute_log_odds,
                self.config.maximum_absolute_log_odds,
            ))
        if identity.object_id is None:
            self._update_identity_memory(identity, observation)
        identity.last_frame_index = int(frame_index)
        identity.last_timestamp_s = float(timestamp_s)
        identity.last_track_id = observation.track_id
        identity.observation_count += 1
        identity.consecutive_misses = 0

    def _update_identity_memory(
        self, identity: _IdentityEvidence, observation: MovableObjectObservation,
    ) -> None:
        depth_reliability = None
        if observation.median_depth_m is not None:
            depth_reliability = self._apply_depth_observation(identity, observation)
        position_rate = self.config.position_update_rate
        bbox_rate = self.config.bbox_update_rate
        if observation.position_world_m is not None and depth_reliability is not None:
            self._update_position(
                identity,
                observation.position_world_m,
                position_rate * depth_reliability,
            )
        identity.bbox_xyxy = (
            (1.0 - bbox_rate) * identity.bbox_xyxy
            + bbox_rate * np.asarray(observation.bbox_xyxy, dtype=np.float64)
        )
        if observation.dino_feature is not None:
            if identity.prototype is None:
                identity.prototype = observation.dino_feature.copy()
            else:
                rate = self.config.prototype_update_rate
                prototype = (
                    (1.0 - rate) * identity.prototype
                    + rate * observation.dino_feature
                )
                identity.prototype = prototype / np.linalg.norm(prototype)
        if observation.position_world_m is not None:
            identity.depth_quality = observation.depth_quality

    def record_depth_observation(
        self,
        *,
        candidate_id: int,
        position_world_m: np.ndarray,
        median_depth_m: float,
        depth_quality: float,
        frame_index: int,
    ) -> RegisteredMovableObject | None:
        """Add depth evidence without counting another detector observation."""

        candidate = self._candidates.get(int(candidate_id))
        if candidate is None:
            return None
        if not np.isfinite(median_depth_m) or median_depth_m <= 0.0:
            raise ValueError("median depth must be positive and finite")
        if not 0.0 <= depth_quality <= 1.0:
            raise ValueError("depth quality must be in [0, 1]")
        position = np.asarray(position_world_m, dtype=np.float64)
        if position.shape != (3,) or not np.isfinite(position).all():
            raise ValueError("depth position must be a finite 3-vector")
        candidate.depth_quality = float(depth_quality)
        depth_reliability = self._apply_depth_values(
            candidate, median_depth_m, depth_quality
        )
        self._update_position(
            candidate,
            position,
            self.config.position_update_rate * depth_reliability,
        )
        if not self._ready_for_registration(candidate):
            return None
        return self._promote_candidate(candidate, frame_index)

    def _apply_depth_values(
        self,
        identity: _IdentityEvidence,
        median_depth_m: float,
        depth_quality: float,
    ) -> float:
        previous_depth = (
            None
            if not identity.depth_values_m
            else identity.depth_values_m[-1]
        )
        if previous_depth is None:
            consistency = 1.0
        else:
            residual = abs(float(median_depth_m) - previous_depth)
            consistency = math.exp(
                -residual / self.config.depth_stability_scale_m
            )
        quality_probability = float(np.clip(
            float(depth_quality) * consistency, 1e-6, 1.0 - 1e-6
        ))
        evidence = float(np.clip(
            _logit(quality_probability),
            -self.config.maximum_depth_observation_log_likelihood_ratio,
            self.config.maximum_depth_observation_log_likelihood_ratio,
        ))
        identity.depth_stability_log_odds = float(np.clip(
            identity.depth_stability_log_odds + evidence,
            -self.config.maximum_absolute_log_odds,
            self.config.maximum_absolute_log_odds,
        ))
        identity.depth_values_m.append(float(median_depth_m))
        identity.depth_qualities.append(float(depth_quality))
        return float(np.clip(depth_quality * consistency, 0.0, 1.0))

    def _apply_depth_observation(
        self,
        identity: _IdentityEvidence,
        observation: MovableObjectObservation,
    ) -> float:
        return self._apply_depth_values(
            identity, observation.median_depth_m, observation.depth_quality
        )

    @staticmethod
    def _update_position(
        identity: _IdentityEvidence,
        position_world_m: np.ndarray,
        update_rate: float,
    ) -> None:
        position = np.asarray(position_world_m, dtype=np.float64)
        rate = float(np.clip(update_rate, 0.0, 1.0))
        if identity.position_world_m is None:
            identity.position_world_m = position.copy()
        elif rate > 0.0:
            identity.position_world_m = (
                (1.0 - rate) * identity.position_world_m + rate * position
            )

    def _depth_stability_probability(self, identity: _IdentityEvidence) -> float:
        if not identity.depth_values_m:
            return 0.0
        return _probability(identity.depth_stability_log_odds)

    def _ready_for_registration(self, candidate: _IdentityEvidence) -> bool:
        if _probability(candidate.log_odds) < self.config.active_existence_probability:
            return False
        if not self.config.require_depth_for_registration:
            return True
        return self._depth_stability_probability(candidate) >= (
            self.config.depth_stability_probability
        )

    def _promote_candidate(
        self, candidate: _IdentityEvidence, frame_index: int
    ) -> RegisteredMovableObject:
        object_id = self._allocate_object_id(candidate.label)
        candidate.object_id = object_id
        self._registered[object_id] = candidate
        del self._candidates[candidate.internal_id]
        return self._promotion(candidate, frame_index)

    def _allocate_object_id(self, label: str) -> str:
        slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
        if not slug:
            raise ValueError("movable label must contain an ASCII letter or digit")
        sequence = 1
        while f"{slug}_{sequence:04d}" in self._known_object_ids:
            sequence += 1
        object_id = f"{slug}_{sequence:04d}"
        self._known_object_ids.add(object_id)
        return object_id

    @staticmethod
    def _snapshot(candidate: _IdentityEvidence) -> CandidateSnapshot:
        position = (
            None
            if candidate.position_world_m is None
            else candidate.position_world_m.copy()
        )
        if position is not None:
            position.setflags(write=False)
        return CandidateSnapshot(
            candidate_id=candidate.internal_id,
            label=candidate.label,
            existence_probability=_probability(candidate.log_odds),
            observation_count=candidate.observation_count,
            first_frame_index=candidate.first_frame_index,
            last_frame_index=candidate.last_frame_index,
            last_track_id=candidate.last_track_id,
            position_world_m=position,
            depth_stability_probability=_probability(
                candidate.depth_stability_log_odds
            ) if candidate.depth_values_m else 0.0,
            depth_observation_count=len(candidate.depth_values_m),
        )

    @staticmethod
    def _promotion(
        candidate: _IdentityEvidence, frame_index: int
    ) -> RegisteredMovableObject:
        position = (
            None
            if candidate.position_world_m is None
            else candidate.position_world_m.copy()
        )
        if position is not None:
            position.setflags(write=False)
        prototype = None if candidate.prototype is None else candidate.prototype.copy()
        if prototype is not None:
            prototype.setflags(write=False)
        return RegisteredMovableObject(
            candidate_id=candidate.internal_id,
            object_id=str(candidate.object_id),
            label=candidate.label,
            existence_log_odds=candidate.log_odds,
            frame_index=int(frame_index),
            track_id=candidate.last_track_id,
            position_world_m=position,
            dino_prototype=prototype,
            memory_bbox_xyxy=tuple(float(value) for value in candidate.bbox_xyxy),
            retired=candidate.retired,
        )
