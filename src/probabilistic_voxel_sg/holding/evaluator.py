"""Task2_10-calibrated per-object holding belief.

This module is intentionally self-contained.  It accepts only raw wrist
projected-contact geometry and raw external-OAK overlap candidates; it never
reads selected-object, legacy HELD, graph-edge, or IPC decisions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass


def _value(value):
    if isinstance(value, dict) and "valid" in value:
        return value.get("value") if value.get("valid") else None
    return value


def _number(value, default=0.0):
    value = _value(value)
    try:
        return float(value)
    except (TypeError, ValueError):
        return float(default)


def _clip(value):
    return max(0.0, min(1.0, float(value)))


@dataclass(frozen=True)
class HoldingEvaluatorConfig:
    """Initial task2_10 values; configuration, not calibrated likelihoods."""

    hold_probability_threshold: float = 0.75
    wrist_candidate_base_evidence: float = 0.60
    wrist_geometry_bonus: float = 0.40
    oak_expanded_overlap_threshold: float = 0.25
    oak_min_consecutive_frames: int = 2
    oak_temporal_evidence: float = 0.80


class HoldingEvaluator:
    """One-gripper EMPTY -> CANDIDATE -> HELD belief state."""

    def __init__(self, config=None):
        self.config = config or HoldingEvaluatorConfig()
        self.reset()

    def reset(self):
        self.state = "EMPTY"
        self.episode_id = None
        self.labels = {}
        self.probabilities = {}
        self.fresh_counts = {}
        self.last_payload = {}
        self.last_oak_stamp = {}
        self.oak_consecutive_hits = {}
        self.oak_temporal_applied = set()
        self.last_update = {}

    def begin_attempt(self, episode_id):
        """A close attempt never inherits ambiguous prior evidence."""
        self.reset()
        self.episode_id = None if episode_id is None else str(episode_id)
        self.state = "CANDIDATE"
        return self.snapshot()

    @staticmethod
    def _contact_payload(candidate):
        contact = dict(candidate.get("wrist_contact") or {})
        return {
            "projection_valid": bool(candidate.get("projection_valid")),
            "left_coverage": _value(contact.get("left_coverage")),
            "right_coverage": _value(contact.get("right_coverage")),
            "bilateral": _value(contact.get("bilateral")),
            "jaw_corridor_overlap": _value(contact.get("jaw_corridor_overlap")),
            "jaw_corridor_eligible": _value(
                contact.get("jaw_corridor_eligible")
            ),
            "depth_valid_ratio": _value(
                contact.get("jaw_corridor_depth_valid_ratio")
            ),
        }

    @staticmethod
    def _signature(payload):
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()

    @staticmethod
    def _geometry_score(payload):
        if not payload["projection_valid"]:
            return 0.0
        overlap = _clip(_number(payload["jaw_corridor_overlap"]))
        bilateral = 1.0 if payload["bilateral"] is True else 0.0
        coverage = _clip(
            min(
                _number(payload["left_coverage"]),
                _number(payload["right_coverage"]),
            )
            / 0.10
        )
        corridor = 1.0 if payload["jaw_corridor_eligible"] is True else 0.0
        return _clip(
            0.50 * overlap + 0.25 * bilateral + 0.15 * coverage + 0.10 * corridor
        )

    @staticmethod
    def _oak_overlap(candidate):
        oak = dict(candidate.get("oak_overlap") or {})
        return _value(oak.get("predicted_expanded_overlap_ratio"))

    def _apply_evidence(self, object_id, evidence):
        old = self.probabilities.get(object_id, 0.0)
        self.probabilities[object_id] = _clip(old + (1.0 - old) * _clip(evidence))

    def observe(self, candidates, *, observation_stamp_ns=None):
        """Fuse one timestamped raw wrist/OAK observation set."""
        wrist_observations = []
        oak_observations = []
        for candidate in candidates or ():
            object_id = candidate.get("object_id")
            if object_id is None:
                continue
            object_id = str(object_id)
            self.labels[object_id] = str(candidate.get("class") or object_id)
            if candidate.get("source") == "wrist_projected_contact":
                payload = self._contact_payload(candidate)
                signature = self._signature(payload)
                fresh = self.last_payload.get(object_id) != signature
                geometry = self._geometry_score(payload)
                if fresh:
                    self.last_payload[object_id] = signature
                    self.fresh_counts[object_id] = (
                        self.fresh_counts.get(object_id, 0) + 1
                    )
                    self._apply_evidence(
                        object_id,
                        self.config.wrist_candidate_base_evidence
                        + self.config.wrist_geometry_bonus * geometry,
                    )
                wrist_observations.append(
                    {
                        "object_id": object_id,
                        "label": self.labels[object_id],
                        "fresh": fresh,
                        "payload_signature": signature,
                        "raw_geometry_score": geometry,
                        "fresh_observation_count": self.fresh_counts.get(
                            object_id, 0
                        ),
                    }
                )
            elif candidate.get("source") == "external_oak_grasp_mask":
                overlap = self._oak_overlap(candidate)
                fresh_frame = (
                    observation_stamp_ns is not None
                    and self.last_oak_stamp.get(object_id)
                    != int(observation_stamp_ns)
                )
                if fresh_frame:
                    self.last_oak_stamp[object_id] = int(observation_stamp_ns)
                    hit = (
                        overlap is not None
                        and float(overlap)
                        > self.config.oak_expanded_overlap_threshold
                    )
                    self.oak_consecutive_hits[object_id] = (
                        self.oak_consecutive_hits.get(object_id, 0) + 1
                        if hit
                        else 0
                    )
                    if (
                        self.oak_consecutive_hits[object_id]
                        >= self.config.oak_min_consecutive_frames
                        and object_id not in self.oak_temporal_applied
                        # OAK alone may overlap a nearby background object.
                        # A wrist raw candidate supplies the object identity.
                        and object_id in self.fresh_counts
                    ):
                        self._apply_evidence(
                            object_id, self.config.oak_temporal_evidence
                        )
                        self.oak_temporal_applied.add(object_id)
                oak_observations.append(
                    {
                        "object_id": object_id,
                        "label": self.labels[object_id],
                        "fresh_frame": fresh_frame,
                        "expanded_overlap_ratio": overlap,
                        "consecutive_overlap_hits": self.oak_consecutive_hits.get(
                            object_id, 0
                        ),
                        "has_wrist_identity_candidate": object_id
                        in self.fresh_counts,
                        "temporal_evidence_applied": object_id
                        in self.oak_temporal_applied,
                    }
                )
        predicted_id, predicted_probability = self._prediction()
        if (
            self.state == "CANDIDATE"
            and predicted_id is not None
            and predicted_probability >= self.config.hold_probability_threshold
        ):
            self.state = "HELD"
        self.last_update = {
            "wrist_observations": wrist_observations,
            "oak_observations": oak_observations,
        }
        return self.snapshot()

    def end_attempt(self, reason="gripper_opened"):
        prior_state = self.state
        self.state = "EMPTY"
        self.probabilities = {key: 0.0 for key in self.probabilities}
        self.last_update = {
            "attempt_end_reason": str(reason),
            "prior_state": prior_state,
        }
        return self.snapshot()

    def _prediction(self):
        if not self.probabilities:
            return None, 0.0
        return max(self.probabilities.items(), key=lambda item: (item[1], item[0]))

    def snapshot(self):
        predicted_id, predicted_probability = self._prediction()
        return {
            "schema_version": 1,
            "calibration": "task2_10_initial_wrist_or_temporal_oak",
            "state": self.state,
            "episode_id": self.episode_id,
            "anything_held_probability": predicted_probability,
            "object_probabilities": dict(self.probabilities),
            "object_labels": dict(self.labels),
            "fresh_observation_counts": dict(self.fresh_counts),
            "oak_consecutive_overlap_hits": dict(self.oak_consecutive_hits),
            "predicted_object_id": predicted_id,
            "predicted_object_label": self.labels.get(predicted_id),
            "pose_update_gate_open": bool(
                self.state == "HELD" and predicted_id is not None
            ),
            "thresholds": {
                "hold_probability": self.config.hold_probability_threshold,
                "wrist_candidate_base_evidence": (
                    self.config.wrist_candidate_base_evidence
                ),
                "wrist_geometry_bonus": self.config.wrist_geometry_bonus,
                "oak_expanded_overlap": (
                    self.config.oak_expanded_overlap_threshold
                ),
                "oak_min_consecutive_frames": (
                    self.config.oak_min_consecutive_frames
                ),
            },
            "last_update": dict(self.last_update),
        }
