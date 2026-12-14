"""Combine the calibrated joint events and raw-evidence held belief."""

from __future__ import annotations

from .config import HoldingGateConfig
from .evaluator import HoldingEvaluator
from .events import GripperMotionEventDetector


class HoldingGate:
    """PVSG-local lifecycle authority for one right gripper.

    The joint detector is the only source of attempt start and
    ``release_settled``.  Candidate identity and held probability are solely
    supplied by raw wrist/OAK candidate records.
    """

    def __init__(self, config: HoldingGateConfig):
        self.config = config
        self.motion = GripperMotionEventDetector(
            closed_direction=config.closed_direction,
            **config.motion,
        )
        self.evaluator = HoldingEvaluator(config.evaluator)
        self.event_counter = 0
        self.active_event_id = None
        self.last_motion_event = None
        self.last_release_settled_object_id = None

    def observe_joint(self, stamp_ns: int, position_rad: float):
        """Advance mechanical grasp lifecycle from one raw joint sample."""
        sample, event = self.motion.update(stamp_ns, position_rad)
        self.last_motion_event = None if event is None else dict(event)
        self.last_release_settled_object_id = None
        if event is None:
            return self.snapshot()
        if event["type"] == "close_started" and self.active_event_id is None:
            self.event_counter += 1
            self.active_event_id = f"holding-{self.event_counter}"
            self.evaluator.begin_attempt(self.active_event_id)
        elif event["type"] == "release_settled":
            self.last_release_settled_object_id = self.held_object_id
            self.evaluator.end_attempt(event["type"])
            self.active_event_id = None
        return self.snapshot()

    def observe_candidates(self, candidates, *, observation_stamp_ns: int | None):
        """Accumulate raw evidence only during a mechanically active attempt."""
        if self.active_event_id is not None:
            self.evaluator.observe(
                candidates,
                observation_stamp_ns=observation_stamp_ns,
            )
        return self.snapshot()

    @property
    def held_object_id(self):
        snapshot = self.evaluator.snapshot()
        return (
            snapshot["predicted_object_id"]
            if snapshot["pose_update_gate_open"]
            else None
        )

    def snapshot(self):
        belief = self.evaluator.snapshot()
        held_object_id = (
            belief["predicted_object_id"]
            if belief["pose_update_gate_open"]
            else None
        )
        return {
            "enabled": bool(self.config.enabled),
            "gripper_id": self.config.gripper_node_id,
            "motion_state": self.motion.state,
            "motion_event": self.last_motion_event,
            "active_event_id": self.active_event_id,
            "release_settled_object_id": self.last_release_settled_object_id,
            "held_object_id": held_object_id,
            "held_object_label": belief["predicted_object_label"],
            "held_probability": belief["anything_held_probability"],
            "state": belief["state"],
            "pose_update_gate_open": bool(held_object_id is not None),
            "belief": belief,
        }
