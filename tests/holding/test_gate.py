from pathlib import Path

from probabilistic_voxel_sg.holding import HoldingGate, load_holding_gate_config


def wrist_candidate():
    return {
        "object_id": "onion-1",
        "class": "purple onion",
        "source": "wrist_projected_contact",
        "projection_valid": True,
        "wrist_contact": {
            "jaw_corridor_overlap": 1.0,
            "bilateral": True,
            "left_coverage": 0.1,
            "right_coverage": 0.1,
            "jaw_corridor_eligible": True,
        },
    }


def make_gate():
    path = (
        Path(__file__).resolve().parents[2]
        / "configs"
        / "holding"
        / "holding_gate.yaml"
    )
    return HoldingGate(load_holding_gate_config(path))


def test_gate_requires_close_event_before_raw_evidence_can_confirm_held():
    gate = make_gate()
    before = gate.observe_candidates([wrist_candidate()], observation_stamp_ns=1)
    assert before["held_object_id"] is None

    gate.observe_joint(0, 0.1)
    gate.observe_joint(100_000_000, 0.60)
    started = gate.observe_joint(200_000_000, 0.70)
    assert started["active_event_id"] == "holding-1"

    held = gate.observe_candidates([wrist_candidate()], observation_stamp_ns=2)
    assert held["held_object_id"] == "onion-1"
    assert held["pose_update_gate_open"]


def test_release_settled_is_the_only_release_handoff():
    gate = make_gate()
    positions = [0.1] * 15 + [0.2, 0.4, 0.6, 0.7] + [0.7] * 15
    for index, position in enumerate(positions):
        gate.observe_joint(index * 100_000_000, position)
    gate.observe_candidates([wrist_candidate()], observation_stamp_ns=100)
    assert gate.snapshot()["held_object_id"] == "onion-1"

    release = None
    start = len(positions)
    positions = [0.6, 0.5, 0.4, 0.1] + [0.1] * 8
    for offset, position in enumerate(positions):
        snapshot = gate.observe_joint((start + offset) * 100_000_000, position)
        if snapshot["motion_event"] is not None:
            release = snapshot
    assert release is not None
    assert release["motion_event"]["type"] == "release_settled"
    assert release["release_settled_object_id"] == "onion-1"
    assert release["held_object_id"] is None


def test_close_resume_keeps_the_same_attempt_until_fully_open_release():
    gate = make_gate()
    positions = [0.1] * 10 + [0.3, 0.5, 0.6, 0.7] + [0.7] * 8
    for index, position in enumerate(positions):
        gate.observe_joint(index * 100_000_000, position)
    attempt_id = gate.snapshot()["active_event_id"]
    for offset, position in enumerate([0.65, 0.60, 0.60, 0.60]):
        gate.observe_joint((len(positions) + offset) * 100_000_000, position)
    assert gate.snapshot()["active_event_id"] == attempt_id
