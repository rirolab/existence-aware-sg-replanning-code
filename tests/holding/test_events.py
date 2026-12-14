import numpy as np
import pytest

from probabilistic_voxel_sg.holding import GripperMotionEventDetector


@pytest.mark.parametrize('closed,opened', [(.4909, .16), (1.1351, .4433)])
def test_live_open_bound_recognizes_apple_and_partial_bowl_release(closed, opened):
    from pathlib import Path
    from probabilistic_voxel_sg.holding.config import load_holding_gate_config
    config = load_holding_gate_config(Path(__file__).resolve().parents[2]/'configs/holding/holding_gate.yaml')
    detector = GripperMotionEventDetector(closed_direction=config.closed_direction, **config.motion)
    values = ([.1]*15 + list(np.linspace(.1, closed, 20)) + [closed]*30
              + list(np.linspace(closed, opened, 20)) + [opened]*30)
    events = []
    for index, value in enumerate(values):
        _, event = detector.update(index*33_333_333, value)
        if event:
            events.append(event['type'])
    assert events.count('close_started') == 1
    assert events.count('close_settled') == 1
    assert events.count('release_settled') == 1
    assert detector.state == 'IDLE'


@pytest.mark.parametrize('direction', ['high', 'low'])
def test_partial_open_reclose_preserves_attempt(direction):
    from pathlib import Path
    from dataclasses import replace
    from probabilistic_voxel_sg.holding.config import load_holding_gate_config
    from probabilistic_voxel_sg.holding.gate import HoldingGate
    config = load_holding_gate_config(Path(__file__).resolve().parents[2]/'configs/holding/holding_gate.yaml')
    motion = dict(config.motion, open_position_threshold_rad=.3 if direction == 'high' else .7)
    gate = HoldingGate(replace(config, closed_direction=direction, motion=motion))
    values = ([.1]*15 + list(np.linspace(.1,.9,20)) + [.9]*30
              + list(np.linspace(.9,.4,20)) + [.4]*20
              + list(np.linspace(.4,.7,20)) + [.7]*30
              + list(np.linspace(.7,.1,20)) + [.1]*30)
    events, ids = [], set()
    for i, value in enumerate(values):
        snap = gate.observe_joint(i*33_333_333, value if direction == 'high' else 1-value)
        if snap['active_event_id']: ids.add(snap['active_event_id'])
        if snap['motion_event']: events.append(snap['motion_event']['type'])
    assert ids == {'holding-1'}
    assert events.count('close_started') == 1
    assert events.count('close_resumed') == 1
    assert events.count('close_settled') == 2
    assert events.count('release_settled') == 1
    assert snap['active_event_id'] is None


def synthetic_motion():
    return (
        [0.1] * 15
        + list(np.linspace(0.1, 0.5, 16)[1:])
        + [0.5] * 30
        + list(np.linspace(0.5, 0.1, 16)[1:])
        + [0.1] * 20
    )


def test_detects_close_hold_and_release_settled_without_fixed_closed_position():
    detector = GripperMotionEventDetector(closed_direction="high")
    events = []
    for index, position in enumerate(synthetic_motion()):
        _, event = detector.update(index * 33_333_333, position)
        if event is not None:
            events.append(event["type"])
    assert {"close_started", "close_settled", "hold_maintained"} <= set(events)
    assert {"release_started", "release_settled"} <= set(events)


def test_small_opening_adjustment_does_not_start_release():
    detector = GripperMotionEventDetector(closed_direction="high")
    values = (
        [0.1] * 15
        + list(np.linspace(0.1, 0.9, 20)[1:])
        + [0.9] * 30
        + list(np.linspace(0.9, 0.85, 8)[1:])
        + [0.85] * 20
    )
    events = []
    for index, position in enumerate(values):
        _, event = detector.update(index * 33_333_333, position)
        if event is not None:
            events.append(event["type"])
    assert "close_settled" in events
    assert "release_started" not in events
    assert "release_settled" not in events


def test_release_settles_at_calibrated_open_bound_not_initial_open_position():
    """A release may stop away from the position where the close began."""
    detector = GripperMotionEventDetector(
        closed_direction="high", open_position_threshold_rad=0.30
    )
    values = (
        [0.20] * 15
        + list(np.linspace(0.20, 0.90, 20)[1:])
        + [0.90] * 30
        + list(np.linspace(0.90, 0.29, 20)[1:])
        + [0.29] * 20
    )
    events = []
    for index, position in enumerate(values):
        _, event = detector.update(index * 33_333_333, position)
        if event is not None:
            events.append(event["type"])
    assert "release_started" in events
    assert "release_settled" in events


def test_release_does_not_settle_before_calibrated_open_bound():
    detector = GripperMotionEventDetector(
        closed_direction="high", open_position_threshold_rad=0.30
    )
    values = (
        [0.20] * 15
        + list(np.linspace(0.20, 0.90, 20)[1:])
        + [0.90] * 30
        + list(np.linspace(0.90, 0.35, 20)[1:])
        + [0.35] * 20
    )
    events = []
    for index, position in enumerate(values):
        _, event = detector.update(index * 33_333_333, position)
        if event is not None:
            events.append(event["type"])
    assert "release_started" in events
    assert "release_settled" not in events


def test_low_direction_reverses_close_motion():
    detector = GripperMotionEventDetector(closed_direction="low", open_position_threshold_rad=.7)
    values = [0.8] * 10 + list(np.linspace(0.8, 0.3, 20)) + [0.3] * 20
    events = []
    for index, position in enumerate(values):
        _, event = detector.update(index * 33_333_333, position)
        if event is not None:
            events.append(event["type"])
    assert "close_started" in events
    assert "close_settled" in events


def test_open_range_rebound_finishes_release_without_regrasp():
    detector=GripperMotionEventDetector(closed_direction='high')
    values=[.1]*10+list(np.linspace(.1,.6,20))+[.6]*20+list(np.linspace(.6,.01,20))+[.01,.03,.06,.09]*5
    events=[]
    for i,q in enumerate(values):
        _,e=detector.update(i*33_333_333,q)
        if e: events.append(e['type'])
    assert detector.state=='IDLE'
    assert events.count('release_settled')==1
    assert 'close_resumed' not in events
