"""A short detection gap keeps anchor stability; untrusted views still reset it."""
from types import SimpleNamespace

import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.object_belief.object_anchor import StableAnchorTracker
from probabilistic_voxel_sg.mapping.object_belief.reference_config import ReferenceConfig


def _item():
    pose = np.eye(4)
    return SimpleNamespace(pose=lambda: pose)


def _observe(tracker, t, *, trusted=True):
    mask = np.ones((4, 4), bool)
    return tracker.observe(_item(), SimpleNamespace(timestamp_s=t), mask, int(t),
                           trusted=trusted, measured_position=np.zeros(3))


def _tracker(missed):
    # required_frames is high so the test never reaches anchor capture.
    return StableAnchorTracker(required_frames=10, maximum_missed_frames=missed)


def test_one_missed_frame_keeps_count_when_allowed():
    tracker = _tracker(1)
    _observe(tracker, 1.0)
    _observe(tracker, 2.0)
    tracker.miss()
    _observe(tracker, 4.0)
    assert tracker.count == 3


def test_default_resets_on_any_missed_frame():
    tracker = _tracker(0)
    _observe(tracker, 1.0)
    _observe(tracker, 2.0)
    tracker.miss()
    _observe(tracker, 4.0)
    assert tracker.count == 1


def test_two_consecutive_misses_exceed_one_allowed_gap():
    tracker = _tracker(1)
    _observe(tracker, 1.0)
    _observe(tracker, 2.0)
    tracker.miss()
    tracker.miss()
    _observe(tracker, 5.0)
    assert tracker.count == 1


def test_gap_allowance_restarts_after_an_observation():
    tracker = _tracker(1)
    _observe(tracker, 1.0)
    tracker.miss()
    _observe(tracker, 3.0)
    tracker.miss()
    _observe(tracker, 5.0)
    assert tracker.count == 3


def test_untrusted_observation_still_resets():
    tracker = _tracker(1)
    _observe(tracker, 1.0)
    _observe(tracker, 2.0)
    _observe(tracker, 3.0, trusted=False)
    _observe(tracker, 4.0)
    assert tracker.count == 1


def test_config_rejects_negative_missed_frames():
    with pytest.raises(ValueError):
        ReferenceConfig(anchor_maximum_missed_frames=-1)


def test_registration_grace_round_trips_and_rejects_negative():
    from probabilistic_voxel_sg.mapping.registry.registration import CandidateRegistrationConfig
    config = CandidateRegistrationConfig.from_dict({"candidate_miss_grace_frames": 1})
    assert config.to_dict()["candidate_miss_grace_frames"] == 1
    with pytest.raises(ValueError):
        CandidateRegistrationConfig.from_dict({"candidate_miss_grace_frames": -1})


def test_existence_config_has_only_the_depth_channel():
    import json
    from pathlib import Path
    data = json.loads(Path("configs/belief/object_existence.json").read_text())
    assert data["model"] == "depth_gaussian_common_uniform_v1"
    assert set(data["parameters"]) == set(data["removed_support"]) == {"depth"}
    assert data["policy"]["deletion_log_odds"] == -3.0
