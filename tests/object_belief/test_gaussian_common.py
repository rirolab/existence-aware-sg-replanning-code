from dataclasses import replace
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.stats import norm

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.object_belief.gaussian_common import FixedGaussian, GaussianCommon
from probabilistic_voxel_sg.mapping.object_belief.depth_likelihood import ObjectDepthBeliefConfig
from probabilistic_voxel_sg.mapping.object_belief.reference_config import ReferenceConfig

CONFIG = Path(__file__).resolve().parents[2] / "configs/belief/object_existence.json"


def make_runtime(tmp_path, *, defer_reassociation_absence_evidence=True):
    c = GaussianCommon(
        config=ReferenceConfig(),
        scene={"movable_classes": [{"label": "cup"}]},
        depth_config=ObjectDepthBeliefConfig(
            defer_reassociation_absence_evidence=defer_reassociation_absence_evidence), directory=tmp_path,
        session_id="test", model_path=CONFIG, perception_client=None,
    )
    f = RGBDFrame(np.full((64, 64, 3), 128, np.uint8), np.ones((64, 64), np.float32),
                 CameraIntrinsics(100, 100, 32, 32, 64, 64), CameraPose.identity(), 1., "camera")
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    obs = SimpleNamespace(label="cup", track_id=1, mask=mask, detector_score=.9)
    excluded = np.zeros((64, 64), bool)
    for i in range(3):
        c.collect_initial([obs], replace(f, timestamp_s=1 + i*.1), excluded, frame_index=i)
    c.finish_structure()
    a = c.runtime_anchor("initial:1")
    item = SimpleNamespace(object_id="cup-id", label="cup", last_track_id=1,
                           retired=False, pose=lambda: a.pose.copy(),
                           submap=SimpleNamespace(snapshot=lambda: a.snapshot))
    c.bind_registered({item.object_id: item})
    return c, f, obs, excluded, item


@pytest.mark.parametrize('enabled', [False, True])
def test_reassociation_escrow_keeps_toggle_and_uses_real_common_likelihoods(tmp_path, enabled):
    from probabilistic_voxel_sg.runtime.node import prepare_object_absence_evidence
    c, f, o, excluded, item = make_runtime(tmp_path,
        defer_reassociation_absence_evidence=enabled)
    assert c.runtime_depth_config(item.object_id).defer_reassociation_absence_evidence is enabled
    current = replace(f, timestamp_s=2., depth_m=np.full_like(f.depth_m, 1.5))
    changed_track = SimpleNamespace(**{**vars(o), 'track_id': 9})
    c.process_frame(current, excluded, frame_index=10,
                    objects={item.object_id: item}, observations=[changed_track])
    # The saved region is still measured when MASA reports only the changed ID.
    assert item.object_id in c._current
    prepared, gate = prepare_object_absence_evidence(item, c, current, excluded,
        objects={item.object_id: item}, protected=True, confirmed_observation=False,
        directly_associated=False, held=False, defer=enabled)
    assert gate is None
    if enabled:
        assert prepared is c._current[item.object_id]
        assert prepared[0].gate_reason == 'updated' and prepared[0].log_odds_evidence < -2.
    else:
        assert prepared is None


def test_reference_ready_without_any_normal_fit_samples(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    assert c.ready
    assert not hasattr(c, "_anchor_samples")
    assert not hasattr(c, "priors")
    assert c.status()["object_calibration"] is False
    assert c.status()["parameter_source"] == "pooled_training_mle"
    assert c.status()["model"] == "depth_gaussian_common_uniform_v1"
    params = dict(c._anchor_parameters[item.object_id])
    for i in range(3, 15):
        frame = replace(f, timestamp_s=1+i*.1)
        c.process_frame(frame, e, frame_index=i)
        c.observe_associated(item, frame, o.mask, e, frame_index=i,
                             trusted=True, measured_position=item.pose()[:3, 3])
    assert c._anchor_parameters[item.object_id] == params
    assert not hasattr(c, "_anchor_samples")


def test_exact_scipy_gaussian_and_uniform_evidence(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    frame = replace(f, timestamp_s=2.)
    c.process_frame(frame, e, frame_index=10)
    d, visibility = c.evaluate(item, frame, e)
    assert d.gate_reason == "updated" and visibility["object_id"] == item.object_id
    p = c.parameters["depth"]
    assert d.log_odds_evidence == pytest.approx(norm.logpdf(d.residual_median_m, p.mu, math.sqrt(p.variance)) + math.log(2.571))
    # No per-frame floor here: a large depth residual yields far below -2.
    c.process_frame(replace(frame, timestamp_s=3., depth_m=np.full_like(f.depth_m, 1.05)), e, frame_index=11)
    assert c._current[item.object_id][0].log_odds_evidence < -100


def test_new_object_gets_same_parameters_at_reference_capture(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    other = SimpleNamespace(**{**vars(item), "object_id": "new-cup", "last_track_id": 2})
    for i in range(3):
        c.observe_associated(other, replace(f, timestamp_s=3+i*.1), o.mask, e,
                             frame_index=10+i, trusted=True,
                             measured_position=other.pose()[:3, 3])
    assert c._anchor_parameters[other.object_id] == c._anchor_parameters[item.object_id]
    assert not hasattr(c, "_anchor_samples")


def test_moved_reference_keeps_common_parameters_without_refitting(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    old = c.runtime_anchor(item.object_id)
    parameters = dict(c._anchor_parameters[item.object_id])
    pose = item.pose().copy()
    pose[0, 3] += .1
    item.pose = lambda: pose.copy()
    for i in range(3):
        current = replace(f, timestamp_s=3+i*.1)
        c.observe_associated(item, current, o.mask, e, frame_index=20+i,
                             trusted=True, measured_position=pose[:3, 3])
    assert c.runtime_anchor(item.object_id).timestamp_s > old.timestamp_s
    assert item.object_id in c._moved
    assert c._anchor_parameters[item.object_id] == parameters
    assert not c._runtime_anchors[item.object_id].needs_calibration
    saved = [json.loads(p.read_text()) for p in tmp_path.glob('*_parameters.json')]
    assert all(p['parameter_source'] == 'pooled_training_mle' for p in saved)
    assert all(p['object_calibration'] is False for p in saved)


def test_duplicate_frame_is_consumed_once_and_association_skips_measurement(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    current = replace(f, timestamp_s=2.)
    c.process_frame(current, e, frame_index=10)
    assert c.evaluate(item, current, e) is not None
    assert c.evaluate(item, current, e) is None
    # A directly associated object gets no absence measurement this frame.
    c.process_frame(replace(current, timestamp_s=3.), e, frame_index=11,
                    objects={item.object_id: item}, observations=[o])
    assert item.object_id not in c._current


def test_initial_readiness_waits_for_every_registered_reference(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    pose = item.pose().copy()
    pose[0, 3] += .5
    other = SimpleNamespace(**{**vars(item), "object_id": "other-cup", "last_track_id": 2,
                               "pose": lambda: pose.copy()})
    c.bind_registered({item.object_id: item, other.object_id: other})
    assert not c.ready
    assert c.status()["initial_pending_objects"] == [
        {"object_id": other.object_id, "reference_ready": False}]
    for i in range(3):
        c.observe_associated(other, replace(f, timestamp_s=3+i*.1), o.mask, e,
                             frame_index=20+i, trusted=True,
                             measured_position=pose[:3, 3])
    assert c.ready
    assert c._anchor_parameters[other.object_id] == c.parameters


def test_no_detection_does_not_count_as_initial_reference_success(tmp_path):
    c = GaussianCommon(
        config=ReferenceConfig(),
        scene={"movable_classes": [{"label": "cup"}]},
        depth_config=ObjectDepthBeliefConfig(), directory=tmp_path,
        session_id="test", model_path=CONFIG, perception_client=None,
    )
    c.finish_structure()
    c.bind_registered({})
    assert not c.ready


def test_initial_belief_is_applied_once_and_retirement_keeps_readiness(tmp_path):
    c, f, o, e, item = make_runtime(tmp_path)
    state = SimpleNamespace(existence_log_odds=0.)
    evidence = []
    def apply(key, *, log_odds_evidence):
        assert key == item.object_id
        evidence.append(log_odds_evidence)
        state.existence_log_odds += log_odds_evidence
    registrar = SimpleNamespace(registered_object=lambda key: state,
                                apply_object_depth_evidence=apply)
    assert c.ready
    c.initialize_belief(item.object_id, registrar)
    state.existence_log_odds = 2.
    c.initialize_belief(item.object_id, registrar)
    assert evidence == [4.]
    assert state.existence_log_odds == 2.
    item.retired = True
    c.process_frame(replace(f, timestamp_s=3.), e, frame_index=20,
                    objects={item.object_id: item})
    assert c.ready
    assert c.runtime_anchor(item.object_id) is None
    assert item.object_id not in c._anchor_parameters
    assert item.object_id not in c._current


@pytest.mark.parametrize('kind', ['foreground', 'excluded', 'invalid_depth'])
def test_visibility_gate_is_neutral_and_retains_reference(tmp_path, kind):
    c, f, o, e, item = make_runtime(tmp_path)
    anchor = c.runtime_anchor(item.object_id)
    params = dict(c._anchor_parameters[item.object_id])
    depth = f.depth_m.copy()
    if kind == 'foreground':
        depth[o.mask] = .8
    elif kind == 'invalid_depth':
        depth[o.mask] = float('nan')
    else:
        e[o.mask] = True
    c.process_frame(replace(f, timestamp_s=2., depth_m=depth), e, frame_index=10)
    d, _ = c._current[item.object_id]
    if kind == 'foreground':
        # A nearer surface hides the object: it counts as unseen, i.e. the
        # strongest per-frame absence evidence.
        assert d.log_odds_evidence == c.policy['minimum_combined_evidence_nats']
    else:
        assert d.gate_reason != 'updated'
        assert d.log_odds_evidence == 0.
    assert c.runtime_anchor(item.object_id) is anchor
    assert c._anchor_parameters[item.object_id] == params


@pytest.mark.parametrize("mu,var", [(float("nan"), 1.), (0., 0.), (0., -1.), (0., float("inf"))])
def test_invalid_fixed_gaussian(mu, var):
    with pytest.raises(ValueError):
        FixedGaussian(mu, var)
