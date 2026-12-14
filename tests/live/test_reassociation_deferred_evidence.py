"""CPU regressions for absence likelihood escrow during MASA hypotheses."""
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.object_belief import ObjectDepthBeliefConfig, evaluate_object_depth
from probabilistic_voxel_sg.mapping.registry import (
    CandidateRegistrationConfig, MovableObjectCandidateRegistrar, MovableObjectObservation,
)
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.runtime.node import (
    LiveObjectGeometry, prepare_object_absence_evidence, update_object_depth_belief,
)
from probabilistic_voxel_sg.runtime.status_log import minimal_status_record


def observation(track=1):
    return MovableObjectObservation(track, 'box', np.array([0. if track == 1 else 1., 0., 1.]),
        (0., 0., 4., 4.), .9, .9, .9, np.array([1., 0.]), 1.)


def frame(depth=1.5):
    return RGBDFrame(np.zeros((5, 5, 3), np.uint8), np.full((5, 5), depth, np.float32),
        CameraIntrinsics(10., 10., 2., 2., 5, 5), CameraPose.identity(), .2, 'camera')


@pytest.fixture
def scene():
    registrar = MovableObjectCandidateRegistrar(['box'], freeze_registered_existence=True,
        config=CandidateRegistrationConfig(maximum_absolute_log_odds=4.))
    for index in range(2):
        update = registrar.update(frame_index=index, timestamp_s=index*.1, observations=[observation()])
    object_id = update.promotions[0].object_id
    submap = ObjectSubmap(object_id, 'box', voxel_size_m=.02)
    for index in range(3):
        submap.integrate_surface(np.array([[0., 0., 1.]]), np.zeros((1, 3), np.uint8),
                                 np.eye(4), sequence_id=index)
    item = LiveObjectGeometry(object_id, 'box', submap, np.zeros(3), 1, 1, .1)
    initial = registrar.registered_object(object_id).existence_log_odds
    registrar.apply_object_depth_evidence(object_id, log_odds_evidence=4.-initial)
    return registrar, item


def joint_evidence(item, depth_delta=-127., *, gate='updated'):
    depth = evaluate_object_depth(item.submap.snapshot(), frame(), T_world_object=item.pose(),
        exclusion_mask=None, config=ObjectDepthBeliefConfig())
    depth = replace(depth, log_odds_evidence=depth_delta, gate_reason=gate)
    return depth, {'object_id': item.object_id, 'gate_reason': gate}


def step(scene, *, hypothesis=True, protected=True, config=None, prepared=None, **kwargs):
    registrar, item = scene
    update_object_depth_belief(item, registrar, frame(),
        config=config or ObjectDepthBeliefConfig(), exclusion_mask=None,
        protected=protected, confirmed_observation=kwargs.pop('confirmed_observation', False),
        reassociation_hypothesis=hypothesis, prepared_evidence=prepared or joint_evidence(item),
        minimum_combined_evidence_nats=-2., **kwargs)
    return item.object_depth_belief


def registered_step(scene, index, observations, **kwargs):
    registrar, item = scene
    update = registrar.update(frame_index=index, timestamp_s=index*.1, observations=observations)
    direct = any(oid == item.object_id for _, oid in update.direct_matches)
    confirmed = any(oid == item.object_id for _, oid in update.confirmed_reassociations)
    hypothesis = any(h.object_id == item.object_id for h in update.reassociation_hypotheses)
    step(scene, hypothesis=hypothesis,
         protected=item.object_id in update.missing_evidence_hold_object_ids,
         directly_associated=direct, reassociation_confirmed=confirmed, **kwargs)
    return update


def test_accumulates_same_signed_clamped_evidence_without_applying(scene, monkeypatch):
    registrar, item = scene
    before = item.submap.snapshot()
    apply = Mock(side_effect=AssertionError('escrow must not write registry'))
    monkeypatch.setattr(registrar, 'apply_object_depth_evidence', apply)
    for depth in (-127., .25, -127.):
        result = step(scene, prepared=joint_evidence(item, depth))
        assert result['raw_combined_log_odds_evidence'] == depth
        assert result['combined_log_odds_evidence'] == max(-2., depth)
        assert result['applied_log_odds_evidence'] == 0.
        assert result['log_odds_after'] == 4.
    assert item.deferred_absence_evidence == [-2., .25, -2.]
    assert not item.retired
    np.testing.assert_array_equal(before.voxel_occupancy_log_odds,
                                  item.submap.snapshot().voxel_occupancy_log_odds)
    record = minimal_status_record({'objects': [{'object_depth_belief': result}]})
    assert json.loads(json.dumps(record))['objects'][0]['object_depth_belief'][
        'deferred_absence_evidence'] == [-2., .25, -2.]


def test_expiry_applies_sum_and_current_evidence_and_deletes_on_that_frame(scene):
    registrar, item = scene
    first = registered_step(scene, 2, [observation(9)])
    assert first.reassociation_hypotheses and not first.geometry_matches
    for index in (3, 4):
        pending = registered_step(scene, index, [])
        assert pending.reassociation_hypotheses
        assert registrar.registered_object(item.object_id).existence_log_odds == 4.
        assert not item.retired
    expired = registered_step(scene, 5, [])
    assert not expired.reassociation_hypotheses and not expired.geometry_matches
    result = item.object_depth_belief
    assert result['deferred_evidence_applied'] == 'hypothesis_ended_without_confirmation'
    assert result['deferred_evidence_applied_deltas'] == [-2.]*3
    assert result['applied_log_odds_evidence'] == -8.  # No second per-frame cap on the sum.
    assert result['log_odds_after'] == -4.
    assert result['deferred_absence_evidence'] == []
    assert item.retired and registrar.registered_object(item.object_id).retired


@pytest.mark.parametrize('ending,reason', [
    ('confirm', 'reassociation_confirmed'), ('direct', 'direct_association'),
])
@pytest.mark.parametrize('usable_geometry', [False, True])
def test_confirm_or_direct_match_discards_even_without_geometry_refresh(scene, ending, reason, usable_geometry):
    registrar, item = scene
    registrar.apply_object_depth_evidence(item.object_id, log_odds_evidence=-5.)
    registered_step(scene, 2, [observation(9)])
    update = registered_step(scene, 3, [observation(9 if ending == 'confirm' else 1)],
        confirmed_observation=usable_geometry, associated_reset_log_odds=4.)
    assert update.confirmed_reassociations if ending == 'confirm' else update.direct_matches
    result = item.object_depth_belief
    assert result['deferred_evidence_discarded'] == reason
    assert result['deferred_evidence_discarded_deltas'] == [-2.]
    assert result['deferred_evidence_applied'] is None
    assert result['deferred_absence_evidence'] == []
    assert registrar.registered_object(item.object_id).existence_log_odds == (4. if usable_geometry else -1.)
    assert not item.retired


@pytest.mark.parametrize('protection', [
    {'held': True}, {'directly_associated': True}, {'reassociation_confirmed': True},
    {'confirmed_observation': True},
])
def test_other_protection_never_evaluates_or_escrows(scene, monkeypatch, protection):
    registrar, item = scene
    def forbidden(*args, **kwargs):
        raise AssertionError('held/direct protection must not measure likelihood')
    monkeypatch.setattr('probabilistic_voxel_sg.runtime.node.evaluate_object_depth', forbidden)
    update_object_depth_belief(item, registrar, frame(), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=True, reassociation_hypothesis=True,
        confirmed_observation=protection.get('confirmed_observation', False),
        **{k: v for k, v in protection.items() if k != 'confirmed_observation'})
    assert item.deferred_absence_evidence == []
    assert registrar.registered_object(item.object_id).existence_log_odds == 4.


@pytest.mark.parametrize('depth,mask', [(.5, None), (0., None), (float('nan'), None),
                                      (1.5, np.ones((5, 5), bool))])
def test_occlusion_invalid_depth_and_foreground_share_ordinary_neutral_gate(scene, depth, mask):
    registrar, item = scene
    update_object_depth_belief(item, registrar, frame(depth), config=ObjectDepthBeliefConfig(),
        exclusion_mask=mask, protected=True, reassociation_hypothesis=True, confirmed_observation=False)
    assert item.deferred_absence_evidence == [0.]
    assert item.object_depth_belief['log_odds_evidence'] == 0.
    assert item.object_depth_belief['gate_reason'] != 'association_protection'
    assert registrar.registered_object(item.object_id).existence_log_odds == 4.


def test_gated_depth_observation_adds_neutral_escrow(scene):
    _, item = scene
    step(scene, prepared=joint_evidence(item, 0., gate='insufficient_visible_fraction'))
    assert item.deferred_absence_evidence == [0.]


def test_held_frame_keeps_prior_escrow_and_never_adds_its_own_likelihood(scene):
    registrar, item = scene
    step(scene)
    result = step(scene, held=True)
    assert item.deferred_absence_evidence == [-2.]
    assert result['log_odds_after'] == 4.
    result = step(scene, held=True, hypothesis=False)
    assert result['deferred_evidence_applied_deltas'] == [-2.]
    assert result['log_odds_evidence'] == 0.
    assert result['applied_log_odds_evidence'] == -2.
    assert registrar.registered_object(item.object_id).existence_log_odds == 2.


def test_release_matches_ordinary_depth_posterior_for_same_likelihood(scene):
    registrar, item = scene
    arguments = dict(config=ObjectDepthBeliefConfig(), exclusion_mask=None, confirmed_observation=False)
    update_object_depth_belief(item, registrar, frame(), protected=False, **arguments)
    ordinary = item.object_depth_belief.copy()
    registrar.apply_object_depth_evidence(item.object_id, log_odds_evidence=4.-ordinary['log_odds_after'])
    update_object_depth_belief(item, registrar, frame(), protected=True,
                              reassociation_hypothesis=True, **arguments)
    assert item.deferred_absence_evidence == [ordinary['combined_log_odds_evidence']]
    assert item.object_depth_belief['log_odds_after'] == 4.
    update_object_depth_belief(item, registrar, frame(0.), protected=False, **arguments)
    assert item.object_depth_belief['log_odds_after'] == pytest.approx(ordinary['log_odds_after'])
    assert item.object_depth_belief['probability_persisted'] == pytest.approx(ordinary['probability_persisted'])


@pytest.mark.parametrize('gate', [None, 'calibration_pending', 'anchor_calibration_pending'])
def test_expiry_releases_once_even_when_current_observation_is_gated(scene, gate):
    registrar, item = scene
    for _ in range(5):
        step(scene)
    result = step(scene, hypothesis=False, protected=False, observation_gate_reason=gate,
                  prepared=joint_evidence(item, 0., gate='no_valid_unoccluded_depth'))
    assert result['applied_log_odds_evidence'] == -10.
    assert result['log_odds_after'] == -registrar.config.maximum_absolute_log_odds
    assert item.retired and item.deferred_absence_evidence == []
    step(scene, hypothesis=False, protected=False)
    assert registrar.registered_object(item.object_id).existence_log_odds == -4.


@pytest.mark.parametrize('ready,prepared_gate', [(False, 'calibration_pending'),
                                              (True, 'anchor_calibration_pending')])
def test_calibration_pending_is_neutral_but_still_discards_on_direct_return(scene, ready, prepared_gate):
    registrar, item = scene
    bootstrap = SimpleNamespace(ready=ready, pause_anchor=Mock(), evaluate=Mock(return_value=None))
    prepared, gate = prepare_object_absence_evidence(item, bootstrap, frame(), None,
        objects={item.object_id: item}, protected=True, confirmed_observation=False,
        directly_associated=False, held=False, defer=True)
    assert prepared is None and gate == prepared_gate
    step(scene, observation_gate_reason=gate)
    assert item.deferred_absence_evidence == [0.]
    result = step(scene, observation_gate_reason=gate, hypothesis=False, directly_associated=True)
    assert result['deferred_evidence_discarded'] == 'direct_association'
    assert item.deferred_absence_evidence == []
    assert registrar.registered_object(item.object_id).existence_log_odds == 4.


def test_calibrated_hypothesis_uses_same_anchor_evaluation_as_unprotected(scene):
    _, item = scene
    prepared = joint_evidence(item)
    bootstrap = SimpleNamespace(ready=True, pause_anchor=Mock(), evaluate=Mock(return_value=prepared))
    mask = np.zeros((5, 5), bool)
    objects = {item.object_id: item}
    for protected in (False, True):
        result, gate = prepare_object_absence_evidence(item, bootstrap, frame(), mask,
            objects=objects, protected=protected, confirmed_observation=False,
            directly_associated=False, held=False, defer=protected)
        assert result is prepared and gate is None
        args, kwargs = bootstrap.evaluate.call_args
        assert args[0] is item and args[2] is mask and kwargs['objects'] is objects
    assert bootstrap.evaluate.call_count == 2
    step(scene, prepared=result)
    assert item.deferred_absence_evidence == [-2.]


def test_disabled_config_keeps_legacy_freeze_and_json_toggle(tmp_path, scene):
    path = Path(__file__).resolve().parents[2]/'configs/belief/object_depth_belief.json'
    payload = json.loads(path.read_text())
    assert ObjectDepthBeliefConfig.from_json(path).defer_reassociation_absence_evidence is True
    payload['defer_reassociation_absence_evidence'] = False
    config_path = tmp_path/'off.json'
    config_path.write_text(json.dumps(payload))
    config = ObjectDepthBeliefConfig.from_json(config_path)
    assert config.to_dict()['defer_reassociation_absence_evidence'] is False
    result = step(scene, config=config)
    assert result['gate_reason'] == 'associated_or_held'
    assert scene[1].deferred_absence_evidence == []
    assert result['log_odds_after'] == 4.
    step(scene)
    result = step(scene, config=config)
    assert result['deferred_evidence_discarded'] == 'disabled'


@pytest.mark.parametrize('invalid', [0, 1, 'false', None])
def test_config_rejects_non_boolean_toggle(invalid):
    with pytest.raises(ValueError, match='must be a boolean'):
        ObjectDepthBeliefConfig(defer_reassociation_absence_evidence=invalid)


def test_shadow_escrow_never_updates_or_retires_live_object(scene):
    registrar, item = scene
    shadow = {item.object_id: 4.}
    for _ in range(4):
        step(scene, shadow_log_odds=shadow)
    assert item.deferred_absence_evidence == []
    assert item.shadow_deferred_absence_evidence == [-2.]*4
    result = step(scene, hypothesis=False, protected=False, shadow_log_odds=shadow)
    assert result['deferred_evidence_applied_deltas'] == [-2.]*4
    assert shadow[item.object_id] == -4.
    assert registrar.registered_object(item.object_id).existence_log_odds == 4.
    assert not item.retired
