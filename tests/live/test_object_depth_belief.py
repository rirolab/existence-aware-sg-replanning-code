"""Object-level depth updates and live lifecycle without ROS or fitted data."""
from dataclasses import replace
import json
import math
from types import SimpleNamespace
from pathlib import Path

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.object_belief import (
    ObjectDepthBeliefConfig, ObjectDepthParameters, evaluate_object_depth,
)
from probabilistic_voxel_sg.mapping.registry import MovableObjectCandidateRegistrar, MovableObjectObservation
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.runtime.node import LiveObjectGeometry, update_object_depth_belief
from probabilistic_voxel_sg.runtime.status_log import minimal_status_record


def observation(track=1):
    return MovableObjectObservation(track, 'box', np.array([0., 0., 1.]),
                                    (0, 0, 4, 4), .9, .9, .9,
                                    np.array([1., 0.]), 1.)


def setup_object():
    registrar = MovableObjectCandidateRegistrar(['box'], freeze_registered_existence=True)
    for index in range(2):
        update = registrar.update(frame_index=index, timestamp_s=index*.1,
                                  observations=[observation()])
    object_id = update.promotions[0].object_id
    submap = ObjectSubmap(object_id, 'box', voxel_size_m=.02)
    for index in range(3):
        submap.integrate_surface(np.array([[0., 0., 1.]]), np.zeros((1, 3), dtype=np.uint8),
                                 np.eye(4), sequence_id=index)
    item = LiveObjectGeometry(object_id, 'box', submap, np.zeros(3), 1, 1, .1)
    return registrar, item


def frame(depth=1., rgb=0):
    return RGBDFrame(np.full((5, 5, 3), rgb, np.uint8), np.full((5, 5), depth, np.float32),
                     CameraIntrinsics(10., 10., 2., 2., 5, 5), CameraPose.identity(), .2, 'camera')


def evaluate(item, depth=1., config=None, mask=None, rgb=0):
    return evaluate_object_depth(item.submap.snapshot(), frame(depth, rgb), T_world_object=item.pose(),
                                 exclusion_mask=mask, config=config or ObjectDepthBeliefConfig())


def update_depth(registrar, item, depth=1., **kwargs):
    update_object_depth_belief(item, registrar, frame(depth), config=ObjectDepthBeliefConfig(),
                              exclusion_mask=None, protected=False, confirmed_observation=False,
                              **kwargs)


def test_matching_depth_increases_and_background_decreases_object_belief():
    registrar, item = setup_object()
    initial = registrar.registered_object(item.object_id).existence_log_odds
    snapshot = item.submap.snapshot()
    update_depth(registrar, item)
    increased = registrar.registered_object(item.object_id).existence_log_odds
    assert increased > initial
    frozen = item.empirical_reference_snapshot
    update_depth(registrar, item, 1.5)
    assert registrar.registered_object(item.object_id).existence_log_odds < increased
    assert item.empirical_reference_snapshot is frozen
    np.testing.assert_array_equal(snapshot.voxel_occupancy_log_odds,
                                  item.submap.snapshot().voxel_occupancy_log_odds)
    assert item.submap.active_voxel_count == snapshot.voxel_count


def test_log_odds_update_matches_normalized_bayes_posterior():
    registrar, item = setup_object()
    before = registrar.registered_object(item.object_id).existence_probability
    evidence = evaluate(item, 1.05)
    a = math.exp(evidence.log_likelihood_persisted) * before
    b = math.exp(evidence.log_likelihood_removed) * (1.-before)
    update_depth(registrar, item, 1.05)
    assert registrar.registered_object(item.object_id).existence_probability == pytest.approx(a/(a+b))


@pytest.mark.parametrize('depth', [.5, 0., float('nan'), 3.5])
def test_occlusion_invalid_and_sensor_range_hold_belief(depth):
    registrar, item = setup_object()
    before = registrar.registered_object(item.object_id).existence_log_odds
    update_depth(registrar, item, depth)
    assert registrar.registered_object(item.object_id).existence_log_odds == before
    assert item.object_depth_belief['gate_reason'] == 'no_valid_unoccluded_depth'
    assert not item.retired


def test_excluded_pixels_and_low_coverage_are_neutral():
    _, item = setup_object()
    assert evaluate(item, mask=np.ones((5, 5), bool)).log_odds_evidence == 0.
    assert evaluate(item, config=replace(ObjectDepthBeliefConfig(), minimum_valid_pixels=2)).gate_reason == 'insufficient_coverage'


def test_rgb_is_not_part_of_depth_likelihood():
    _, item = setup_object()
    assert evaluate(item, rgb=0) == evaluate(item, rgb=255)


def test_associated_frames_do_not_compute_or_update_existence(monkeypatch):
    registrar, item = setup_object()
    before = registrar.registered_object(item.object_id).existence_log_odds
    def forbidden(*args, **kwargs):
        raise AssertionError('associated object must not compute depth likelihood')
    monkeypatch.setattr('probabilistic_voxel_sg.runtime.node.evaluate_object_depth', forbidden)
    monkeypatch.setattr(registrar, '_observation_evidence', forbidden)
    for index in range(2, 6):
        result = registrar.update(frame_index=index, timestamp_s=index*.1, observations=[observation()])
        assert item.object_id in result.missing_evidence_hold_object_ids
        update_object_depth_belief(item, registrar, frame(1.5), config=ObjectDepthBeliefConfig(),
                                  exclusion_mask=None, protected=True, confirmed_observation=True)
        assert registrar.registered_object(item.object_id).existence_log_odds == before
    assert item.empirical_reference_snapshot is None
    assert item.object_depth_belief['gate_reason'] == 'associated_or_held'


def test_repeated_removal_retires_whole_object_without_erasing_reference():
    registrar, item = setup_object()
    snapshot = item.submap.snapshot()
    for _ in range(4):
        update_depth(registrar, item, 1.5)
    assert item.retired
    assert registrar.registered_object(item.object_id).retired
    assert registrar.registered_object(item.object_id).existence_log_odds < -2.2
    assert item.geometry_update_reason == 'retired_after_object_depth_absence'
    assert item.empirical_reference_snapshot.voxel_count == snapshot.voxel_count
    np.testing.assert_array_equal(snapshot.voxel_occupancy_log_odds,
                                  item.submap.snapshot().voxel_occupancy_log_odds)


def test_tentative_or_held_pause_keeps_frozen_episode():
    registrar, item = setup_object()
    update_depth(registrar, item, 1.5)
    frozen = item.empirical_reference_snapshot
    before = registrar.registered_object(item.object_id).existence_log_odds
    update_object_depth_belief(item, registrar, frame(.5), config=ObjectDepthBeliefConfig(),
                              exclusion_mask=None, protected=True, confirmed_observation=False)
    assert item.empirical_reference_snapshot is frozen
    assert registrar.registered_object(item.object_id).existence_log_odds == before


def test_likelihood_floor_bounds_removal_evidence_and_keeps_finite_values():
    config = ObjectDepthBeliefConfig()
    for delta in (-2.5, -.5, 0., .07):
        pr, rm = config.log_likelihoods(delta, 'box_1', 'box')
        assert math.isfinite(pr) and math.isfinite(rm)
        assert pr - rm >= -config.maximum_change_evidence_nats - 1e-12


def test_per_object_calibration_override_and_variance_sum(tmp_path):
    payload = json.loads((Path(__file__).resolve().parents[2] / 'configs/belief/object_depth_belief.json').read_text())
    payload['object_parameters'] = {'box': {'zero_point_m': .02}, 'box_1': {'observation_variance_m2': .002}}
    path = tmp_path / 'config.json'
    path.write_text(json.dumps(payload))
    config = ObjectDepthBeliefConfig.from_json(path)
    assert config.fit_status == 'provisional_not_fitted'
    assert config.parameters_for('other', 'box').zero_point_m == .02
    assert config.parameters_for('box_1', 'box').observation_variance_m2 == .002
    p = config.parameters_for('box_1', 'box')
    assert p.zero_point_variance_m2 == .0001
    # The normal peak depends on the sum of the two uncertainty terms.
    config2 = replace(config, parameters=ObjectDepthParameters(0., .0005, .0005), object_parameters=None)
    assert config2.log_likelihoods(0., 'other', 'other') == pytest.approx(ObjectDepthBeliefConfig().log_likelihoods(0., 'other', 'other'))


@pytest.mark.parametrize('kwargs', [
    {'observation_variance_m2': 0.}, {'zero_point_variance_m2': -1.}, {'zero_point_m': float('nan')},
])
def test_rejects_invalid_depth_parameters(kwargs):
    with pytest.raises(ValueError):
        ObjectDepthParameters(**kwargs)


def test_minimal_logging_preserves_depth_evidence_and_unfitted_policy():
    record = minimal_status_record({'object_absence_policy': ObjectDepthBeliefConfig().to_dict(),
                                   'objects': [{'object_depth_belief': {'gate_reason': 'updated', 'log_odds_evidence': -1.}}]})
    assert record['object_absence_policy']['fit_status'] == 'provisional_not_fitted'
    assert record['objects'][0]['object_depth_belief']['log_odds_evidence'] == -1.


def test_median_is_per_unique_reference_ray_not_mean_of_voxel_scores():
    from types import SimpleNamespace
    points = np.array([[0., 0., 1.], [.2, 0., 1.], [-.2, 0., 1.], [0., 0., 1.2]])
    snapshot = SimpleNamespace(object_id='box_1', label='box',
                               reference_points_world=lambda _: points)
    observed = frame()
    # Three unique rays: residuals 0, 0, -1. The rear duplicate on the
    # centre pixel is self-occluded, so the object's median is exactly 0.
    depth = observed.depth_m.copy()
    depth[2, 4] = 2.
    observed = replace(observed, depth_m=depth)
    result = evaluate_object_depth(snapshot, observed, T_world_object=np.eye(4),
                                   exclusion_mask=None, config=ObjectDepthBeliefConfig())
    assert result.projected_pixel_count == 3
    assert result.valid_pixel_count == 3
    assert result.coverage == .75
    assert result.residual_median_m == 0.
    assert result.log_odds_evidence > 0.


def test_reactivation_starts_fresh_episode_then_associated_existence_is_frozen():
    registrar, item = setup_object()
    for _ in range(4):
        update_depth(registrar, item, 1.5)
    assert item.retired
    for index in (2, 3):
        result = registrar.update(frame_index=index, timestamp_s=index*.1, observations=[observation()])
    assert result.reactivated_object_ids == (item.object_id,)
    before = registrar.registered_object(item.object_id).existence_log_odds
    assert before > 0.
    registrar.update(frame_index=4, timestamp_s=.4, observations=[observation()])
    assert registrar.registered_object(item.object_id).existence_log_odds == before


def test_measurement_for_future_fitting_does_not_compute_likelihood(monkeypatch):
    from probabilistic_voxel_sg.mapping.object_belief import measure_object_depth
    _, item = setup_object()
    def forbidden(*args, **kwargs):
        raise AssertionError('measurement collection must not compute likelihood')
    monkeypatch.setattr(ObjectDepthBeliefConfig, 'log_likelihoods', forbidden)
    result = measure_object_depth(item.submap.snapshot(), frame(), T_world_object=item.pose(),
                                  exclusion_mask=None, config=ObjectDepthBeliefConfig())
    assert result.gate_reason == 'updated'
    assert result.residual_median_m == pytest.approx(0., abs=.02)
    assert 'log_odds_evidence' not in result.to_dict()


@pytest.mark.parametrize('log_odds,evidence,expected', [
    (-3., 0., False), (-3., 1., False), (-2.2, -1., False), (-3., -1., True),
])
def test_object_removal_requires_fresh_negative_evidence(log_odds, evidence, expected):
    from probabilistic_voxel_sg.mapping.object_belief import should_remove_object
    assert should_remove_object(log_odds, evidence, deletion_log_odds=-2.2) is expected


def test_missing_episode_freezes_pose_as_well_as_map():
    registrar, item = setup_object()
    update_depth(registrar,item,1.)
    pose=item.object_belief_reference_pose.copy()
    previous=item.object_depth_belief['log_odds_evidence']
    item.position_world_m[2] += .2
    update_depth(registrar,item,1.)
    np.testing.assert_array_equal(item.object_belief_reference_pose,pose)
    assert item.object_depth_belief['log_odds_evidence']==pytest.approx(previous)
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),
        exclusion_mask=None,protected=True,confirmed_observation=False)
    np.testing.assert_array_equal(item.object_belief_reference_pose,pose)
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),
        exclusion_mask=None,protected=True,confirmed_observation=True)
    assert item.object_belief_reference_pose is None


def test_partial_foreground_blocks_remaining_six_cm_residual():
    from types import SimpleNamespace
    from probabilistic_voxel_sg.mapping.object_belief.depth_observation import measure_object_depth
    points=np.column_stack(((np.arange(5)-2)/10,np.zeros(5),np.ones(5)))
    snapshot=SimpleNamespace(object_id='box',reference_points_world=lambda transform:points)
    base=frame(.8);depth=base.depth_m.copy();depth[2,4]=.94
    current=replace(base,depth_m=depth)
    observed=measure_object_depth(snapshot,current,T_world_object=np.eye(4),exclusion_mask=None,
        config=ObjectDepthBeliefConfig())
    assert observed.occluded_pixel_count==4 and observed.valid_pixel_count==1
    assert observed.residual_median_m==pytest.approx(.06,abs=1e-6)
    assert observed.gate_reason=='object_occluded'
    assert observed.occluded_fraction==pytest.approx(.8)
    background=measure_object_depth(snapshot,frame(1.5),T_world_object=np.eye(4),exclusion_mask=None,
        config=ObjectDepthBeliefConfig())
    assert background.gate_reason=='updated' and background.occluded_fraction==0.


def test_gated_depth_observation_is_neutral():
    registrar,item=setup_object()
    before=registrar.registered_object(item.object_id).existence_log_odds
    depth=evaluate(item,.5)
    for _ in range(8):
        update_object_depth_belief(item,registrar,frame(.5),config=ObjectDepthBeliefConfig(),
            exclusion_mask=None,protected=False,confirmed_observation=False,
            prepared_evidence=(depth,{'object_id':item.object_id}))
    assert registrar.registered_object(item.object_id).existence_log_odds==before
    assert not item.retired
    assert item.object_depth_belief['log_odds_evidence']==0.


def test_foreground_mask_majority_blocks_without_moving_reference():
    registrar,item=setup_object()
    update_depth(registrar,item)
    reference=item.empirical_reference_snapshot
    pose=item.object_belief_reference_pose.copy()
    before=registrar.registered_object(item.object_id).existence_log_odds
    gated=evaluate(item,mask=np.ones((5,5),bool))
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),
        exclusion_mask=None,protected=False,confirmed_observation=False,prepared_evidence=(gated,{}))
    assert registrar.registered_object(item.object_id).existence_log_odds==before
    assert item.empirical_reference_snapshot is reference
    np.testing.assert_array_equal(item.object_belief_reference_pose,pose)


def test_prepared_evidence_bypasses_a_fresh_measurement(monkeypatch):
    registrar,item=setup_object()
    initial=registrar.registered_object(item.object_id).existence_log_odds
    d=replace(evaluate(item),log_odds_evidence=.2)
    def forbidden(*a,**k):raise AssertionError('fresh measurement executed')
    monkeypatch.setattr('probabilistic_voxel_sg.runtime.node.evaluate_object_depth',forbidden)
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),exclusion_mask=None,
        protected=False,confirmed_observation=False,prepared_evidence=(d,{'visible_cells':12}))
    assert registrar.registered_object(item.object_id).existence_log_odds==pytest.approx(initial+.2)
    assert item.object_depth_belief['visibility']=={'visible_cells':12}


@pytest.mark.parametrize('depth_g,expected',[(-30.,-4.),(-3.,-3.),(5.,5.)])
def test_lower_bound_limits_only_strong_negative_evidence(depth_g,expected):
    registrar,item=setup_object()
    d=replace(evaluate(item),log_odds_evidence=depth_g)
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),exclusion_mask=None,
        protected=False,confirmed_observation=False,prepared_evidence=(d,{}),minimum_combined_evidence_nats=-4.)
    assert item.object_depth_belief['log_odds_evidence']==depth_g
    assert item.object_depth_belief['raw_combined_log_odds_evidence']==depth_g
    assert item.object_depth_belief['combined_log_odds_evidence']==expected


@pytest.mark.parametrize('bound,expected_scores', [(-4., (0., -4.)), (-2., (2., 0., -2., -4.))])
def test_strong_removal_from_initial_four_respects_lower_bound(bound, expected_scores):
    registrar,item=setup_object()
    initial=registrar.registered_object(item.object_id).existence_log_odds
    registrar.apply_object_depth_evidence(item.object_id,log_odds_evidence=4.-initial)
    d=replace(evaluate(item),log_odds_evidence=-25.)
    for i,expected in enumerate(expected_scores):
        update_object_depth_belief(item,registrar,replace(frame(),timestamp_s=.2+i*.1),
            config=ObjectDepthBeliefConfig(),exclusion_mask=None,protected=False,confirmed_observation=False,
            prepared_evidence=(d,{}),minimum_combined_evidence_nats=bound)
        assert registrar.registered_object(item.object_id).existence_log_odds==expected
        assert item.retired==(i==len(expected_scores)-1)


def test_blocked_depth_keeps_log_odds_with_lower_bound():
    registrar,item=setup_object();before=registrar.registered_object(item.object_id).existence_log_odds
    d=replace(evaluate(item),gate_reason='insufficient_visible_fraction',log_odds_evidence=0.)
    update_object_depth_belief(item,registrar,frame(),config=ObjectDepthBeliefConfig(),exclusion_mask=None,
        protected=False,confirmed_observation=False,prepared_evidence=(d,{}),minimum_combined_evidence_nats=-4.)
    assert registrar.registered_object(item.object_id).existence_log_odds==before
    assert item.object_depth_belief['combined_log_odds_evidence']==0.


def test_confirmed_association_reinitializes_object_belief_without_touching_voxels(monkeypatch):
    registrar, item = setup_object()
    current = registrar.registered_object(item.object_id).existence_log_odds
    registrar.apply_object_depth_evidence(item.object_id, log_odds_evidence=-1.-current)
    before = item.submap.snapshot()
    monkeypatch.setattr('probabilistic_voxel_sg.runtime.node.evaluate_object_depth',
        lambda *a, **k: (_ for _ in ()).throw(AssertionError('reset is not a likelihood evaluation')))
    update_object_depth_belief(item, registrar, frame(), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=True, confirmed_observation=True,
        associated_reset_log_odds=4.)
    posterior = item.object_depth_belief
    assert registrar.registered_object(item.object_id).existence_log_odds == 4.
    assert posterior['log_odds_before'] == pytest.approx(-1.)
    assert posterior['log_odds_after'] == 4.
    assert posterior['probability_persisted'] == pytest.approx(1/(1+np.exp(-4)))
    assert posterior['gate_reason'] == 'confirmed_association_reset'
    assert posterior['existence_reinitialized'] is True
    assert posterior['reinitialization_log_odds_delta'] == pytest.approx(5.)
    assert posterior['log_odds_evidence'] == 0.
    np.testing.assert_array_equal(before.voxel_indices_object, item.submap.snapshot().voxel_indices_object)
    np.testing.assert_array_equal(before.voxel_occupancy_log_odds, item.submap.snapshot().voxel_occupancy_log_odds)


@pytest.mark.parametrize('confirmed,held,reason', [
    (False, False, 'association_protection'),
    (False, True, 'held_protection'),
    (True, True, 'held_protection'),
])
def test_tentative_and_held_protection_never_reset_existence(confirmed, held, reason):
    registrar, item = setup_object()
    before = registrar.registered_object(item.object_id).existence_log_odds
    registrar.apply_object_depth_evidence(item.object_id, log_odds_evidence=-1.-before)
    item.empirical_reference_snapshot = item.submap.snapshot()
    reference = item.empirical_reference_snapshot
    update_object_depth_belief(item, registrar, frame(), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=True, confirmed_observation=confirmed,
        held=held, associated_reset_log_odds=4.)
    assert registrar.registered_object(item.object_id).existence_log_odds == pytest.approx(-1.)
    assert item.object_depth_belief['gate_reason'] == reason
    assert not item.object_depth_belief['existence_reinitialized']
    assert item.empirical_reference_snapshot is reference


def test_shadow_association_reset_does_not_change_live_belief_and_retired_object_stays_retired():
    registrar, item = setup_object()
    before = registrar.registered_object(item.object_id).existence_log_odds
    shadow = {item.object_id: -1.}
    update_object_depth_belief(item, registrar, frame(), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=True, confirmed_observation=True,
        associated_reset_log_odds=4., shadow_log_odds=shadow)
    assert shadow[item.object_id] == 4.
    assert registrar.registered_object(item.object_id).existence_log_odds == before
    assert item.object_depth_belief['mode'] == 'shadow'
    item.retired = True
    update_object_depth_belief(item, registrar, frame(), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=True, confirmed_observation=True, associated_reset_log_odds=4.)
    assert item.retired
    assert item.object_depth_belief['gate_reason'] == 'retired'
    assert registrar.registered_object(item.object_id).existence_log_odds == before


def test_held_missing_object_freezes_existence_until_release():
    registrar, item = setup_object()
    update_depth(registrar, item)  # Capture a reference before the object disappears.
    before = registrar.registered_object(item.object_id).existence_log_odds
    for _ in range(5):
        update_object_depth_belief(item, registrar, frame(1.5), config=ObjectDepthBeliefConfig(),
            exclusion_mask=None, protected=True, confirmed_observation=False,
            held=True, associated_reset_log_odds=4.)
        assert registrar.registered_object(item.object_id).existence_log_odds == before
        assert item.object_depth_belief['log_odds_evidence'] == 0.
        assert item.object_depth_belief['gate_reason'] == 'held_protection'
        assert not item.retired
    update_object_depth_belief(item, registrar, frame(1.5), config=ObjectDepthBeliefConfig(),
        exclusion_mask=None, protected=False, confirmed_observation=False,
        held=False, associated_reset_log_odds=4.)
    assert registrar.registered_object(item.object_id).existence_log_odds < before
