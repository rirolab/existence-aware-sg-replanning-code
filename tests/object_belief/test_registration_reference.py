from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.object_belief.registration_reference import RegistrationReferenceBuffer
from probabilistic_voxel_sg.mapping.object_belief.reference_config import ReferenceConfig
from probabilistic_voxel_sg.mapping.object_belief.reference_runtime import normal_association_candidate
from probabilistic_voxel_sg.mapping.registry import (
    MovableObjectCandidateRegistrar, MovableObjectObservation, load_candidate_registration_config,
)
from test_gaussian_common import make_runtime
from probabilistic_voxel_sg.runtime.node import LiveObjectGeometry, update_object_depth_belief


def sample(i, *, position_offset=0.):
    frame = RGBDFrame(np.full((64, 64, 3), 128, np.uint8), np.ones((64, 64), np.float32),
                      CameraIntrinsics(100, 100, 32, 32, 64, 64), CameraPose.identity(),
                      3. + i * .7, 'camera')
    mask = np.zeros((64, 64), bool)
    mask[16:48, 16:48] = True
    y, x = np.where(mask)
    points = np.column_stack(((x - 32) / 100 + position_offset, (y - 32) / 100, np.ones(len(x))))
    obs = SimpleNamespace(label='cup', track_id=2, mask=mask)
    cloud = SimpleNamespace(points_world=points, colors_rgb=frame.rgb[y, x])
    return frame, {2: (obs, cloud)}


def update(i, *, promote=False, present=True):
    return SimpleNamespace(frame_index=i, candidate_matches=((2, 7),) if present else (),
                           candidates=() if promote else (SimpleNamespace(candidate_id=7),),
                           promotions=(SimpleNamespace(candidate_id=7, object_id='new-cup'),) if promote else ())


def test_two_candidate_detections_promote_active_geometry_and_paired_anchor(tmp_path):
    runtime, _, _, excluded, _ = make_runtime(tmp_path)
    buffer = RegistrationReferenceBuffer(runtime.config, {'cup': .01})
    f, records = sample(0)
    assert buffer.observe(update(0), records, f, trusted_by_track_id={2: True}) == {}
    assert buffer.pending[7].submap.active_voxel_count == 0
    f, records = sample(1)
    seed = buffer.observe(update(1, promote=True), records, f, trusted_by_track_id={2: True})['new-cup']
    assert seed.submap.active_voxel_count > 0
    assert seed.tracker.count == 2
    assert seed.tracker.anchor.timestamp_s == f.timestamp_s
    assert buffer.pending == {}
    assert not runtime.publication_ready('new-cup')
    seed.submap.object_id = 'new-cup'
    runtime.adopt_registration_reference('new-cup', seed)
    assert runtime.publication_ready('new-cup')
    assert runtime._runtime_anchors['new-cup'].required_frames == 3
    anchor = runtime.runtime_anchor('new-cup')
    assert anchor.snapshot.object_id == anchor.image.object_id == 'new-cup'
    assert runtime._anchor_parameters['new-cup'] == runtime.parameters
    # Capture frame supplies no evidence. Future missing RGB-D can delete it.
    runtime.process_frame(f, excluded, frame_index=1)
    assert 'new-cup' not in runtime._current
    removed = replace(f, timestamp_s=f.timestamp_s + .7, depth_m=np.full_like(f.depth_m, 1.3))
    runtime.process_frame(removed, excluded, frame_index=2)
    d, _ = runtime._current['new-cup']
    assert d.gate_reason == 'updated'
    assert d.log_odds_evidence < -2
    before = anchor.snapshot.reference_points_object.copy()
    seed.submap.integrate_surface(records[2][1].points_world + .2, records[2][1].colors_rgb,
                                 seed.pose(), sequence_id=3)
    np.testing.assert_array_equal(anchor.snapshot.reference_points_object, before)


@pytest.mark.parametrize('break_kind', ['untrusted', 'missing', 'motion', 'mask_change'])
def test_broken_candidate_stability_cannot_publish_on_promotion(tmp_path, break_kind):
    runtime, _, _, _, _ = make_runtime(tmp_path)
    buffer = RegistrationReferenceBuffer(runtime.config, {'cup': .01})
    f, records = sample(0)
    buffer.observe(update(0), records, f, trusted_by_track_id={2: True})
    if break_kind in {'untrusted', 'missing'}:
        f, records = sample(1)
        buffer.observe(update(1, present=break_kind != 'missing'), records, f, trusted_by_track_id={2: False})
    f, records = sample(2, position_offset=.03 if break_kind == 'motion' else 0.)
    if break_kind == 'mask_change':
        records[2][0].mask[16:40] = False
    seed = buffer.observe(update(2, promote=True), records, f, trusted_by_track_id={2: True})['new-cup']
    runtime.adopt_registration_reference('new-cup', seed)
    assert seed.tracker.count == 1
    assert not runtime.publication_ready('new-cup')


@pytest.mark.parametrize('gate', ['held', 'robot_overlap', 'human_overlap', 'valid_depth_pixels', 'detector_score'])
def test_candidate_trust_retains_foreground_held_depth_and_score_gates(gate):
    values = dict(active_voxels=1, detector_score=.9, held=False, robot_overlap=0., human_overlap=0., valid_depth_pixels=100)
    assert normal_association_candidate(**values)
    values[gate] = {'held': True, 'robot_overlap': .001, 'human_overlap': .001,
                    'valid_depth_pixels': 15, 'detector_score': .44}[gate]
    assert not normal_association_candidate(**values)


def test_expired_candidate_geometry_is_released():
    buffer = RegistrationReferenceBuffer(ReferenceConfig(), {'cup': .01})
    f, records = sample(0)
    buffer.observe(update(0), records, f, trusted_by_track_id={2: True})
    f, records = sample(1)
    empty = SimpleNamespace(frame_index=1, candidates=(), promotions=(), candidate_matches=())
    buffer.observe(empty, records, f, trusted_by_track_id={})
    assert not buffer.pending


def test_slow_candidate_captures_current_promotion_frame_instead_of_old_rgb(tmp_path):
    runtime, _, _, _, _ = make_runtime(tmp_path)
    buffer = RegistrationReferenceBuffer(runtime.config, {'cup': .01})
    for i in range(4):
        frame, records = sample(i)
        seeds = buffer.observe(update(i, promote=i == 3), records, frame,
                               trusted_by_track_id={2: True})
        if i < 3:
            assert buffer.pending[7].tracker.anchor is None
        else:
            assert seeds['new-cup'].tracker.anchor.timestamp_s == frame.timestamp_s


def test_real_registrar_and_reference_complete_on_same_second_detection(tmp_path):
    runtime, _, _, excluded, _ = make_runtime(tmp_path)
    registrar = MovableObjectCandidateRegistrar(movable_labels=('cup',),
        config=load_candidate_registration_config('configs/registration/candidate_policy.yaml'),
        freeze_registered_existence=True)
    buffer = RegistrationReferenceBuffer(runtime.config, {'cup': .01})
    for i in range(2):
        f, records = sample(i)
        position = np.median(records[2][1].points_world, axis=0)
        obs = MovableObjectObservation(2, 'cup', position, (16, 16, 48, 48), .83, .9, 1.,
                                      median_depth_m=1.)
        result = registrar.update(frame_index=i, timestamp_s=f.timestamp_s, observations=[obs])
        seeds = buffer.observe(result, records, f, trusted_by_track_id={2: True})
        if i == 0:
            assert not result.promotions and not seeds
        else:
            assert len(result.promotions) == 1
            key = result.promotions[0].object_id
            runtime.adopt_registration_reference(key, seeds[key])
            assert runtime.publication_ready(key)
            assert runtime.runtime_anchor(key).timestamp_s == f.timestamp_s
            assert runtime.runtime_anchor(key).snapshot.voxel_count > 0
    # A present object gets positive evidence; a foreground-occluded one
    # counts as unseen (strongest per-frame absence evidence); invalid depth
    # supplies none.
    runtime.process_frame(replace(f, timestamp_s=5.), excluded, frame_index=3)
    d, _ = runtime._current[key]
    assert d.log_odds_evidence > 0
    for depth, expected in ((.7, runtime.policy['minimum_combined_evidence_nats']), (float('nan'), 0.)):
        runtime.process_frame(replace(f, timestamp_s=6. if depth == .7 else 7.,
            depth_m=np.full_like(f.depth_m, depth)), excluded, frame_index=4)
        d, _ = runtime._current[key]
        assert d.log_odds_evidence == expected
    seed = seeds[key]
    item = LiveObjectGeometry(key, 'cup', seed.submap, seed.pose()[:3, 3].copy(), 2, 1, f.timestamp_s,
                              reference_required_for_publication=True)
    runtime.initialize_belief(key, registrar)
    for i, expected in enumerate((2., 0., -2., -4.), start=8):
        removed = replace(f, timestamp_s=float(i), depth_m=np.full_like(f.depth_m, 1.3))
        runtime.process_frame(removed, excluded, frame_index=i)
        update_object_depth_belief(item, registrar, removed, config=runtime.depth_config,
            exclusion_mask=excluded, protected=False, confirmed_observation=False,
            prepared_evidence=runtime._current[key], minimum_combined_evidence_nats=-2.)
        assert registrar.registered_object(key).existence_log_odds == expected
        assert item.retired == (i == 11)
