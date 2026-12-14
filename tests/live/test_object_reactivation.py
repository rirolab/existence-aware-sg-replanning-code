"""Deletion retires geometry; confirmed reappearance rebuilds the same identity."""

from dataclasses import replace

import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.registry import (
    CandidateRegistrationConfig, MovableObjectCandidateRegistrar, MovableObjectObservation,
)
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.runtime.node import (
    LiveObjectGeometry, archive_reactivated_geometry, retire_deleted_geometry,
)
from probabilistic_voxel_sg.scene_graph import finalize_world_geometry


def observation(track=1, **changes):
    result = MovableObjectObservation(
        track, 'purple onion', np.array([0., 0., 1.]), (10, 10, 30, 30),
        .9, .9, .9, np.array([1., 0.]), 1.,
    )
    return replace(result, **changes)


def setup_object():
    registrar = MovableObjectCandidateRegistrar(['purple onion'])
    for frame in range(2):
        update = registrar.update(frame_index=frame, timestamp_s=frame*.1,
                                  observations=[observation()])
    object_id = update.promotions[0].object_id
    submap = ObjectSubmap(object_id, 'purple onion', voxel_size_m=.02)
    for frame in range(3):
        submap.integrate_surface(np.array([[0., 0., 1.]]),
                                 np.zeros((1, 3), dtype=np.uint8), np.eye(4), sequence_id=frame)
    item = LiveObjectGeometry(object_id, 'purple onion', submap,
                              np.zeros(3), 1, 1, .1)
    assert item.submap.active_voxel_count == 1
    return registrar, object_id, item


def delete(registrar, object_id, item):
    registrar.apply_voxel_evidence(object_id, log_odds_evidence=-12.)
    assert retire_deleted_geometry(item, registrar, active_probability=.7, voxel_evidence=-1.)
    assert item.retired
    assert registrar.registered_object(object_id).retired


@pytest.mark.parametrize('track', [1, 9])
def test_deleted_object_requires_confirmation_even_when_tracker_id_is_unchanged(track):
    registrar, object_id, item = setup_object()
    before = registrar.registered_object(object_id)
    delete(registrar, object_id, item)
    returned = observation(track, position_world_m=np.array([.3, 0., 1.]))
    pending = registrar.update(frame_index=2, timestamp_s=.2, observations=[returned])
    assert not pending.geometry_matches
    assert not pending.promotions
    assert not pending.reactivated_object_ids
    assert registrar.registered_object(object_id).existence_probability < .7
    np.testing.assert_array_equal(registrar.registered_object(object_id).dino_prototype,
                                  before.dino_prototype)
    assert not registrar.commit_registered_memory(object_id, returned,
                                                   position_world_m=returned.position_world_m)
    confirmed = registrar.update(frame_index=3, timestamp_s=.3, observations=[returned])
    assert confirmed.reactivated_object_ids == (object_id,)
    assert confirmed.geometry_matches == ((track, object_id),)
    assert not confirmed.promotions
    assert len(registrar.registered_objects()) == 1
    assert not registrar.registered_object(object_id).retired
    assert registrar.registered_object(object_id).existence_probability >= .85
    assert registrar.commit_registered_memory(object_id, returned,
                                               position_world_m=returned.position_world_m)
    np.testing.assert_array_equal(registrar.registered_object(object_id).position_world_m,
                                  returned.position_world_m)


@pytest.mark.parametrize('changes', [
    dict(position_world_m=None, median_depth_m=None),
    dict(depth_quality=0.),
    dict(detection_confidence=.2),
])
def test_bad_observations_never_reactivate_or_duplicate_identity(changes):
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    for frame in range(2, 8):
        update = registrar.update(frame_index=frame, timestamp_s=frame*.1,
                                  observations=[observation(**changes)])
        assert not update.geometry_matches
        assert not update.promotions
    assert registrar.registered_object(object_id).retired
    assert len(registrar.registered_objects()) == 1


def test_identity_mismatch_cannot_reactivate_despite_reused_tracker_id():
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    update = registrar.update(frame_index=2, timestamp_s=.2, observations=[
        observation(bbox_xyxy=(100, 100, 120, 120), dino_feature=np.array([0., 1.])),
    ])
    assert not update.geometry_matches
    assert registrar.registered_object(object_id).retired


def test_track_change_restarts_confirmation():
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    registrar.update(frame_index=2, timestamp_s=.2, observations=[observation()])
    result = registrar.update(frame_index=3, timestamp_s=.3,
                              observations=[observation(9)])
    assert not result.reactivated_object_ids
    assert not result.geometry_matches
    assert result.reassociation_hypotheses[0].observation_count == 1


@pytest.mark.parametrize('retired', [False, True])
@pytest.mark.parametrize('gap', [.8, 2., 30.])
def test_continuous_recovery_observations_survive_slow_processing(retired, gap):
    registrar, object_id, item = setup_object()
    if retired:
        delete(registrar, object_id, item)
    returned = observation(9)
    first = registrar.update(frame_index=2, timestamp_s=.2, observations=[returned])
    assert first.reassociation_hypotheses[0].observation_count == 1
    second = registrar.update(frame_index=3, timestamp_s=.2+gap, observations=[returned])
    assert second.geometry_matches == ((9, object_id),)
    assert second.reactivated_object_ids == ((object_id,) if retired else ())


@pytest.mark.parametrize('retired', [False, True])
@pytest.mark.parametrize('misses', [1, 2, 3])
def test_recovery_expires_only_after_three_processed_matching_failures(retired, misses):
    registrar, object_id, item = setup_object()
    if retired:
        delete(registrar, object_id, item)
    registrar.update(frame_index=2, timestamp_s=.2, observations=[observation(9)])
    for offset in range(misses):
        missing = registrar.update(frame_index=3+offset, timestamp_s=10.+offset,
                                   observations=[])
        assert bool(missing.reassociation_hypotheses) == (offset < 2)
    returned = registrar.update(frame_index=3+misses, timestamp_s=20.,
                                observations=[observation(9)])
    if misses < 3:
        assert returned.geometry_matches == ((9, object_id),)
    else:
        assert not returned.geometry_matches
        assert returned.reassociation_hypotheses[0].observation_count == 1


def test_valid_reactivation_resets_consecutive_failure_count():
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    # Low positive confidence needs more frames to reach registration threshold.
    returned = observation(9, detection_confidence=.4)
    registrar.update(frame_index=2, timestamp_s=.2, observations=[returned])
    for frame in (3, 4):
        registrar.update(frame_index=frame, timestamp_s=float(frame), observations=[])
    valid = registrar.update(frame_index=5, timestamp_s=5., observations=[returned])
    assert valid.reassociation_hypotheses[0].observation_count == 2
    for frame in (6, 7):
        missing = registrar.update(frame_index=frame, timestamp_s=float(frame), observations=[])
        assert missing.reassociation_hypotheses[0].observation_count == 2


def test_invalid_depth_counts_as_recovery_failure_without_immediate_reset():
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    registrar.update(frame_index=2, timestamp_s=.2, observations=[observation(9)])
    for frame in (3, 4, 5):
        update = registrar.update(frame_index=frame, timestamp_s=float(frame),
                                  observations=[observation(9, depth_quality=0.)])
        assert not update.geometry_matches
        assert bool(update.reassociation_hypotheses) == (frame < 5)


def test_recovery_miss_limit_config_round_trips_as_integer():
    config = replace(CandidateRegistrationConfig(), maximum_consecutive_recovery_misses=5)
    assert config.to_dict()['maximum_consecutive_recovery_misses'] == 5
    assert CandidateRegistrationConfig.from_dict(config.to_dict()) == config


@pytest.mark.parametrize('limit', [0, -1, 1.5, True])
def test_recovery_miss_limit_rejects_invalid_values(limit):
    with pytest.raises(ValueError, match='positive integer'):
        CandidateRegistrationConfig.from_dict({'maximum_consecutive_recovery_misses': limit})


def test_occlusion_never_retires_or_rebuilds_live_geometry():
    registrar, object_id, item = setup_object()
    assert not retire_deleted_geometry(item, registrar, active_probability=.7, voxel_evidence=0.)
    missing = registrar.update(frame_index=2, timestamp_s=.2, observations=[])
    assert not missing.reactivated_object_ids
    returned = registrar.update(frame_index=3, timestamp_s=.3, observations=[observation()])
    assert returned.direct_matches == ((1, object_id),)
    assert not returned.reactivated_object_ids
    assert not item.retired
    assert item.submap.active_voxel_count == 1


def test_reactivation_archives_single_voxel_and_restores_bootstrap_then_surface():
    registrar, object_id, old = setup_object()
    delete(registrar, object_id, old)
    objects, archives = {object_id: old}, {}
    for frame in [2, 3]:
        update = registrar.update(frame_index=frame, timestamp_s=frame*.1,
                                  observations=[observation()])
        archive_reactivated_geometry(objects, archives, update.reactivated_object_ids)
        if frame == 2:
            assert objects[object_id] is old
            assert not archives
    assert object_id not in objects  # Live node must now use its first-registration branch.
    assert archives[object_id] is old
    assert old.submap.active_voxel_count == 1  # Preserved for history, not visibility.
    fresh = LiveObjectGeometry(object_id, old.label,
                               ObjectSubmap(object_id, old.label, voxel_size_m=.02),
                               np.zeros(3), 1, 3, .3)
    points = np.array([[.1, .1, 1.], [.12, .1, 1.], [.14, .1, 1.]])
    fresh.aabb_bootstrap.observe(points, np.eye(4), 3)
    empty = finalize_world_geometry(object_id, old.label, np.empty((0, 3)), .02)
    box, source = fresh.aabb_bootstrap.resolve(empty, object_id, old.label, np.eye(4), .02)
    assert source == 'observation_bootstrap'
    assert box.aabb is not None
    assert fresh.submap.active_voxel_count == 0
    for frame in range(3, 6):
        fresh.submap.integrate_surface(points, np.zeros((3, 3), dtype=np.uint8),
                                       np.eye(4), sequence_id=frame)
    assert fresh.submap.active_voxel_count == 3
    final = finalize_world_geometry(object_id, old.label,
                                    fresh.submap.snapshot().points_world(np.eye(4)), .02)
    box, source = fresh.aabb_bootstrap.resolve(final, object_id, old.label, np.eye(4), .02)
    assert source == 'accumulated_voxels'
    assert archives[object_id].submap.active_voxel_count == 1


def test_second_delete_reappearance_requires_fresh_confirmation():
    registrar, object_id, item = setup_object()
    delete(registrar, object_id, item)
    for frame in [2, 3]:
        registrar.update(frame_index=frame, timestamp_s=frame*.1, observations=[observation()])
    registrar.apply_voxel_evidence(object_id, log_odds_evidence=-12.)
    registrar.retire_object(object_id)
    update = registrar.update(frame_index=4, timestamp_s=.4, observations=[observation()])
    assert not update.geometry_matches
    assert registrar.registered_object(object_id).retired
