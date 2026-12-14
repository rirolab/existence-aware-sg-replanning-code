"""Reference memory changes only at registration/reassociation events."""

import numpy as np

from probabilistic_voxel_sg.mapping.registry import (
    CandidateRegistrationConfig, MovableObjectCandidateRegistrar, MovableObjectObservation,
)


def observation(track=1, bbox=(10, 10, 30, 30), feature=(1, 0), score=.9):
    return MovableObjectObservation(
        track, "purple onion", np.array([0., 0., 1.]), bbox,
        score, score, .9, np.asarray(feature, dtype=float), 1.,
    )


def registered():
    registrar = MovableObjectCandidateRegistrar(["purple onion"])
    registrar.update(frame_index=0, timestamp_s=0., observations=[observation()])
    event = observation()
    result = registrar.update(frame_index=1, timestamp_s=.1, observations=[event])
    return registrar, result.promotions[0].object_id, event


def assert_same_memory(actual, expected):
    assert actual.memory_bbox_xyxy == expected.memory_bbox_xyxy
    np.testing.assert_array_equal(actual.dino_prototype, expected.dino_prototype)
    np.testing.assert_array_equal(actual.position_world_m, expected.position_world_m)


def test_same_track_detections_never_overwrite_memory_then_new_id_reconnects():
    registrar, object_id, _ = registered()
    before = registrar.registered_object(object_id)
    for frame in range(2, 12):
        wrong = observation(bbox=(80, 80, 120, 120), feature=(0, 1))
        result = registrar.update(frame_index=frame, timestamp_s=frame*.1, observations=[wrong])
        assert result.direct_matches == ((1, object_id),)
        assert not registrar.commit_registered_memory(
            object_id, wrong, position_world_m=np.array([4., 4., 1.]),
        )
    assert_same_memory(registrar.registered_object(object_id), before)
    for frame in [12, 13]:
        returned = observation(track=9)
        result = registrar.update(frame_index=frame, timestamp_s=frame*.1, observations=[returned])
        assert not result.promotions and not result.candidates
    assert result.confirmed_reassociations == ((9, object_id),)
    assert registrar.commit_registered_memory(object_id, returned, position_world_m=np.array([0., 0., 1.]))
    assert len(registrar.registered_objects()) == 1


def test_registration_event_commits_filtered_map_pose_once():
    registrar, object_id, event = registered()
    pose = np.array([.02, 0., 1.])
    before = registrar.registered_object(object_id)
    assert registrar.commit_registered_memory(object_id, event, position_world_m=pose)
    assert not registrar.commit_registered_memory(object_id, event, position_world_m=pose)
    current = registrar.registered_object(object_id)
    np.testing.assert_array_equal(current.position_world_m, pose)
    assert current.existence_log_odds == before.existence_log_odds
    pose[:] = 0
    assert current.position_world_m[0] == .02


def test_pending_reassociation_preserves_memory_and_confirmation_replaces_snapshot():
    registrar, object_id, _ = registered()
    before = registrar.registered_object(object_id)
    moved = observation(track=9, bbox=(80, 80, 100, 100), feature=(.9, .1))
    result = registrar.update(frame_index=2, timestamp_s=.2, observations=[moved])
    assert not result.confirmed_reassociations
    assert not registrar.commit_registered_memory(object_id, moved, position_world_m=np.ones(3))
    assert_same_memory(registrar.registered_object(object_id), before)
    result = registrar.update(frame_index=3, timestamp_s=.3, observations=[moved])
    assert result.confirmed_reassociations == ((9, object_id),)
    assert not registrar.commit_registered_memory(object_id, observation(track=9), position_world_m=np.ones(3))
    existence = registrar.registered_object(object_id).existence_log_odds
    assert registrar.commit_registered_memory(object_id, moved, position_world_m=np.array([.2, .1, 1.]))
    after = registrar.registered_object(object_id)
    assert after.memory_bbox_xyxy == moved.bbox_xyxy
    np.testing.assert_array_equal(after.dino_prototype, moved.dino_feature)
    np.testing.assert_array_equal(after.position_world_m, [.2, .1, 1.])
    assert after.existence_log_odds == existence


def test_expired_event_cannot_be_used_by_later_direct_observation():
    registrar, object_id, event = registered()
    before = registrar.registered_object(object_id)
    later = observation(bbox=(12, 12, 32, 32))
    registrar.update(frame_index=2, timestamp_s=.2, observations=[later])
    assert not registrar.commit_registered_memory(object_id, event, position_world_m=np.ones(3))
    assert not registrar.commit_registered_memory(object_id, later, position_world_m=np.ones(3))
    assert_same_memory(registrar.registered_object(object_id), before)


def test_failed_reassociation_cannot_overwrite_memory():
    registrar, object_id, _ = registered()
    before = registrar.registered_object(object_id)
    wrong = observation(track=9, bbox=(80, 80, 100, 100), feature=(0, 1))
    result = registrar.update(frame_index=2, timestamp_s=.2, observations=[wrong])
    assert not result.confirmed_reassociations
    assert not registrar.commit_registered_memory(object_id, wrong, position_world_m=np.ones(3))
    assert_same_memory(registrar.registered_object(object_id), before)


def test_old_memory_reliability_setting_is_ignored_and_not_exported():
    config = CandidateRegistrationConfig.from_dict({'memory_update_minimum_reliability': .8})
    assert 'memory_update_minimum_reliability' not in config.to_dict()
