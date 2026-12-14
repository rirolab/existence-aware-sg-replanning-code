import json

import numpy as np
import pytest

from web_visualization.bbox_projection import project_aabb
from web_visualization.server import VisualizationState, _normalise_status

CAMERA = dict(width=100, height=80, fx=100, fy=100, cx=50, cy=40)
BOX = dict(min_xyz=[-.1, -.1, 1], max_xyz=[.1, .1, 2])


def test_cube_has_twelve_projected_edges_and_correct_camera_transform():
    segments = project_aabb(BOX, np.eye(4), CAMERA)
    assert len(segments) == 12
    assert segments[0][0] == [40, 30]
    transform = np.eye(4)
    transform[0, 3] = .1
    assert project_aabb(BOX, transform, CAMERA)[0][0] == [50, 30]


@pytest.mark.parametrize('box', [None, {}, dict(min_xyz=[0, 0, 2], max_xyz=[0, 0, 1]),
    dict(min_xyz=[float('nan'), 0, 1], max_xyz=[1, 1, 2]),
    dict(min_xyz=[0, 0, -2], max_xyz=[1, 1, -1]),
    dict(min_xyz=[100, 100, 1], max_xyz=[101, 101, 2])])
def test_invalid_behind_camera_or_offscreen_boxes_are_not_drawn(box):
    assert project_aabb(box, np.eye(4), CAMERA) == []


def test_partial_box_is_clipped_to_image_and_near_plane():
    segments = project_aabb(dict(min_xyz=[-.1, -.1, -.1], max_xyz=[1, 1, 2]), np.eye(4), CAMERA)
    assert segments
    assert np.isfinite(segments).all()
    assert (np.asarray(segments) >= 0).all()
    assert (np.asarray(segments) <= [99, 79]).all()


def test_payload_requires_coherent_frame_and_actual_fixed_to_camera_transform():
    state = VisualizationState(fixed_frame='world', camera_frame='camera')
    state.camera = CAMERA
    status = _normalise_status({'objects':[{'object_id':'box_1','label':'box','world_aabb':BOX}]})
    state.status = status
    state.transforms[('unrelated', 'other')] = np.eye(4)
    assert json.loads(state.json_payload())['bbox_projection_ready'] is False
    state._status_by_stamp[123] = status
    state._rgb_by_stamp[123] = b'jpeg'
    state._clouds_by_stamp['movable'] = {123:{}}
    assert json.loads(state.json_payload())['bbox_projection'] == []
    state.transforms[('world', 'camera')] = np.eye(4)
    result = json.loads(state.json_payload())
    assert result['bbox_projection_ready'] is True
    assert result['bbox_projection'][0]['id'] == 'box_1'
    assert len(result['bbox_projection'][0]['segments']) == 12
    state._rgb_by_stamp.clear()
    result = json.loads(state.json_payload())
    assert result['bbox_projection_ready'] is False
    assert result['bbox_projection'] == []


def test_detector_only_boxes_are_visible_without_registration():
    from web_visualization.server import _observation_boxes_2d

    shelf = {'bbox_xyxy': [10, 20, 50, 60], 'label': 'wooden shelf', 'detector_score': .7}
    raw = {'detection_observations': [shelf], 'observations': []}
    assert _observation_boxes_2d(raw) == [shelf]
    # A present-but-empty detector list overrides the legacy registration list.
    assert _observation_boxes_2d({'detection_observations': [], 'observations': [shelf]}) == []
    assert _observation_boxes_2d({'observations': [shelf]}) == [shelf]


def test_retired_object_cannot_project_a_stale_box_then_reactivation_restores_it():
    state = VisualizationState(fixed_frame='world', camera_frame='camera')
    state.camera = CAMERA
    state.transforms[('world', 'camera')] = np.eye(4)
    for frame, lifecycle in enumerate(['retired', 'live'], start=123):
        state.update_status({'frame_stamp_ns': frame, 'objects': [{
            'object_id': 'onion', 'label': 'purple onion', 'world_aabb': BOX,
            'geometry_lifecycle': lifecycle, 'existence_probability': .99}]})
        state._rgb_by_stamp[frame] = b'jpeg'
        state._clouds_by_stamp['movable'] = {frame: {}}
        result = json.loads(state.json_payload())
        assert result['bbox_projection_ready']
        assert bool(result['bbox_projection']) is (lifecycle == 'live')


def test_2d_observation_boxes_require_matching_rgb_frame_but_not_3d_tf():
    state = VisualizationState(fixed_frame='world', camera_frame='camera')
    state.camera = CAMERA
    raw = {'frame_index': 4, 'frame_stamp_ns': 123,
           'detection_thresholds': {'detector_box_threshold': .30, 'registration_new_object_score': .38},
           'observations': [
        {'bbox_xyxy': [10, 12, 30, 40], 'label': 'tomato', 'detector_score': .62},
        {'bbox_xyxy': [1, 2, 1, 9]},
        {'bbox_xyxy': [1, 2, float('nan'), 9]},
    ]}
    state.update_status(raw)
    assert json.loads(state.json_payload())['detections_2d'] == []
    with state.condition:
        state._rgb_by_stamp[123] = b'rgb'
        state._clouds_by_stamp['movable'] = {123: {}}
    result = json.loads(state.json_payload())
    assert result['frame_coherent'] is True
    assert result['detections_2d_ready'] is True
    assert result['detections_2d'] == [{
        'bbox_xyxy': [10.0, 12.0, 30.0, 40.0], 'label': 'tomato', 'detector_score': .62,
    }]
    assert result['detection_thresholds'] == raw['detection_thresholds']
    assert result['bbox_projection_ready'] is False
    state.update_status({**raw, 'frame_index': 5, 'frame_stamp_ns': 124,
                         'observations': [{'bbox_xyxy': [40, 40, 50, 50], 'detector_score': .5}]})
    # The latest fully synchronized frame is still 123, not the newer unpaired status.
    assert json.loads(state.json_payload())['detections_2d'] == result['detections_2d']


def test_payload_prefers_oriented_corners_over_compatibility_envelope():
    from probabilistic_voxel_sg.scene_graph.obb import WorldOBB
    c, s = np.cos(.5), np.sin(.5)
    box = WorldOBB.from_pose('o', 'object', [0, 0, 2],
        np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]), [.1, .05, .1], 10)
    state = VisualizationState(fixed_frame='world', camera_frame='camera')
    state.camera = CAMERA
    state.transforms[('world', 'camera')] = np.eye(4)
    status = _normalise_status({'objects': [{'object_id': 'o', 'label': 'object',
        'world_obb': box.to_dict(),
        'world_aabb': dict(min_xyz=box.min_xyz.tolist(), max_xyz=box.max_xyz.tolist())}]})
    state._status_by_stamp[123] = status
    state._rgb_by_stamp[123] = b'jpeg'
    state._clouds_by_stamp['movable'] = {123: {}}
    segments = json.loads(state.json_payload())['bbox_projection'][0]['segments']
    assert segments == project_aabb(box.to_dict(), np.eye(4), CAMERA)
    assert segments != project_aabb(status['objects'][0]['world_aabb'], np.eye(4), CAMERA)
