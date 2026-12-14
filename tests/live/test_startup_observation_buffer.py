"""Read-only, opt-in startup capture with bounded memory and offline export."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.object_belief.startup_observation_buffer import (
    StartupBufferConfig, StartupObservationBuffer, load_startup_frame,
)
from probabilistic_voxel_sg.runtime.node import build_parser
from probabilistic_voxel_sg.runtime.status_log import minimal_status_record


def frame(index=0, height=5, width=7):
    return RGBDFrame(np.full((height, width, 3), index, np.uint8), np.ones((height, width), np.float32),
                     CameraIntrinsics(10., 10., 3., 2., width, height), CameraPose.identity(), float(index), 'camera')


def observation(label='blue cup', track_id=7, shape=(5, 7), feature_size=3):
    return SimpleNamespace(label=label, track_id=track_id, box_xyxy=(0., 0., 6., 4.),
                           detector_score=.7, tracking_score=.9, mask=np.ones(shape, bool),
                           dino_feature=np.arange(feature_size, dtype=np.float32))


def capture(buffer, index=0, observations=None, **kwargs):
    return buffer.capture(frame(index), observations or [observation()], frame_index=index,
                           exclusion_mask=kwargs.pop('exclusion_mask', None), **kwargs)


def test_default_off_does_not_iterate_inputs_or_write_files(tmp_path):
    buffer = StartupObservationBuffer(StartupBufferConfig(), ['blue cup'])
    def forbidden():
        raise AssertionError('disabled buffer must not consume observations')
        yield
    assert not buffer.capture(frame(), forbidden(), frame_index=0, exclusion_mask=None)
    buffer.finish(tmp_path/'output')
    assert buffer.wait()
    assert buffer.status()['state'] == 'disabled'
    assert not (tmp_path/'output').exists()


def test_capture_selects_only_movables_and_copies_mutable_masks_and_features():
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    current = observation()
    exclusion = np.zeros((5, 7), bool)
    exclusion[0] = True
    assert capture(buffer, observations=[observation('countertop'), current], exclusion_mask=exclusion)
    current.mask[:] = False
    current.dino_feature[:] = 100.
    exclusion[:] = False
    record = buffer.records()[0]
    assert len(record.observations) == 1
    assert record.observations[0].mask().all()
    np.testing.assert_array_equal(record.observations[0].dino_feature, [0., 1., 2.])
    assert record.observations[0].mask_pixels == 35
    assert record.observations[0].valid_depth_pixels == 28
    assert record.exclusion_mask()[0].all()
    assert buffer.status()['ground_truth'] == 'unverified'
    assert buffer.status()['fit_status'] == 'not_fitted'


def test_frame_count_limit_discards_oldest_observations():
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True, max_frames=2), ['blue cup'])
    for index in range(4):
        capture(buffer, index)
    assert [record.frame_index for record in buffer.records()] == [2, 3]
    status = buffer.status()
    assert status['frames_evicted'] == 2
    assert status['labels']['blue cup']['observations_seen'] == 4
    assert status['labels']['blue cup']['observations_retained'] == 2


def test_byte_limit_and_oversized_frames_are_reported():
    probe = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    capture(probe)
    byte_size = probe.records()[0].nbytes
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True, max_memory_mb=byte_size*1.5/1024**2), ['blue cup'])
    capture(buffer, 0)
    capture(buffer, 1)
    assert len(buffer.records()) == 1
    assert buffer.status()['memory_bytes'] <= byte_size*1.5
    assert buffer.status()['frames_evicted'] == 1
    tiny = StartupObservationBuffer(StartupBufferConfig(enabled=True, max_memory_mb=1/1024**2), ['blue cup'])
    assert not capture(tiny)
    assert tiny.status()['frames_rejected_oversize'] == 1
    assert not tiny.records()


def test_empty_detection_and_duplicate_frames_do_not_add_records():
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    assert not buffer.capture(frame(), [observation('countertop')], frame_index=0, exclusion_mask=None)
    assert capture(buffer, 1)
    assert not capture(buffer, 1)
    assert buffer.status()['frames_seen'] == 2
    assert buffer.status()['frames_captured'] == 1


def test_export_round_trip_preserves_rgbd_pose_masks_scores_and_provisional_ids(tmp_path):
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup', 'banana'])
    original = frame(2)
    inputs = [observation(), observation('banana', 9, feature_size=5)]
    exclusion = np.zeros((5, 7), bool)
    exclusion[0, 0] = True
    buffer.capture(original, inputs, frame_index=2, exclusion_mask=exclusion, detector_box_threshold=.2)
    directory = tmp_path/'startup'
    buffer.finish(directory, metadata={'workspace_model': {'ready': True}})
    assert buffer.wait(timeout=5)
    status = buffer.status()
    assert status['state'] == 'exported' and status['export_error'] is None
    manifest = json.loads((directory/'manifest.json').read_text())
    assert manifest['change_free'] is False and manifest['track_ids_provisional'] is True
    assert manifest['fit_status'] == 'not_fitted'
    assert manifest['metadata']['workspace_model']['ready']
    stored = load_startup_frame(directory/manifest['frames'][0]['path'])
    assert stored.frame_index == 2 and stored.detector_box_threshold == .2
    np.testing.assert_array_equal(stored.frame.rgb, original.rgb)
    np.testing.assert_array_equal(stored.frame.depth_m, original.depth_m)
    np.testing.assert_array_equal(stored.frame.pose.T_world_camera, original.pose.T_world_camera)
    np.testing.assert_array_equal(stored.exclusion_mask(), exclusion)
    assert [o.track_id for o in stored.observations] == [7, 9]
    for actual, expected in zip(stored.observations, inputs):
        np.testing.assert_array_equal(actual.mask(), expected.mask)
        np.testing.assert_array_equal(actual.dino_feature, expected.dino_feature)
        assert actual.detector_score == expected.detector_score
    assert not capture(buffer, 3)
    buffer.finish(tmp_path/'second')
    assert not (tmp_path/'second').exists()


def test_background_export_failure_is_reported_without_propagating_to_mapper(tmp_path):
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    capture(buffer)
    file = tmp_path/'not_a_directory'
    file.write_text('existing')
    buffer.finish(file)
    assert buffer.wait(timeout=5)
    assert buffer.status()['state'] == 'export_failed'
    assert buffer.status()['export_error']
    assert file.read_text() == 'existing'


@pytest.mark.parametrize('kwargs', [
    {'max_frames': 0}, {'max_frames': True}, {'max_memory_mb': 0}, {'max_memory_mb': float('nan')},
])
def test_invalid_buffer_limits_are_rejected(kwargs):
    with pytest.raises(ValueError):
        StartupBufferConfig(**kwargs)


def test_malformed_observation_does_not_commit_partial_frame():
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    with pytest.raises(ValueError):
        capture(buffer, observations=[observation(shape=(4, 7))])
    assert buffer.status()['frames_captured'] == 0
    assert not buffer.records()


def test_minimal_logs_include_per_label_summary_and_unverified_status():
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    capture(buffer)
    summary = buffer.status()
    result = minimal_status_record({'startup_observation_buffer': summary})
    assert result['startup_observation_buffer']['labels']['blue cup']['valid_depth_pixels'] == 35
    assert result['startup_observation_buffer']['identity_policy'] == 'provisional_calibration_tracks'


def test_cli_opt_in_keeps_default_off():
    base = ['--scene-config', 'scene.json', '--registration-config', 'registration.yaml']
    assert build_parser().parse_args(base).startup_observation_buffer is False
    assert build_parser().parse_args(base+['--startup-observation-buffer']).startup_observation_buffer is True


def test_runtime_capture_is_before_workspace_update_and_remains_read_only():
    # The ROS node is nested in main: verify the integration boundary without
    # starting ROS, models, or publishing anything to a robot.
    path = Path(__file__).resolve().parents[2]/'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(path.read_text())
    process = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == '_process')
    source = ast.unparse(process)
    assert source.index('self._startup_observation_buffer.capture') < source.index('self._workspace_calibrator.update')
    assert source.index('self._startup_observation_buffer.finish') < source.index('self._perception.transition_vocabulary')
    guard = next(node for node in ast.walk(process) if isinstance(node, ast.If)
                 and ast.unparse(node.test) == 'not workspace_was_ready and startup_buffer_config.enabled')
    assert 'registrar.' not in ast.unparse(guard)
    assert 'integrate_surface' not in ast.unparse(guard)
    assert 'calibrate_change_free' not in ast.unparse(guard)


def test_empty_or_interrupted_collection_exports_no_normal_label(tmp_path):
    buffer = StartupObservationBuffer(StartupBufferConfig(enabled=True), ['blue cup'])
    buffer.finish(tmp_path/'empty', metadata={'startup_incomplete': True, 'workspace_ready': False})
    assert buffer.wait(timeout=5)
    manifest = json.loads((tmp_path/'empty/manifest.json').read_text())
    assert manifest['frames'] == []
    assert manifest['metadata']['startup_incomplete'] is True
    assert manifest['change_free'] is False
    assert buffer.status()['state'] == 'exported'
