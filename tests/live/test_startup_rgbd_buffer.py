"""Sensor replay fidelity, queue independence and explicit missing geometry."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cv2
import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.object_belief.startup_observation_buffer import StartupBufferConfig
from probabilistic_voxel_sg.mapping.object_belief.startup_rgbd_buffer import (
    StartupRGBDBuffer, load_startup_rgbd_sample, decode_startup_rgbd_sample,
)
from probabilistic_voxel_sg.runtime.latest_queue import LatestValueQueue
from probabilistic_voxel_sg.runtime.node import build_parser
from probabilistic_voxel_sg.runtime.status_log import minimal_status_record


def inputs(index=0, bigendian=False):
    header = NS(stamp=NS(sec=5, nanosec=index*10_000_000), frame_id="camera")
    bgr = np.full((5, 7, 3), [30, 60, 90], dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", bgr)
    rgb = NS(header=header, format="jpeg", data=bytearray(encoded))
    # Padded rows and invalid uint16 sentinels must survive serialization.
    raw = np.full((5, 8), 1500, dtype=">u2" if bigendian else "<u2")
    raw[0, :2] = [0, 65535]
    depth = NS(header=header, width=7, height=5, step=16, encoding="16UC1",
               is_bigendian=bigendian, data=bytearray(raw.tobytes()))
    info = NS(header=header, width=7, height=5, distortion_model="plumb_bob",
              k=[10., 0., 3., 0., 10., 2., 0., 0., 1.], d=[0.]*5,
              r=np.eye(3).reshape(-1).tolist(), p=[10., 0., 3., 0., 0., 10., 2., 0., 0., 0., 1., 0.])
    return rgb, depth, info


def capture(buffer, index=0, *, pose=True, info=True, bigendian=False, mode="rect"):
    rgb, depth, camera_info = inputs(index, bigendian)
    matrix = np.eye(4)
    matrix[:3, 3] = [1., 2., 3.]
    result = buffer.capture_messages(rgb, depth, camera_info=camera_info if info else None,
        transforms={("world", "camera"): matrix}, T_world_camera=matrix if pose else None,
        fixed_frame="world", camera_frame="camera", rgb_geometry=mode, received_at_s=10.+index)
    return result, (rgb, depth, camera_info)


def buffer(**kwargs):
    return StartupRGBDBuffer(StartupBufferConfig(enabled=True, **kwargs))


def test_off_does_not_access_sensor_fields_or_write(tmp_path):
    disabled = StartupRGBDBuffer(StartupBufferConfig())
    assert not disabled.capture_messages(None, None, camera_info=None, transforms={}, T_world_camera=None,
        fixed_frame="world", camera_frame="camera", rgb_geometry="rect", received_at_s=0.)
    disabled.finish(tmp_path/"disabled")
    assert disabled.wait() and not (tmp_path/"disabled").exists()


def test_queue_drops_do_not_remove_received_inputs_and_capture_is_immutable():
    current = buffer(max_frames=20)
    queue = LatestValueQueue()
    for index in range(10):
        _, messages = capture(current, index)
        queue.put_latest(messages)
    assert queue.stats().dropped == 9
    assert current.status()["frames_retained"] == 10
    sample = current.records()[-1]
    rgb, depth, info = messages
    rgb.data[:] = b"x"*len(rgb.data)
    depth.data[:] = b"x"*len(depth.data)
    info.k[0] = 999.
    assert sample.rgb_encoded != bytes(rgb.data) and sample.depth_raw != bytes(depth.data)
    changed = sample.metadata
    changed["camera_info"]["k"][0] = 999.
    assert sample.metadata["camera_info"]["k"][0] == 10.
    assert current.status()["measurement_status"] == "not_computed"


@pytest.mark.parametrize("bigendian", [False, True])
@pytest.mark.parametrize("mode", ["raw", "rect"])
def test_offline_roundtrip_decodes_padded_depth_camera_pose_and_rgb(tmp_path, bigendian, mode):
    current = buffer()
    _, (rgb, depth, _) = capture(current, 2, bigendian=bigendian, mode=mode)
    current.finish(tmp_path, metadata={"workspace_ready_source_rgb_stamp_ns": 5020000000})
    assert current.wait(5)
    loaded = load_startup_rgbd_sample(tmp_path/"sample_000000.npz")
    assert loaded.rgb_encoded == bytes(rgb.data) and loaded.depth_raw == bytes(depth.data)
    frame = decode_startup_rgbd_sample(loaded)
    expected_rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(rgb.data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    np.testing.assert_array_equal(frame.rgb, expected_rgb)
    assert frame.depth_m.shape == (5, 7)
    assert not frame.valid_depth_mask[0, :2].any()
    np.testing.assert_allclose(frame.depth_m[1:], 1.5)
    np.testing.assert_array_equal(frame.pose.translation, [1., 2., 3.])
    assert frame.timestamp_s == 5.02 and frame.intrinsics.fx == 10.
    manifest = json.loads((tmp_path/"manifest.json").read_text())
    assert manifest["change_free"] is False and manifest["measurement_status"] == "not_computed"
    assert manifest["buffer_summary"]["frames_with_camera_pose"] == 1
    assert "labels" not in manifest["frames"][0]
    assert not capture(current, 3)[0]


@pytest.mark.parametrize("missing", ["pose", "info"])
def test_unavailable_geometry_is_saved_but_cannot_be_used_as_valid_rgbd(tmp_path, missing):
    current = buffer()
    capture(current, **{missing: False})
    current.finish(tmp_path)
    assert current.wait(5)
    loaded = load_startup_rgbd_sample(tmp_path/"sample_000000.npz")
    with pytest.raises(ValueError, match="unavailable"):
        decode_startup_rgbd_sample(loaded)
    assert current.status()["frames_with_camera_pose" if missing == "pose" else "frames_with_camera_info"] == 0


def test_limits_report_eviction_and_single_sample_oversize():
    current = buffer(max_frames=2)
    for i in range(4): capture(current, i)
    assert [s.sample_index for s in current.records()] == [2, 3]
    assert current.status()["frames_evicted"] == 2
    size = current.records()[0].nbytes
    bounded = buffer(max_memory_mb=size*1.5/1024**2)
    capture(bounded, 0); capture(bounded, 1)
    assert bounded.status()["frames_retained"] == 1
    assert bounded.status()["memory_bytes"] <= size*1.5
    tiny = buffer(max_memory_mb=1/1024**2)
    assert not capture(tiny)[0]
    assert tiny.status()["frames_rejected_oversize"] == 1


def test_failure_empty_export_and_seal_once_do_not_affect_mapping(tmp_path):
    path = tmp_path/"file"
    path.write_text("block directory")
    current = buffer()
    capture(current)
    current.finish(path)
    assert current.wait(5)
    assert current.status()["state"] == "export_failed"
    assert current.status()["export_error"]
    empty = buffer()
    empty.finish(tmp_path/"empty", metadata={"startup_incomplete": True})
    empty.finish(tmp_path/"second")
    assert empty.wait(5) and not (tmp_path/"second").exists()
    assert json.loads((tmp_path/"empty/manifest.json").read_text())["frames"] == []


def test_callback_capture_precedes_queue_and_ready_closes_both_buffers():
    path = Path(__file__).resolve().parents[2]/"src/probabilistic_voxel_sg/runtime/node.py"
    tree = ast.parse(path.read_text())
    callback = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_on_synchronized_rgbd")
    source = ast.unparse(callback)
    # Both initial and extended calibration buffers are captured through
    # the shared loop; the direct self call predates the current HEAD.
    assert "(self._startup_rgbd_buffer, self._bootstrap_rgbd_buffer)" in source
    assert source.index("buffer.capture_messages") < source.index("self._queue.put_latest")
    assert "self._transforms_at_stamp" in source and "self._camera_pose" not in source
    assert not any(name in source for name in ("imdecode", "infer(", "registrar.", "integrate_surface"))
    process = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_process")
    source = ast.unparse(process)
    assert source.index("self._startup_rgbd_buffer.finish") < source.index("self._perception.transition_vocabulary")
    assert "self._startup_rgbd_buffer.wait" not in source


def test_new_limits_and_status_remain_separate_from_model_observations():
    args = build_parser().parse_args(["--scene-config", "x", "--registration-config", "y"])
    assert args.startup_rgbd_buffer_max_frames == 128
    assert args.startup_rgbd_buffer_max_memory_mb == 256
    assert not args.startup_observation_buffer
    result = minimal_status_record({"startup_rgbd_buffer": {"frames_retained": 90},
                                    "startup_observation_buffer": {"frames_retained": 3}})
    assert result["startup_rgbd_buffer"]["frames_retained"] == 90
    assert result["startup_observation_buffer"]["frames_retained"] == 3
