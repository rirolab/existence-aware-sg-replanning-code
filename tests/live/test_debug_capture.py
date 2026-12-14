import ast
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from probabilistic_voxel_sg.runtime.debug_capture import DebugCaptureControl, MAJOR_OBJECT_EVENTS
from probabilistic_voxel_sg.runtime.status_log import StatusRunLogger


def test_cli_defaults_to_minimal_and_supports_explicit_modes():
    from probabilistic_voxel_sg.runtime.node import build_parser
    parser = build_parser()
    required = ["--scene-config", "scene.json", "--registration-config", "registration.json"]
    assert parser.parse_args(required).disable_debug_images is True
    assert parser.parse_args(required + ["--disable-debug-images"]).disable_debug_images is True
    assert parser.parse_args(required + ["--save-debug-images"]).disable_debug_images is False
    with pytest.raises(SystemExit):
        parser.parse_args(required + ["--disable-debug-images", "--save-debug-images"])


def test_capture_is_off_by_default_and_requests_apply_at_frame_boundary():
    control = DebugCaptureControl("session")
    first = control.begin_frame()
    assert first == {"enabled": False, "request_id": None}
    control.request({"mapping_session_id": "session", "enabled": True, "request_id": "on"})
    assert first["enabled"] is False
    assert control.begin_frame() == {"enabled": True, "request_id": "on"}
    control.request({"mapping_session_id": "session", "enabled": False, "request_id": "off"})
    assert control.begin_frame()["enabled"] is False


@pytest.mark.parametrize("change", [{"mapping_session_id": "old"}, {"enabled": "false"}, {"request_id": ""}, {"extra": 1}])
def test_invalid_and_stale_requests_do_not_change_mode(change):
    control = DebugCaptureControl("session")
    with pytest.raises(ValueError):
        control.request({"mapping_session_id": "session", "enabled": True, "request_id": "r", **change})
    assert control.begin_frame()["enabled"] is False


def test_disabled_audit_does_not_access_voxels_or_write_files():
    logger = object.__new__(StatusRunLogger)
    assert logger.write_empirical_ism_voxel_audit(frame_index=1, timestamp_s=1, evaluation=None,
        association_protected=False, observed=False, empirical_applied=True,
        existence_log_odds_before=0, existence_log_odds_after=1, enabled=False) is None


@pytest.mark.parametrize("detailed", [False, True])
def test_event_logger_saves_rgb_only_in_detailed_mode_without_changing_events(detailed):
    # Exercise the actual nested ROS-node method without constructing ROS/GPU nodes.
    source = Path(__file__).resolve().parents[2] / "src/probabilistic_voxel_sg/runtime/node.py"
    tree = ast.parse(source.read_text())
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_record_object_debug_events")
    saved, events, snapshots = [], [], []
    cv = SimpleNamespace(IMWRITE_JPEG_QUALITY=1, imencode=lambda *a: (True, b"jpeg"))
    env = dict(np=np, Any=Any, cv2=cv, args=SimpleNamespace(active_object_probability=.7), MAJOR_OBJECT_EVENTS=MAJOR_OBJECT_EVENTS)
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(source), "exec"), env)
    logger = SimpleNamespace(write_rgb_jpeg=lambda i,b: saved.append(i) or f"frames/{i}.jpg",
        write_event=events.append, write_object_snapshot=lambda **kw: snapshots.append(kw) or {})
    obj = SimpleNamespace(submap=SimpleNamespace(snapshot=lambda: {}), pose=lambda: None)
    node = SimpleNamespace(_status_log=logger, _debug_object_state={}, _objects={"a": obj}, _debug_images_enabled=detailed)
    row = {"object_id":"a", "label":"apple", "existence_probability":.9, "position_world_m":[0,0,0],
           "local_active_voxel_count":1, "observed":True, "tracker_track_id":1, "geometry_updated":False,
           "geometry_update_reason":"test", "direct_motion_evidence":None, "old_projection_overlap":None,
           "reassociation_probability":None, "negative_existence_evidence":None}
    status = {"frame_index":1, "objects":[row], "scene_graph":[], "review_rgb_jpeg":None}
    record = env[fn.name]
    record(node, status, np.zeros((2,2,3)))
    assert saved == ([1] if detailed else [])
    assert events[0]["review_rgb_jpeg"] == ('frames/1.jpg' if detailed else None)
    assert len(snapshots) == int(detailed)
    status.update(frame_index=2, review_rgb_jpeg=None)
    record(node, status, np.zeros((2,2,3)))
    assert saved == ([1] if detailed else [])  # Stable frames never save an event JPEG.
    row["existence_probability"] = .1
    status["frame_index"] = 3
    record(node, status, np.zeros((2,2,3)))
    row["existence_probability"] = .9
    status.update(frame_index=4, review_rgb_jpeg=None)
    record(node, status, np.zeros((2,2,3)))
    assert saved == ([1,3,4] if detailed else [])
    assert [e["event_type"] for e in events] == ['object_added','object_deletion_candidate','object_activated']
