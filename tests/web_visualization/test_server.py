import json
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from web_visualization.server import (
    VisualizationState,
    _normalise_status,
    make_handler,
)


class WebVisualizationTest(unittest.TestCase):
    def test_live_rgb_is_independent_from_mapper_synchronized_rgb(self):
        state = VisualizationState()
        state.update_live_rgb(SimpleNamespace(data=b"oak-jpeg"))

        image, revision = state.image("live_rgb")
        self.assertEqual(image, b"oak-jpeg")
        self.assertEqual(revision, 1)
        self.assertIsNone(state.rgb_jpg)
        self.assertEqual(json.loads(state.json_payload())["live_rgb_revision"], 1)

    def test_held_by_has_a_visible_gripper_endpoint_without_mutating_input(self):
        payload = {"objects": [{"object_id": "pot", "label": "pot"}],
                   "scene_graph": [{"child": "pot", "parent": "right_gripper", "relation": "held_by"}]}
        result = _normalise_status(payload)
        self.assertEqual({item["id"] for item in result["objects"]}, {"pot", "right_gripper"})
        self.assertEqual(len(payload["objects"]), 1)

    def test_status_normalises_object_id_and_label(self):
        result = _normalise_status({
            "frame_index": 12,
            "objects": [{"object_id": "pot_1", "label": "pot", "observed": True}],
            "scene_graph": [{"child": "pot_1", "parent": "table", "relation": "on"}],
        })
        self.assertEqual(result["objects"][0]["id"], "pot_1")
        self.assertEqual(result["objects"][0]["category"], "pot")
        self.assertEqual(result["edges"][0]["relation"], "on")

    def test_json_payload_is_serialisable_and_contains_cloud(self):
        state = VisualizationState(max_points=10)
        state.status = _normalise_status({"frame_index": 7, "objects": []})
        state.clouds["movable"] = {"points": [[1.0, 2.0, 3.0]], "colors": [[1, 2, 3]], "point_count": 1}
        payload = json.loads(state.json_payload())
        self.assertEqual(payload["frame_index"], 7)
        self.assertEqual(payload["clouds"]["movable"]["point_count"], 1)

    def test_holding_candidates_and_opening_state_reach_web(self):
        state = VisualizationState(max_points=10)
        gate = {"motion_state": "OPENING", "held_object_id": None,
                "belief": {"candidates": [{"object_id": "bowl", "held_probability": .85}]}}
        state.status = _normalise_status({"frame_index": 7, "objects": [], "holding_gate": gate})
        self.assertEqual(json.loads(state.json_payload())["holding_gate"], gate)

    def test_xyzrgb_decoder_matches_pvsg_layout(self):
        from web_visualization.server import _decode_xyzrgb_cloud

        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
        data = np.zeros(2, dtype=dtype)
        data[0]["x"], data[0]["y"], data[0]["z"] = 1.0, 2.0, 3.0
        data[0]["rgb"] = np.asarray(0x010203, dtype="<u4").view("<f4")
        data[1]["x"] = np.nan
        message = SimpleNamespace(width=2, height=1, point_step=16, row_step=32, data=data.tobytes())
        points, colors = _decode_xyzrgb_cloud(message, 10)
        self.assertEqual(points.tolist(), [[1.0, 2.0, 3.0]])
        self.assertEqual(colors.tolist(), [[1, 2, 3]])

    def test_cloud_is_projected_into_rgb_camera_view(self):
        from web_visualization.server import _decode_xyzrgb_cloud

        state = VisualizationState(max_points=10, camera_frame="camera")
        state.update_camera_info(SimpleNamespace(
            width=100, height=80, k=[100.0, 0.0, 50.0, 0.0, 100.0, 40.0, 0.0, 0.0, 1.0]
        ))
        state.update_transforms(SimpleNamespace(transforms=[SimpleNamespace(
            header=SimpleNamespace(frame_id="base_link"),
            child_frame_id="camera",
            transform=SimpleNamespace(
                translation=SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            ),
        )]))
        dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<f4")])
        point = np.zeros(1, dtype=dtype)
        point[0]["z"] = 1.0
        point[0]["rgb"] = np.asarray(0x010203, dtype="<u4").view("<f4")
        state.update_cloud("movable", SimpleNamespace(
            width=1, height=1, point_step=16, row_step=16, data=point.tobytes(),
            header=SimpleNamespace(frame_id="base_link"),
        ))
        payload = json.loads(state.json_payload())
        self.assertEqual(payload["camera"]["aligned"], True)
        self.assertEqual(payload["clouds"]["movable"]["projection"][0], [50.0, 40.0, 1.0])

    def test_status_freshness_and_vocabulary(self):
        clock = [100.0]
        import web_visualization.server as server
        original = server.time.monotonic
        server.time.monotonic = lambda: clock[0]
        try:
            state = VisualizationState()
            frame = {"frame_index": 1, "frame_stamp_ns": 10, "mapping_session_id": "s1",
                     "perception_vocabulary": ["tomato", "pot"], "perception_config_verified": True}
            state.update_status(frame)
            clock[0] = 107.0
            state.update_status(frame)
            output = json.loads(state.json_payload())
            self.assertEqual(output["observation_age_s"], 7)
            self.assertEqual(output["perception_vocabulary"], ["tomato", "pot"])
            state.update_status({**frame, "frame_stamp_ns": 11})
            self.assertEqual(json.loads(state.json_payload())["observation_age_s"], 0)
        finally:
            server.time.monotonic = original

    def test_page_assets_and_read_only_routes(self):
        handler_type = make_handler(VisualizationState())
        web = Path(__file__).resolve().parents[2] / "web_visualization" / "web"
        for route, content_type in [("/", "text/html"), ("/index.html", "text/html"),
                                    ("/scene_graph.css", "text/css"),
                                    ("/scene_graph.js", "text/javascript"),
                                    ("/scene_graph_model.mjs", "text/javascript"),
                                    ("/object_state.mjs", "text/javascript"),
                                    ("/api/state", "application/json")]:
            handler = object.__new__(handler_type)
            handler.path = route
            responses = []
            handler._send = lambda kind, body, status=200: responses.append((kind, body, status))
            handler.do_GET()
            kind, body, status = responses[0]
            self.assertTrue(kind.startswith(content_type) and body and status == 200, route)
        html = (web / "index.html").read_text()
        for element in ("graph", "rgb", "existence-belief", "overlay", "bbox-2d-overlay", "bbox-overlay"):
            self.assertIn(f'id="{element}"', html)
        self.assertFalse(hasattr(handler_type, "do_POST"))
        script = (web / "scene_graph.js").read_text()
        self.assertNotIn("/api/planner", script)
        self.assertNotIn("method:", script)


if __name__ == "__main__":
    unittest.main()
