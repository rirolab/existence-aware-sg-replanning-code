"""Unit tests for per-run live status persistence."""

import csv
import json
from pathlib import Path
import tempfile
import unittest

from probabilistic_voxel_sg.runtime.status_log import StatusRunLogger


class StatusRunLoggerTest(unittest.TestCase):
    def test_creates_isolated_run_with_configs_and_jsonl(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            scene = root / "scene.json"
            policy = root / "policy.yaml"
            scene.write_text('{"scene_id":"unit"}\n', encoding="utf-8")
            policy.write_text("registration: {}\n", encoding="utf-8")
            logger = StatusRunLogger(root / "runs", scene_config=scene, registration_config=policy)
            logger.write({
                "frame_index": 3,
                "timestamp_s": 1.5,
                "association_measurements": [],
                "objects": [{
                    "object_id": "cup_0001",
                    "label": "cup",
                    "existence_probability": 0.9,
                    "existence_log_odds": 2.197,
                    "existence_prior_probability": 0.8,
                    "existence_prior_log_odds": 1.386,
                    "existence_log_odds_delta": 0.811,
                    "positive_detection_evidence": 0.811,
                    "current_detection_confidence": 0.9,
                    "observed": True,
                    "tracker_track_id": 7,
                    "position_world_m": [1.0, 2.0, 3.0],
                    "local_active_voxel_count": 12,
                    "geometry_updated": True,
                    "geometry_update_reason": "observed",
                    "direct_motion_evidence": None,
                    "old_projection_overlap": None,
                    "last_reliable_bbox_xyxy": [10.0, 20.0, 30.0, 40.0],
                    "current_bbox_xyxy": [11.0, 20.0, 31.0, 40.0],
                    "bbox_motion_probability": 0.25,
                    "motion_consistency_probability": 0.75,
                    "visibility_probability": 1.0,
                    "field_of_view_fraction": 1.0,
                    "valid_depth_fraction": 1.0,
                    "mean_empty_probability": 0.0,
                    "occlusion_probability": 0.0,
                    "empty_space_probability": 0.0,
                    "negative_existence_evidence": 0.0,
                    "empirical_object_log_odds_evidence": None,
                    "negative_depth_evidence": 0.0,
                    "reassociation_probability": None,
                }],
            })
            logger.write_event({
                "frame_index": 3,
                "event_type": "object_added",
                "object_id": "cup_0001",
            })
            image_path = logger.write_rgb_jpeg(3, b"jpeg-bytes")
            lifting_path = logger.write_lifting_debug_jpeg("basket_0001", 3, b"lifting-jpeg")
            logger.close()
            self.assertTrue((logger.run_dir / "scene.json").is_file())
            self.assertTrue((logger.run_dir / "policy.yaml").is_file())
            saved = (logger.run_dir / "status.jsonl").read_text(encoding="utf-8")
            self.assertEqual(json.loads(saved)["frame_index"], 3)
            self.assertEqual((logger.run_dir / image_path).read_bytes(), b"jpeg-bytes")
            self.assertEqual((logger.run_dir / lifting_path).read_bytes(), b"lifting-jpeg")
            self.assertTrue((logger.run_dir / "objects.csv").is_file())
            with (logger.run_dir / "objects.csv").open(
                encoding="utf-8", newline=""
            ) as stream:
                object_row = next(csv.DictReader(stream))
            self.assertEqual(
                json.loads(object_row["last_reliable_bbox_xyxy"]),
                [10.0, 20.0, 30.0, 40.0],
            )
            self.assertEqual(
                json.loads(object_row["current_bbox_xyxy"]),
                [11.0, 20.0, 31.0, 40.0],
            )
            self.assertEqual(float(object_row["bbox_motion_probability"]), 0.25)
            self.assertEqual(
                float(object_row["positive_detection_evidence"]), 0.811
            )
            self.assertEqual(object_row["empirical_object_log_odds_evidence"], "")
            self.assertTrue((logger.run_dir / "events.jsonl").is_file())
            self.assertTrue((logger.run_dir / "summary.json").is_file())
            self.assertTrue((logger.run_dir / "report.html").is_file())


if __name__ == "__main__":
    unittest.main()
