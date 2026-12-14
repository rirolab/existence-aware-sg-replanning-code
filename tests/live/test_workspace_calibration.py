import unittest
from dataclasses import replace

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.geometry import (
    WorkspaceCalibrator,
    WorkspaceCalibrationConfig,
    filter_workspace_points,
)
from probabilistic_voxel_sg.geometry.workspace import _largest_dbscan_cluster


def calibrated_frame() -> RGBDFrame:
    depth = np.full((20, 20), 1.0, dtype=np.float32)
    depth[7:13, 7:13] = 1.2  # sink bottom lies 20 cm below the countertop.
    return RGBDFrame(
        rgb=np.zeros((20, 20, 3), dtype=np.uint8),
        depth_m=depth,
        intrinsics=CameraIntrinsics(20.0, 20.0, 9.5, 9.5, 20, 20),
        # Optical z looks downward; countertop is world z=0.
        pose=CameraPose(np.asarray([
            [1.0, 0.0, 0.0, 0.0],
            [0.0, -1.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ])),
        timestamp_s=0.0,
        frame_id="camera",
    )


class WorkspaceCalibrationTest(unittest.TestCase):
    def test_scene_without_sink_disables_sink_collection(self):
        frame = calibrated_frame()
        calibrator = WorkspaceCalibrator(
            WorkspaceCalibrationConfig(warmup_frames=1, min_countertop_points=20),
            structural_labels=("countertop", "big wooden shelf"),
            sink_enabled=False,
        )

        model = calibrator.update(frame, {
            "countertop": np.ones((20, 20), dtype=bool),
            "silver sink": np.ones((20, 20), dtype=bool),
        })

        self.assertIsNotNone(model)
        self.assertFalse(calibrator.sink_enabled)
        self.assertEqual(calibrator.sink_observation_count, 0)
        self.assertNotIn("silver sink", calibrator.calibration_labels)
        self.assertNotIn(
            "silver sink", calibrator.status()["last_frame_diagnostics"]["targets"]
        )
        self.assertIsNone(model.sink_min_z_m)

    def test_status_explains_missing_and_accepted_calibration_masks(self):
        frame = calibrated_frame()
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=3, min_countertop_points=20, min_sink_points=10,
        ))

        calibrator.update(frame, {"silver sink": np.ones((20, 20), dtype=bool)})
        status = calibrator.status()
        countertop = status["last_frame_diagnostics"]["targets"]["countertop"]
        self.assertFalse(countertop["mask_present"])
        self.assertEqual(countertop["reason"], "missing_mask")
        self.assertEqual(status["rejection_counts"]["countertop"]["missing_mask"], 1)

        calibrator.update(
            frame,
            {"countertop": np.ones((20, 20), dtype=bool)},
            detector_scores_by_label={"countertop": 0.73},
        )
        countertop = calibrator.status()["last_frame_diagnostics"]["targets"]["countertop"]
        self.assertTrue(countertop["accepted"])
        self.assertEqual(countertop["reason"], "accepted")
        self.assertEqual(countertop["detector_score"], 0.73)
        self.assertGreaterEqual(countertop["valid_depth_points"], 20)

    def test_structure_dbscan_keeps_largest_cluster_and_drops_sparse_tail(self):
        largest = np.asarray([
            [0.00, 0.00, 0.00], [0.01, 0.00, 0.00],
            [0.00, 0.01, 0.00], [0.01, 0.01, 0.00],
            [0.02, 0.01, 0.00],
        ])
        smaller = np.asarray([
            [1.00, 1.00, 1.00], [1.01, 1.00, 1.00],
            [1.00, 1.01, 1.00], [1.01, 1.01, 1.00],
        ])
        noise = np.asarray([[3.0, 3.0, 3.0]])

        kept = _largest_dbscan_cluster(
            np.vstack((largest, smaller, noise)), eps_m=0.03, min_samples=3
        )

        self.assertEqual(len(kept), len(largest))
        kept = kept[np.lexsort((kept[:, 2], kept[:, 1], kept[:, 0]))]
        largest = largest[np.lexsort((largest[:, 2], largest[:, 1], largest[:, 0]))]
        np.testing.assert_allclose(kept, largest)

    def _model(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        countertop[7:13, 7:13] = False
        sink = np.zeros((20, 20), dtype=bool)
        sink[7:13, 7:13] = True
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=3,
            sink_min_frames=2,
            min_countertop_points=30,
            min_sink_points=20,
            max_points_per_frame=500,
        ))
        for _ in range(3):
            calibrator.update(frame, {"countertop": countertop, "silver sink": sink})
        self.assertTrue(calibrator.ready)
        self.assertIsNotNone(calibrator.model)
        self.assertIsNotNone(calibrator.model.sink_min_z_m)
        return calibrator.model

    @staticmethod
    def _world(model, local):
        return model.origin_world_m + np.asarray(local) @ model.axes_world.T

    def test_countertop_below_plane_is_removed_but_above_surface_is_retained(self):
        model = self._model()
        lower, upper = model.countertop_xy_bounds_m
        point_xy = (lower + upper) / 2.0
        # Choose a countertop location outside the sink footprint.
        point_xy[0] = lower[0] + 0.05 * (upper[0] - lower[0])
        points = np.vstack((
            self._world(model, [point_xy[0], point_xy[1], -0.03]),
            self._world(model, [point_xy[0], point_xy[1], 0.04]),
        ))
        result = filter_workspace_points(points, model)
        np.testing.assert_array_equal(result.kept_indices, [1])
        self.assertEqual(result.countertop_removed_count, 1)
        self.assertEqual(result.sink_removed_count, 0)

    def test_sink_uses_its_own_lower_limit_instead_of_countertop_plane(self):
        model = self._model()
        lower, upper = model.sink_xy_bounds_m
        point_xy = (lower + upper) / 2.0
        sink_min_z = float(model.sink_min_z_m)
        points = np.vstack((
            self._world(model, [point_xy[0], point_xy[1], sink_min_z - 0.03]),
            self._world(model, [point_xy[0], point_xy[1], sink_min_z + 0.03]),
        ))
        result = filter_workspace_points(points, model)
        np.testing.assert_array_equal(result.kept_indices, [1])
        self.assertEqual(result.countertop_removed_count, 0)
        self.assertEqual(result.sink_removed_count, 1)

    def test_countertop_image_support_removes_bad_depth_with_corrupted_world_xy(self):
        model = self._model()
        # A bad depth value moves reconstructed XY beyond the tabletop bounds.
        # The workspace rule must still reject it below the fixed surface.
        outside = self._world(model, [2.0, 2.0, -0.04])
        result = filter_workspace_points(
            np.asarray([outside]), model,
            pixels_uv=np.asarray([[19, 19]], dtype=np.int64),
        )
        np.testing.assert_array_equal(result.kept_indices, [])
        self.assertEqual(result.countertop_removed_count, 1)

    def test_startup_structural_label_is_exported_as_fixed_surface(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        shelf = np.zeros((20, 20), dtype=bool)
        shelf[:5, :5] = True
        calibrator = WorkspaceCalibrator(
            WorkspaceCalibrationConfig(
                warmup_frames=1, min_countertop_points=20,
                min_sink_points=1, max_points_per_frame=500,
            ),
            structural_labels=("big wooden shelf",),
        )
        calibrator.update(frame, {"countertop": countertop, "big wooden shelf": shelf})
        surfaces = calibrator.structural_surface_points(0.01)
        self.assertIn("countertop", surfaces)
        self.assertIn("big wooden shelf", surfaces)
        self.assertGreater(len(surfaces["big wooden shelf"]), 0)

    def test_fixed_stove_drops_points_below_countertop_plane(self):
        frame = calibrated_frame()
        depth = frame.depth_m.copy()
        depth[2:5, 2:5] = 1.20
        depth[15:18, 15:18] = 0.80
        frame = replace(frame, depth_m=depth)
        countertop = np.ones((20, 20), dtype=bool)
        countertop[2:5, 2:5] = False
        countertop[15:18, 15:18] = False
        stove = np.zeros((20, 20), dtype=bool)
        stove[2:5, 2:5] = True
        stove[15:18, 15:18] = True
        calibrator = WorkspaceCalibrator(
            WorkspaceCalibrationConfig(
                warmup_frames=1,
                min_countertop_points=10,
                max_points_per_frame=500,
            ),
            structural_labels=("black tabletop gas stove",),
        )

        calibrator.update(frame, {
            "countertop": countertop,
            "black tabletop gas stove": stove,
        })

        points = calibrator.structural_surface_points(0.001)[
            "black tabletop gas stove"
        ]
        local_z = calibrator.model.to_countertop(points)[:, 2]
        self.assertTrue(np.all(local_z >= -0.01 - 1e-9))
        self.assertEqual(
            calibrator.status()["structure_workspace_filter_counts"]
            ["black tabletop gas stove"],
            {"input": 18, "kept": 9},
        )
        status = calibrator.status()
        self.assertIn("raw", status["structure_stage_bounds"][
            "black tabletop gas stove"
        ])
        support = status["depth_support_frames"]["black tabletop gas stove"][0]
        self.assertGreater(support["valid_depth_pixels"], 0)
        self.assertLessEqual(support["valid_depth_fraction"], 1.0)

    def test_countertop_and_sink_use_only_observed_samples(self):
        model = self._model()
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig())
        calibrator.model = model
        sink_point = model.origin_world_m + np.asarray([0.04, 0.05, model.sink_min_z_m]) @ model.axes_world.T
        calibrator._countertop_surface_samples = [np.asarray([model.origin_world_m])]
        calibrator._sink_surface_samples = [np.asarray([sink_point])]
        surfaces = calibrator.structural_surface_points(0.05)
        np.testing.assert_allclose(surfaces["countertop"], [model.origin_world_m])
        np.testing.assert_allclose(surfaces["silver sink"], [sink_point])

    def test_sink_structure_samples_stay_between_basin_floor_and_countertop(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        countertop[7:13, 7:13] = False
        sink = np.zeros((20, 20), dtype=bool)
        sink[7:13, 7:13] = True
        # One sink-mask pixel is above the counter, another is an implausibly
        # deep return.  Neither belongs in the fixed sink surface.
        depth = frame.depth_m.copy()
        depth[7, 7] = 0.85
        depth[7, 8] = 1.45
        frame = replace(frame, depth_m=depth)
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=1, sink_min_frames=1, min_countertop_points=30,
            min_sink_points=20, max_points_per_frame=500, sink_z_percentile=5.0,
        ))
        calibrator.update(frame, {"countertop": countertop, "silver sink": sink})
        model = calibrator.model
        self.assertIsNotNone(model)
        points = calibrator.structural_surface_points(0.001)["silver sink"]
        local_z = model.to_countertop(points)[:, 2]
        self.assertTrue(np.all(local_z >= model.sink_min_z_m))
        self.assertTrue(np.all(local_z <= 0.0))

    def test_ransac_rejects_high_points_inside_countertop_mask(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        # A raised object can be inside the SAM countertop mask.  RANSAC must
        # retain the dominant z=0 support surface rather than tilt toward it.
        depth = frame.depth_m.copy()
        depth[4:7, 4:7] = 0.65
        frame = replace(frame, depth_m=depth)
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=1, min_countertop_points=30, max_points_per_frame=500,
        ))
        calibrator.update(frame, {"countertop": countertop})
        self.assertTrue(calibrator.ready)
        self.assertGreater(calibrator.model.countertop_plane_inlier_ratio, 0.5)
        self.assertGreater(abs(calibrator.model.countertop_normal_world[2]), 0.99)

    def test_countertop_margin_expands_xy_bounds_by_one_centimetre(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        without_margin = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=1, min_countertop_points=30,
            countertop_xy_margin_m=0.0,
        ))
        with_margin = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=1, min_countertop_points=30,
            countertop_xy_margin_m=0.01,
        ))

        without_margin.update(frame, {"countertop": countertop})
        with_margin.update(frame, {"countertop": countertop})

        np.testing.assert_allclose(
            with_margin.model.countertop_xy_bounds_m[0],
            without_margin.model.countertop_xy_bounds_m[0] - 0.01,
        )
        np.testing.assert_allclose(
            with_margin.model.countertop_xy_bounds_m[1],
            without_margin.model.countertop_xy_bounds_m[1] + 0.01,
        )

    def test_fixed_workspace_structures_keep_samples_for_late_aabb_intersection(self):
        frame = calibrated_frame()
        countertop = np.zeros((20, 20), dtype=bool)
        countertop[4:16, 4:16] = True
        shelf = np.ones((20, 20), dtype=bool)
        refrigerator = np.ones((20, 20), dtype=bool)
        stove = np.ones((20, 20), dtype=bool)
        sink = np.ones((20, 20), dtype=bool)
        calibrator = WorkspaceCalibrator(
            WorkspaceCalibrationConfig(
                warmup_frames=1,
                sink_min_frames=1,
                min_countertop_points=30,
                min_sink_points=20,
                max_points_per_frame=500,
                countertop_xy_margin_m=0.01,
            ),
            structural_labels=(
                "big wooden shelf",
                "compact refrigerator",
                "black tabletop gas stove",
            ),
        )

        calibrator.update(frame, {
            "countertop": countertop,
            "silver sink": sink,
            "big wooden shelf": shelf,
            "compact refrigerator": refrigerator,
            "black tabletop gas stove": stove,
        })

        surfaces = calibrator.structural_surface_points(0.001)
        for label in (
            "big wooden shelf",
            "compact refrigerator",
            "black tabletop gas stove",
        ):
            local_xy = calibrator.model.to_countertop(surfaces[label])[:, :2]
            lower, upper = calibrator.model.countertop_xy_bounds_m
            self.assertTrue(
                np.any(local_xy < lower - 1e-9)
                or np.any(local_xy > upper + 1e-9)
            )
        self.assertIn("silver sink", surfaces)
        self.assertEqual(
            set(calibrator.status()["structure_dbscan_counts"]),
            {
                "big wooden shelf",
                "compact refrigerator",
                "black tabletop gas stove",
            },
        )

    def test_surface_points_can_be_released_after_fixed_geometry_cache(self):
        frame = calibrated_frame()
        countertop = np.ones((20, 20), dtype=bool)
        calibrator = WorkspaceCalibrator(WorkspaceCalibrationConfig(
            warmup_frames=1,
            min_countertop_points=30,
            max_points_per_frame=500,
        ))
        calibrator.update(frame, {"countertop": countertop})
        model = calibrator.model
        observation_count = calibrator.countertop_observation_count

        calibrator.release_surface_points()

        self.assertIs(calibrator.model, model)
        self.assertEqual(calibrator.countertop_observation_count, observation_count)
        self.assertTrue(calibrator.status()["surface_points_released"])
        self.assertEqual(calibrator.structural_surface_points(0.01), {})
        with self.assertRaises(RuntimeError):
            WorkspaceCalibrator(
                WorkspaceCalibrationConfig()
            ).release_surface_points()


if __name__ == "__main__":
    unittest.main()
