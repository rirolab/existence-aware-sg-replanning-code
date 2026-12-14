import unittest

import numpy as np

from probabilistic_voxel_sg.geometry.robot_body import (
    RobotBodyOcclusion,
    RobotBodyOcclusionConfig,
    mask_overlap_ratio,
)


class _Camera:
    fx = 10.0
    fy = 10.0
    cx = 4.0
    cy = 4.0


def _provider(*, splat_radius_px=0, missing_support_radius_px=0, close_radius_px=0, effective_margin_m=0.0):
    provider = RobotBodyOcclusion.__new__(RobotBodyOcclusion)
    provider.config = RobotBodyOcclusionConfig(
        enabled=True,
        mesh_cache=None,
        link_prefixes=("arm", "gripper"),
        splat_radius_px=splat_radius_px,
        depth_tolerance_m=0.04,
        missing_support_radius_px=missing_support_radius_px,
        close_radius_px=close_radius_px,
        effective_margin_m=effective_margin_m,
        max_tf_age_ms=100.0,
        mask_overlap_hold_ratio=0.03,
    )
    provider._points_by_link = {
        "arm": np.array([[0.0, 0.0, 1.0]]),
        "gripper": np.array([[0.2, 0.0, 1.0]]),
    }
    return provider


class RobotBodyOcclusionTest(unittest.TestCase):
    def test_keeps_only_depth_matched_urdf_surface(self):
        provider = _provider()
        depth = np.full((9, 9), np.nan, dtype=np.float32)
        depth[4, 4] = 1.02
        depth[4, 6] = 0.80  # Object in front of the predicted gripper is not robot.
        result = provider.mask(depth, _Camera(), {"arm": np.eye(4), "gripper": np.eye(4)})
        self.assertTrue(result.raw_mask[4, 4])
        self.assertFalse(result.raw_mask[4, 6])

    def test_arm_keeps_depth_missing_mesh_surface_only_when_supported(self):
        provider = _provider(splat_radius_px=1, missing_support_radius_px=2)
        depth = np.full((9, 9), np.nan, dtype=np.float32)
        depth[4, 4] = 1.0
        result = provider.mask(depth, _Camera(), {"arm": np.eye(4), "gripper": np.eye(4)})
        self.assertTrue(result.raw_mask[4, 5])

    def test_whole_robot_policy_applies_missing_depth_support_to_gripper(self):
        provider = _provider(splat_radius_px=1, missing_support_radius_px=2)
        depth = np.full((9, 9), np.nan, dtype=np.float32)
        depth[4, 6] = 1.0
        result = provider.mask(depth, _Camera(), {"arm": np.eye(4), "gripper": np.eye(4)})
        self.assertTrue(result.raw_mask[4, 5])

    def test_effective_mask_expands_raw_robot_by_metric_margin(self):
        provider = _provider(effective_margin_m=0.1)
        depth = np.full((9, 9), 1.0, dtype=np.float32)
        result = provider.mask(depth, _Camera(), {"arm": np.eye(4), "gripper": np.eye(4)})
        self.assertTrue(result.effective_mask[4, 5])

    def test_reports_fraction_of_object_mask_covered_by_robot(self):
        object_mask = np.zeros((10, 10), dtype=bool)
        robot_mask = np.zeros((10, 10), dtype=bool)
        object_mask[:2, :5] = True  # ten object pixels
        robot_mask[0, :3] = True    # three are robot-covered
        self.assertAlmostEqual(mask_overlap_ratio(object_mask, robot_mask), 0.3)


if __name__ == "__main__":
    unittest.main()
