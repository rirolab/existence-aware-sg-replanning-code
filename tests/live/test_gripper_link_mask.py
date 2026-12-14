from types import SimpleNamespace

import numpy as np

from probabilistic_voxel_sg.geometry.robot_body import RobotBodyOcclusion


def test_raw_mask_for_links_excludes_arm_surface_points():
    body = RobotBodyOcclusion.__new__(RobotBodyOcclusion)
    body.config = SimpleNamespace(splat_radius_px=0, depth_tolerance_m=0.04, missing_support_radius_px=0, close_radius_px=0)
    body._points_by_link = {
        "arm_r_link1": np.asarray([[0.0, 0.0, 1.0]]),
        "gripper_r_tip": np.asarray([[1.0, 0.0, 1.0]]),
    }
    intrinsics = SimpleNamespace(fx=1.0, fy=1.0, cx=2.0, cy=2.0)
    depth = np.full((5, 5), np.nan, dtype=np.float32)
    depth[2, 2] = 1.0
    depth[2, 3] = 1.0
    transforms = {name: np.eye(4) for name in body._points_by_link}

    mask = body.raw_mask_for_links(depth, intrinsics, transforms, ["gripper_r_tip"])

    assert not mask[2, 2]
    assert mask[2, 3]
