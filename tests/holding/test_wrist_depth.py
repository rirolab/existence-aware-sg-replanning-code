import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics
from probabilistic_voxel_sg.holding.wrist_depth import align_wrist_depth_to_color


def test_identity_wrist_depth_alignment_keeps_nearest_surface():
    intrinsics = CameraIntrinsics(10, 10, 1, 1, 3, 3)
    depth = np.zeros((3, 3), dtype=np.float32)
    depth[1, 1] = 0.7
    aligned = align_wrist_depth_to_color(
        depth, depth_intrinsics=intrinsics, color_intrinsics=intrinsics,
        rotation_depth_to_color=np.eye(3), translation_depth_to_color_m=np.zeros(3),
    )

    assert np.isclose(aligned[1, 1], 0.7)
