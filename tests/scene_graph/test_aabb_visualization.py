import numpy as np

from probabilistic_voxel_sg.scene_graph import WorldAABB
from probabilistic_voxel_sg.visualization.aabb import aabb_wireframe_points


def test_wireframe_has_twelve_segments_with_aabb_endpoints() -> None:
    box = WorldAABB("cup_0001", "blue cup", np.asarray((1.0, 2.0, 3.0)), np.asarray((4.0, 5.0, 6.0)), 8)
    points = aabb_wireframe_points(box)
    assert points.shape == (24, 3)
    np.testing.assert_allclose(points.min(axis=0), box.min_xyz)
    np.testing.assert_allclose(points.max(axis=0), box.max_xyz)
