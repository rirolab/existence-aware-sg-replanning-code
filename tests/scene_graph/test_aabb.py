import numpy as np

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.scene_graph import (
    object_submap_world_aabb,
    world_voxel_points_aabb,
)


def _submap_with_cells(points_world: np.ndarray, pose: np.ndarray):
    submap = ObjectSubmap("cup_0001", "blue cup", voxel_size_m=0.1)
    colors = np.zeros((len(points_world), 3), dtype=np.uint8)
    # A newly allocated voxel starts below the submap's active-surface
    # threshold. Three consistent observations make this fixture represent
    # publishable geometry, as the scene-graph adapter will in production.
    for sequence_id in (0, 1, 2):
        submap.integrate_surface(
            points_world, colors, pose, sequence_id=sequence_id
        )
    return submap


def test_aabb_uses_full_voxel_cell_extents_after_translation() -> None:
    pose = np.eye(4)
    pose[:3, 3] = (1.0, -2.0, 0.5)
    submap = _submap_with_cells(
        np.asarray([[1.01, -1.99, 0.51], [1.21, -1.89, 0.61]]), pose
    )

    aabb = object_submap_world_aabb(submap.snapshot(), pose)

    assert aabb is not None
    assert aabb.object_id == "cup_0001"
    np.testing.assert_allclose(aabb.min_xyz, (1.0, -2.0, 0.5))
    np.testing.assert_allclose(aabb.max_xyz, (1.3, -1.8, 0.7))
    assert aabb.source_voxel_count == 2


def test_aabb_encloses_rotated_local_voxel_box() -> None:
    initial_pose = np.eye(4)
    submap = _submap_with_cells(
        np.asarray([[0.01, 0.01, 0.01], [0.11, 0.01, 0.01]]), initial_pose
    )
    rotation_pose = np.eye(4)
    rotation_pose[:3, :3] = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    )
    rotation_pose[:3, 3] = (1.0, 2.0, 3.0)

    aabb = object_submap_world_aabb(submap.snapshot(), rotation_pose)

    assert aabb is not None
    np.testing.assert_allclose(aabb.min_xyz, (0.9, 2.0, 3.0))
    np.testing.assert_allclose(aabb.max_xyz, (1.0, 2.2, 3.1))


def test_aabb_is_absent_when_no_voxels_are_active() -> None:
    submap = ObjectSubmap("cup_0001", "blue cup", voxel_size_m=0.1)

    assert object_submap_world_aabb(submap.snapshot()) is None


def test_world_structure_aabb_uses_full_voxel_cells() -> None:
    aabb = world_voxel_points_aabb(
        "shelf_1",
        "shelf",
        np.asarray([[-0.001, 0.101, 0.5], [0.199, 0.299, 0.5]]),
        0.1,
    )

    assert aabb is not None
    np.testing.assert_allclose(aabb.min_xyz, (-0.1, 0.1, 0.5))
    np.testing.assert_allclose(aabb.max_xyz, (0.2, 0.3, 0.6))
    assert aabb.source_voxel_count == 2


def test_world_structure_aabb_is_absent_without_points() -> None:
    assert world_voxel_points_aabb(
        "countertop_1", "countertop", np.empty((0, 3)), 0.01
    ) is None


def test_world_structure_aabb_can_expand_xy_margin() -> None:
    aabb = world_voxel_points_aabb(
        "countertop_1",
        "countertop",
        np.asarray([[0.05, 0.05, 0.0]]),
        0.1,
        xy_margin_m=0.01,
    )

    assert aabb is not None
    np.testing.assert_allclose(aabb.min_xyz, (-0.01, -0.01, 0.0))
    np.testing.assert_allclose(aabb.max_xyz, (0.11, 0.11, 0.1))


def test_world_structure_aabb_can_ignore_coordinate_tail_outliers() -> None:
    main_points = np.column_stack((
        np.arange(100, dtype=np.float64) * 0.01,
        np.zeros(100, dtype=np.float64),
        np.zeros(100, dtype=np.float64),
    ))
    points = np.vstack((main_points, (-10.0, 0.0, 0.0), (10.0, 0.0, 0.0)))

    aabb = world_voxel_points_aabb(
        "shelf_1",
        "big wooden shelf",
        points,
        0.1,
        coordinate_percentiles=(2.0, 98.0),
    )

    assert aabb is not None
    np.testing.assert_allclose(aabb.min_xyz, (0.0, 0.0, 0.0))
    np.testing.assert_allclose(aabb.max_xyz, (1.0, 0.1, 0.1))
