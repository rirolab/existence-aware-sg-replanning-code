import numpy as np

from probabilistic_voxel_sg.geometry.workspace import WorkspaceModel
from probabilistic_voxel_sg.scene_graph import finalize_world_geometry


def workspace_model() -> WorkspaceModel:
    return WorkspaceModel(
        origin_world_m=np.zeros(3),
        axes_world=np.eye(3),
        countertop_xy_bounds_m=(
            np.asarray([-1.0, -1.0]),
            np.asarray([1.0, 1.0]),
        ),
        countertop_min_z_m=-0.01,
        sink_xy_bounds_m=None,
        sink_min_z_m=None,
    )


def test_final_geometry_clips_countertop_xy_before_aabb() -> None:
    core = np.column_stack((
        np.linspace(-0.4, 0.4, 100),
        np.linspace(-0.3, 0.3, 100),
        np.full(100, 0.1),
    ))
    points = np.vstack((core, (2.5, 0.0, 0.1), (0.0, -2.5, 0.1)))

    result = finalize_world_geometry(
        "cup_1",
        "cup",
        points,
        0.01,
        workspace_model=workspace_model(),
        clip_countertop_xy_when_anchored=True,
    )

    assert result.countertop_xy_removed_count == 2
    assert np.all(np.abs(result.points_world[:, :2]) <= 1.0)
    assert result.aabb is not None
    assert np.all(result.aabb.min_xyz[:2] >= -1.01)
    assert np.all(result.aabb.max_xyz[:2] <= 1.01)


def test_final_geometry_does_not_clip_object_anchored_outside_countertop() -> None:
    points = np.column_stack((
        np.linspace(2.0, 2.4, 100),
        np.linspace(1.5, 1.9, 100),
        np.full(100, 0.1),
    ))

    result = finalize_world_geometry(
        "potato_1",
        "potato",
        points,
        0.01,
        workspace_model=workspace_model(),
        clip_countertop_xy_when_anchored=True,
    )

    assert result.countertop_xy_removed_count == 0
    assert result.aabb is not None
    assert result.aabb.min_xyz[0] >= 2.0


def test_final_geometry_intersects_robust_aabb_without_retrimming_points() -> None:
    points = np.asarray([
        [-1.5, -0.5, 0.1],
        [-0.5, -0.5, 0.1],
        [0.5, 0.5, 0.2],
        [1.5, 0.5, 0.2],
    ])

    result = finalize_world_geometry(
        "fridge_1",
        "fridge",
        points,
        0.01,
        workspace_model=workspace_model(),
        coordinate_percentiles=(0.0, 100.0),
        intersect_aabb_with_countertop_xy=True,
        apply_workspace_point_filter=False,
    )

    assert len(result.points_world) == len(points)
    assert result.aabb is not None
    assert result.unconstrained_aabb is not None
    assert result.unconstrained_aabb.min_xyz[0] < -1.0
    assert result.unconstrained_aabb.max_xyz[0] > 1.0
    np.testing.assert_allclose(result.aabb.min_xyz[:2], [-1.0, -0.5])
    np.testing.assert_allclose(result.aabb.max_xyz[:2], [1.0, 0.51])


def test_countertop_aabb_stops_at_largest_slab_before_sink() -> None:
    model = WorkspaceModel(
        origin_world_m=np.zeros(3),
        axes_world=np.eye(3),
        countertop_xy_bounds_m=(np.asarray([-1.0, -1.0]), np.asarray([1.0, 1.0])),
        countertop_min_z_m=-0.01,
        sink_xy_bounds_m=(np.asarray([0.2, 0.5]), np.asarray([0.8, 1.0])),
        sink_min_z_m=-0.2,
    )
    points = np.asarray([
        [-1.0, -1.0, 0.0],
        [1.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
    ])

    result = finalize_world_geometry(
        "countertop_1",
        "countertop",
        points,
        0.01,
        workspace_model=model,
        coordinate_percentiles=(0.0, 100.0),
        exclude_sink_from_countertop_aabb=True,
        apply_workspace_point_filter=False,
    )

    assert result.aabb is not None
    np.testing.assert_allclose(result.aabb.min_xyz[:2], [-1.0, -1.0])
    np.testing.assert_allclose(result.aabb.max_xyz[:2], [1.0, 0.5])


def test_sink_aabb_uses_its_own_calibrated_xy_bounds() -> None:
    model = WorkspaceModel(
        origin_world_m=np.zeros(3),
        axes_world=np.eye(3),
        countertop_xy_bounds_m=(np.asarray([-1.0, -1.0]), np.asarray([1.0, 1.0])),
        countertop_min_z_m=-0.01,
        sink_xy_bounds_m=(np.asarray([0.2, 0.5]), np.asarray([0.8, 1.0])),
        sink_min_z_m=-0.2,
    )
    points = np.asarray([
        [0.0, 0.3, -0.2],
        [1.0, 1.2, 0.0],
        [0.5, 0.7, -0.1],
    ])

    result = finalize_world_geometry(
        "sink_1",
        "sink",
        points,
        0.01,
        workspace_model=model,
        coordinate_percentiles=(0.0, 100.0),
        intersect_aabb_with_sink_xy=True,
        apply_workspace_point_filter=False,
    )

    assert result.aabb is not None
    np.testing.assert_allclose(result.aabb.min_xyz[:2], [0.2, 0.5])
    np.testing.assert_allclose(result.aabb.max_xyz[:2], [0.8, 1.0])


def test_sink_full_aabb_keeps_all_observed_basin_points() -> None:
    points = np.asarray([
        [-1.20, -0.80, -0.2],
        [-0.40, -0.20, -0.1],
        [0.70, 0.90, 0.0],
        [1.30, 1.10, -0.1],
    ])

    result = finalize_world_geometry(
        "sink_1",
        "silver sink",
        points,
        0.01,
        workspace_model=workspace_model(),
        coordinate_percentiles=(0.0, 100.0),
        apply_workspace_point_filter=False,
        clip_points_to_final_aabb=True,
    )

    assert result.aabb_clipped_count == 0
    np.testing.assert_allclose(result.points_world, points)
    assert result.aabb is not None
    np.testing.assert_allclose(result.aabb.min_xyz, [-1.20, -0.80, -0.20])
    np.testing.assert_allclose(result.aabb.max_xyz, [1.31, 1.11, 0.01])


def test_final_aabb_clipping_removes_points_outside_workspace_box() -> None:
    points = np.asarray([
        [-1.5, 0.0, 0.1],
        [-0.5, 0.0, 0.1],
        [0.5, 0.0, 0.1],
        [1.5, 0.0, 0.1],
    ])

    result = finalize_world_geometry(
        "fridge_1",
        "fridge",
        points,
        0.01,
        workspace_model=workspace_model(),
        coordinate_percentiles=(0.0, 100.0),
        intersect_aabb_with_countertop_xy=True,
        apply_workspace_point_filter=False,
        clip_points_to_final_aabb=True,
    )

    assert result.aabb_clipped_count == 2
    assert len(result.points_world) == 2
    assert np.all(result.points_world[:, 0] >= -1.0)
    assert np.all(result.points_world[:, 0] <= 1.0)


def test_structure_overhang_expands_countertop_intersection_and_voxel_clip() -> None:
    points = np.asarray([
        [-1.10, 0.0, 0.1],
        [-0.50, 0.0, 0.1],
        [0.50, 0.0, 0.1],
        [1.10, 0.0, 0.1],
    ])

    result = finalize_world_geometry(
        "fridge_1",
        "fridge",
        points,
        0.01,
        workspace_model=workspace_model(),
        coordinate_percentiles=(0.0, 100.0),
        intersect_aabb_with_countertop_xy=True,
        countertop_xy_intersection_margin_m=0.15,
        apply_workspace_point_filter=False,
        clip_points_to_final_aabb=True,
    )

    assert result.aabb_clipped_count == 0
    assert len(result.points_world) == 4
    assert result.aabb is not None
    np.testing.assert_allclose(result.aabb.min_xyz[0], -1.10)
    np.testing.assert_allclose(result.aabb.max_xyz[0], 1.11)


def test_final_geometry_aabb_uses_returned_filtered_points() -> None:
    core = np.column_stack((
        np.linspace(0.0, 0.5, 100),
        np.zeros(100),
        np.full(100, 0.1),
    ))
    points = np.vstack((core, (0.25, 0.0, -1.0)))

    result = finalize_world_geometry(
        "bowl_1", "bowl", points, 0.01, workspace_model=workspace_model()
    )

    assert result.workspace_removed_count == 1
    assert result.aabb is not None
    assert result.aabb.min_xyz[2] >= 0.1 - 1e-9
    expected_voxels = np.unique(
        np.floor(result.points_world / 0.01).astype(np.int64), axis=0
    )
    assert result.aabb.source_voxel_count == len(expected_voxels)


def test_movable_box_cleanup_removes_detached_points_before_container_aabb():
    # Fewer than the percentile gate's 50 points: isolate the shared cleanup.
    core = np.array([[x, y, z] for x in (.005, .015, .025)
                     for y in (.005, .015, .025) for z in (.105, .115, .125)])
    points = np.r_[core, [[.5, .5, .5]]]
    original = points.copy()
    for label in ('big aluminum pot', 'purple onion'):
        result = finalize_world_geometry('object', label, points, .01,
                                         remove_box_outliers=True)
        assert result.box_outlier_removed_count == 1
        assert result.aabb.max_xyz[0] < .04
        np.testing.assert_allclose(result.points_world, core)
    np.testing.assert_array_equal(points, original)
    # Fixed structures keep their previous geometry policy.
    structure = finalize_world_geometry('shelf', 'shelf', points, .01)
    assert structure.box_outlier_removed_count == 0
    assert structure.aabb.max_xyz[0] > .49


def test_observation_bootstrap_uses_common_cleanup_and_cannot_resurrect_box():
    from probabilistic_voxel_sg.scene_graph.observation_bootstrap import ObservationAABBBootstrap
    core = np.array([[x, y, .105] for x in (.005, .015, .025)
                     for y in (.005, .015, .025)])
    points = np.r_[core, [[.5, .5, .5]]]
    bootstrap = ObservationAABBBootstrap()
    pose = np.eye(4)
    bootstrap.observe(points, pose, 1)
    empty = finalize_world_geometry('pot', 'pot', np.empty((0, 3)), .01,
                                    remove_box_outliers=True)
    box, source = bootstrap.resolve(empty, 'pot', 'pot', pose, .01,
                                    remove_box_outliers=True)
    assert source == 'observation_bootstrap'
    assert box.box_outlier_removed_count == 1
    assert box.aabb.max_xyz[0] < .04
    active = finalize_world_geometry('pot', 'pot', core, .01, remove_box_outliers=True)
    bootstrap.resolve(active, 'pot', 'pot', pose, .01, remove_box_outliers=True)
    box, source = bootstrap.resolve(empty, 'pot', 'pot', pose, .01, remove_box_outliers=True)
    assert source == 'unavailable'
    assert box.aabb is None
