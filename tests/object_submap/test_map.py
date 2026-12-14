import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.submap import MovableObjectMap, ObjectSubmap


def translated_pose(x: float, y: float = 0.0, z: float = 0.0) -> np.ndarray:
    transform = np.eye(4)
    transform[:3, 3] = [x, y, z]
    return transform


def test_object_motion_updates_pose_without_leaving_world_fixed_voxel_trails() -> None:
    submap = ObjectSubmap("green-bowl-1", "green bowl", voxel_size_m=0.1)
    colors = np.asarray([[10, 20, 30]], dtype=np.uint8)

    first = submap.integrate_surface(
        np.asarray([[0.01, 0.01, 0.01]]),
        colors,
        translated_pose(0.0),
        sequence_id=10,
    )
    moved = submap.integrate_surface(
        np.asarray([[1.01, 0.01, 0.01]]),
        colors,
        translated_pose(1.0),
        sequence_id=11,
    )

    assert first.allocated_voxel_count == 1
    assert moved.allocated_voxel_count == 0
    snapshot = submap.snapshot()
    assert snapshot.voxel_count == 1
    np.testing.assert_array_equal(snapshot.voxel_indices_object, [[0, 0, 0]])
    np.testing.assert_allclose(snapshot.points_world(), [[1.05, 0.05, 0.05]])
    np.testing.assert_array_equal(snapshot.observation_counts, [2])


def test_changed_object_surface_can_allocate_new_local_geometry() -> None:
    submap = ObjectSubmap("pot-1", "pot", voxel_size_m=0.1)
    pose = translated_pose(0.0)
    colors = np.zeros((1, 3), dtype=np.uint8)
    submap.integrate_surface(
        np.asarray([[0.01, 0.01, 0.01]]), colors, pose, sequence_id=1
    )

    update = submap.integrate_surface(
        np.asarray([[0.21, 0.01, 0.01]]), colors, pose, sequence_id=2
    )

    assert update.allocated_voxel_count == 1
    assert submap.allocated_voxel_count == 2


def test_movable_object_map_rejects_label_change_for_same_persistent_id() -> None:
    object_map = MovableObjectMap(voxel_size_m=0.1)
    values = dict(
        object_id="object-1",
        points_world=np.asarray([[0.0, 0.0, 0.0]]),
        colors_rgb=np.zeros((1, 3), dtype=np.uint8),
        T_world_object=np.eye(4),
        sequence_id=1,
    )
    object_map.integrate_surface(label="bowl", **values)

    with pytest.raises(ValueError, match="cannot change labels"):
        object_map.integrate_surface(label="basket", **values)


def depth_frame(depth: np.ndarray) -> RGBDFrame:
    values = np.asarray(depth, dtype=np.float32)
    return RGBDFrame(
        rgb=np.zeros((*values.shape, 3), dtype=np.uint8),
        depth_m=values,
        intrinsics=CameraIntrinsics(10.0, 10.0, 1.0, 1.0, values.shape[1], values.shape[0]),
        pose=CameraPose.identity(),
        timestamp_s=0.0,
        frame_id="camera",
    )


def test_empirical_old_voxel_evidence_updates_voxel_and_normalizes_object_term() -> None:
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    for sequence_id in (0, 1, 2):
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]),
            np.asarray([[10, 20, 30]], dtype=np.uint8),
            np.eye(4),
            sequence_id=sequence_id,
        )
    before = submap.snapshot()

    update = submap.apply_unassociated_voxel_evidence(
        before.voxel_indices_object,
        np.asarray([-0.25], dtype=np.float32),
        stored_voxel_count=before.voxel_count,
    )

    after = submap.snapshot()
    np.testing.assert_allclose(
        after.voxel_occupancy_log_odds,
        before.voxel_occupancy_log_odds - 0.25,
    )
    assert update.updated_voxel_count == 1
    assert update.weakened_voxel_count == 1
    assert update.strengthened_voxel_count == 0
    assert update.g_sum == pytest.approx(-0.25)
    assert update.object_log_odds_evidence == 0.0


def test_empirical_coverage_gate_keeps_object_term_neutral_but_updates_voxel() -> None:
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    for sequence_id in (0, 1, 2):
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]),
            np.asarray([[10, 20, 30]], dtype=np.uint8),
            np.eye(4),
            sequence_id=sequence_id,
        )
    before = submap.snapshot()

    update = submap.apply_unassociated_voxel_evidence(
        before.voxel_indices_object,
        np.asarray([-0.25], dtype=np.float32),
        stored_voxel_count=before.voxel_count,
        apply_object_evidence=False,
    )

    after = submap.snapshot()
    np.testing.assert_allclose(
        after.voxel_occupancy_log_odds,
        before.voxel_occupancy_log_odds - 0.25,
    )
    assert update.object_evidence_gated
    assert update.object_log_odds_evidence == 0.0


def test_reference_voxel_color_is_fixed_at_initial_cell_representative() -> None:
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    points = np.asarray([
        [0.01, 0.01, 1.01],
        [0.02, 0.02, 1.01],
        [0.09, 0.09, 1.01],
    ])
    initial_colors = np.asarray([
        [255, 0, 0],
        [0, 255, 0],
        [0, 0, 255],
    ], dtype=np.uint8)
    submap.integrate_surface(points, initial_colors, np.eye(4), sequence_id=0)
    submap.integrate_surface(
        points,
        np.full((3, 3), 127, dtype=np.uint8),
        np.eye(4),
        sequence_id=1,
    )

    snapshot = submap.snapshot()

    np.testing.assert_array_equal(snapshot.reference_colors_rgb, [[0, 255, 0]])


def test_empty_submap_returns_zero_empirical_evidence() -> None:
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    snapshot = submap.snapshot()

    update = submap.apply_unassociated_voxel_evidence(
        snapshot.voxel_indices_object,
        np.empty(0, dtype=np.float32),
        stored_voxel_count=snapshot.voxel_count,
    )

    assert update.stored_voxel_count == 0
    assert update.g_sum == 0.0
    assert update.object_log_odds_evidence == 0.0


