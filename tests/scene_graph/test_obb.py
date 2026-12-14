import numpy as np
import pytest

from probabilistic_voxel_sg.scene_graph.aabb import WorldAABB
from probabilistic_voxel_sg.scene_graph.obb import (
    WorldOBB, footprint_intersection_area, intersection_volume,
)
from probabilistic_voxel_sg.scene_graph.object_boxes import (
    ObjectBoxTracker, clean_box_points, fit_box,
)
from probabilistic_voxel_sg.scene_graph.spatial_relations import geometry_features
from probabilistic_voxel_sg.visualization.aabb import aabb_wireframe_points


def rotation(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def box(center=(0, 0, 0), half=(1, 1, 1), angle=0):
    return WorldOBB.from_pose('object', 'object', center, rotation(angle), half, 100)


def cloud():
    # Reproducible asymmetric, rotated cuboid surface/volume.
    points = np.random.default_rng(4).uniform(-1, 1, (1000, 3)) * [.05, .025, .015]
    return points @ rotation(.6).T


def test_box_overlap_is_symmetric_and_uses_oriented_volume():
    a, b = box(), box(center=(1, 0, 0))
    assert intersection_volume(a, b) == pytest.approx(4)
    assert footprint_intersection_area(a, b) == pytest.approx(2)
    tilted = box(angle=np.pi/4)
    expected = 16*(np.sqrt(2)-1)
    assert intersection_volume(a, tilted) == pytest.approx(expected)
    assert intersection_volume(tilted, a) == pytest.approx(expected)
    assert intersection_volume(a, a) == pytest.approx(a.volume)
    assert intersection_volume(a, box(center=(2, 0, 0))) == 0
    contained = box(half=(.2, .3, .4), angle=.3)
    assert intersection_volume(a, contained) == pytest.approx(contained.volume)


def test_relations_do_not_infer_contact_from_empty_aabb_corners():
    parent = box(half=(1, .05, .1), angle=np.pi/4)
    child = WorldAABB('child', 'child', np.array([.5, -.6, -.01]), np.array([.6, -.5, .01]), 1)
    envelope = WorldAABB('parent', 'parent', parent.min_xyz, parent.max_xyz, 1)
    assert geometry_features(child, envelope).volume_containment == pytest.approx(1)
    features = geometry_features(child, parent)
    assert features.volume_containment == 0
    assert features.xy_coverage == 0


def test_cleaning_removes_detached_outlier_without_editing_memory():
    points = np.r_[cloud(), [[.5, .5, .5]]]
    before = points.copy()
    cleaned = clean_box_points(points, .01)
    assert len(cleaned) == 1000
    np.testing.assert_array_equal(points, before)
    fitted = fit_box('object', 'object', cleaned, .005)
    assert type(fitted) is WorldAABB
    np.testing.assert_allclose(fitted.min_xyz, cleaned.min(axis=0)-.005)
    np.testing.assert_allclose(fitted.max_xyz, cleaned.max(axis=0)+.005)


def test_tracker_updates_moving_observations_holds_occluded_size_and_clears_empty():
    tracker = ObjectBoxTracker()
    points = cloud()
    pose = np.eye(4)
    initial = tracker.update('o', 'object', pose, points, points, .01, reliable=True)
    # Active map remains unchanged while current RGB-D shape contracts in motion.
    pose[:3, 3] = [1, 0, 0]
    for _ in range(5):
        moving = tracker.update('o', 'object', pose, points+pose[:3, 3],
                                .7*points+pose[:3, 3], .01, reliable=True)
    assert moving.volume < initial.volume
    assert moving.center_xyz[0] == pytest.approx(1, abs=.01)
    pose[:3, 3] = [2, 0, 0]
    held = tracker.update('o', 'object', pose, points+pose[:3, 3],
                         .1*points+pose[:3, 3], .01, reliable=False)
    np.testing.assert_allclose(held.extent_xyz, moving.extent_xyz)
    np.testing.assert_allclose(held.center_xyz-moving.center_xyz, [1, 0, 0])
    assert tracker.update('o', 'object', pose, np.empty((0, 3)), points, .01, reliable=True) is None
    assert tracker.box is None


def test_live_box_stays_world_aligned_when_cloud_and_pose_rotate():
    tracker = ObjectBoxTracker()
    points = cloud()+[.02, -.01, 0]
    pose = np.eye(4)
    initial = tracker.update('o', 'object', pose, points, points, .01, reliable=True)
    pose[:3, :3] = rotation(1.1)
    pose[:3, 3] = [1, 2, 0]
    transformed = points @ pose[:3, :3].T+pose[:3, 3]
    held = tracker.update('o', 'object', pose, transformed, transformed, .01, reliable=False)
    np.testing.assert_allclose(held.extent_xyz, initial.extent_xyz)
    np.testing.assert_allclose(held.center_xyz, pose[:3, :3] @ initial.center_xyz+pose[:3, 3])
    for _ in range(3):
        current = tracker.update('o', 'object', pose, transformed, transformed, .01, reliable=True)
        assert type(current) is WorldAABB
        corners = current.corners_world
        for index in range(8):
            for bit in (1, 2, 4):
                edge = corners[index ^ bit]-corners[index]
                assert np.count_nonzero(np.abs(edge)>1e-10) == 1
