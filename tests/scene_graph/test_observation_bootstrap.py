import numpy as np

from probabilistic_voxel_sg.mapping.submap.map import ObjectSubmap
from probabilistic_voxel_sg.scene_graph import (
    SpatialRelationConfig, WorldAABB, finalize_world_geometry,
)
from probabilistic_voxel_sg.scene_graph.observation_bootstrap import ObservationAABBBootstrap
from probabilistic_voxel_sg.runtime.node import build_spatial_relation_status


def geometry(points):
    return finalize_world_geometry("bowl", "green bowl", points, .01)


def test_registration_observation_connects_before_voxel_activation():
    points = np.asarray([[-.04, -.04, .005], [.04, .04, .055]])
    submap = ObjectSubmap("bowl", "green bowl", voxel_size_m=.01)
    submap.integrate_surface(points, np.zeros((2, 3), dtype=np.uint8),
                             np.eye(4), sequence_id=1, observation_weight=.87)
    assert submap.active_voxel_count == 0
    active = geometry(submap.snapshot().points_world(np.eye(4)))
    bootstrap = ObservationAABBBootstrap()
    bootstrap.observe(points, np.eye(4), 1)
    resolved, source = bootstrap.resolve(active, "bowl", "green bowl", np.eye(4), .01)
    assert source == "observation_bootstrap"
    assert resolved.aabb is not None
    counter = WorldAABB("counter", "countertop", np.array([-1., -1., -.1]),
                        np.array([1., 1., 0.]), 10)
    edges, _ = build_spatial_relation_status([resolved.aabb, counter], SpatialRelationConfig())
    assert any(e['child'] == 'bowl' and e['relation'] == 'on' for e in edges)
    assert submap.active_voxel_count == 0  # No evidence is fabricated by the box.


def test_pose_following_and_one_way_handoff():
    points = np.asarray([[0., 0., .1], [.1, .1, .2]])
    bootstrap = ObservationAABBBootstrap()
    pose = np.eye(4)
    bootstrap.observe(points, pose, 3)
    pose[0, 3] = 1.
    empty = geometry(np.empty((0, 3)))
    before, source = bootstrap.resolve(empty, "bowl", "green bowl", pose, .01)
    assert source == "observation_bootstrap"
    assert before.aabb.min_xyz[0] == 1.
    active = geometry(points + [1., 0., 0.])
    after, source = bootstrap.resolve(active, "bowl", "green bowl", pose, .01)
    assert after is active
    assert source == "accumulated_voxels"
    assert bootstrap._points_local is None
    bootstrap.observe(points, pose, 5)
    missing, source = bootstrap.resolve(empty, "bowl", "green bowl", pose, .01)
    assert source == "unavailable"
    assert missing.aabb is None


def test_missing_observation_does_not_create_box():
    bootstrap = ObservationAABBBootstrap()
    bootstrap.observe(np.empty((0, 3)), np.eye(4), 1)
    result, source = bootstrap.resolve(geometry(np.empty((0, 3))), "bowl", "green bowl", np.eye(4), .01)
    assert result.aabb is None
    assert source == "unavailable"
