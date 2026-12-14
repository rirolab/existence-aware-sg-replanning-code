"""The RGB reference and residual ray must describe the same measured point."""
from dataclasses import replace

import numpy as np
import pytest

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, Detection2D, InstanceMask, RGBDFrame
from probabilistic_voxel_sg.geometry.lifting.backprojection import backproject_valid_pixels
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.mapping.occupancy import evaluate_unassociated_old_voxels, evaluate_z_likelihood_shadow, ZLikelihoodLookup
from probabilistic_voxel_sg.mapping.occupancy.depth_residual import project_old_map_to_depth
from probabilistic_voxel_sg.runtime.status_log import StatusRunLogger


def transform(angle, translation):
    pose = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    pose[:3, :3] = [[c, 0., s], [0., 1., 0.], [-s, 0., c]]
    pose[:3, 3] = translation
    return pose


def fixture(size, camera_pose, object_pose):
    height, width = 24, 32
    rng = np.random.default_rng(11)
    # Per-pixel texture makes a one-pixel displacement observable.
    rgb = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    depth = np.full((height, width), 1.013, dtype=np.float32)
    frame = RGBDFrame(rgb=rgb, depth_m=depth,
        intrinsics=CameraIntrinsics(110., 112., 15.3, 11.7, width, height),
        pose=CameraPose(camera_pose), timestamp_s=0., frame_id="test")
    mask = np.zeros((height, width), dtype=bool)
    mask[3:-3, 3:-3] = True
    detection = Detection2D((3, 3, width-3, height-3), "tray", .9)
    cloud = backproject_valid_pixels(frame, InstanceMask(detection=detection, mask=mask), mask)
    world = cloud.points_camera.astype(np.float64) @ camera_pose[:3, :3].T + camera_pose[:3, 3]
    submap = ObjectSubmap("tray", "tray", voxel_size_m=size)
    for i in range(2):
        submap.integrate_surface(world, cloud.colors_rgb, object_pose, sequence_id=i)
    return submap, frame, world, cloud.colors_rgb


@pytest.mark.parametrize("size", [.01, .02, .03, .1])
@pytest.mark.parametrize("moved", [False, True])
def test_same_frame_reprojection_has_zero_color_residual(size, moved):
    camera = transform(.37, [.3, -.2, .15]) if moved else np.eye(4)
    pose = transform(-.23, [-.1, .11, .25]) if moved else np.eye(4)
    submap, frame, world, colors = fixture(size, camera, pose)
    snapshot = submap.snapshot()
    result = evaluate_unassociated_old_voxels(snapshot, frame, T_world_object=pose, head_exclusion_mask=None)
    assert result.stored_voxel_count > 0 and len(result.color_residual) > 0
    np.testing.assert_array_equal(result.color_residual, 0.)
    np.testing.assert_allclose(result.residual_m, 0., atol=2e-7)
    # Geometry for existing visualization/boxes remains quantized cell centers.
    centers = (snapshot.voxel_indices_object + .5) * size
    np.testing.assert_allclose(snapshot.points_world(), centers @ pose[:3, :3].T + pose[:3, 3])
    assert not np.allclose(snapshot.reference_points_object, centers)
    projected = project_old_map_to_depth(snapshot.reference_points_world(), frame.depth_m,
                                         frame.intrinsics, frame.pose, patch_radius_px=0)
    u, v = projected.pixels_uv.T
    np.testing.assert_array_equal(snapshot.reference_colors_rgb, frame.rgb[v, u])
    lookup = ZLikelihoodLookup(depth_edges_m=np.array([-.01, .01]),
        color_edges_rgb=np.array([0., 510.]), log_likelihood_ratio=np.array([[-2.], [1.], [3.]]),
        occlusion_threshold_m=.03)
    shadow = evaluate_z_likelihood_shadow(snapshot, frame, T_world_object=pose, lookup=lookup)
    assert shadow.color_residual_median == 0.


def test_reference_pair_is_frozen_copied_and_follows_object_pose():
    submap, frame, world, colors = fixture(.03, np.eye(4), np.eye(4))
    old = submap.snapshot()
    assert not old.reference_points_object.flags.writeable
    assert not old.reference_colors_rgb.flags.writeable
    submap.integrate_surface(world, 255-colors, np.eye(4), sequence_id=2)
    new = submap.snapshot()
    np.testing.assert_array_equal(new.reference_points_object, old.reference_points_object)
    np.testing.assert_array_equal(new.reference_colors_rgb, old.reference_colors_rgb)
    pose = transform(.5, [.1, .2, .3])
    np.testing.assert_allclose(new.reference_points_world(pose),
        new.reference_points_object @ pose[:3, :3].T + pose[:3, 3])
    state = next(iter(submap._voxels.values()))
    saved_points = old.reference_points_object.copy()
    state.reference_point_object[:] += .001
    np.testing.assert_array_equal(old.reference_points_object, saved_points)


def test_empty_snapshot_and_invalid_reference_coordinates():
    empty = ObjectSubmap("empty", "object").snapshot()
    assert empty.reference_points_world().shape == (0, 3)
    submap, *_ = fixture(.03, np.eye(4), np.eye(4))
    snapshot = submap.snapshot()
    for bad in [np.zeros((1, 3)), np.full_like(snapshot.reference_points_object, np.nan),
                snapshot.reference_points_object + 1.]:
        with pytest.raises(ValueError, match="reference"):
            replace(snapshot, reference_points_object=bad)


def test_snapshot_archive_preserves_coordinate_color_pair(tmp_path):
    submap, *_ = fixture(.03, np.eye(4), np.eye(4))
    snapshot = submap.snapshot()
    logger = object.__new__(StatusRunLogger)
    logger.run_dir = tmp_path
    logger._snapshots_dir = tmp_path / "snapshots"
    paths = logger.write_object_snapshot(
        object_id=snapshot.object_id, frame_index=1, event_type="test",
        snapshot=snapshot, T_world_object=np.eye(4),
    )
    with np.load(tmp_path / paths["npz"], allow_pickle=False) as saved:
        assert saved["schema_version"] == 3
        np.testing.assert_array_equal(saved["reference_points_object"], snapshot.reference_points_object)
        np.testing.assert_array_equal(saved["reference_colors_rgb"], snapshot.reference_colors_rgb)
        np.testing.assert_array_equal(saved["voxel_indices_object"], snapshot.voxel_indices_object)
    # PLY and existing renderers still display cell centers, not residual rays.
    ply = (tmp_path / paths["ply"]).read_text().split("end_header\n", 1)[1]
    points = np.array([[float(value) for value in row.split()[:3]] for row in ply.splitlines()])
    np.testing.assert_allclose(points, snapshot.points_world(), atol=1e-6)
