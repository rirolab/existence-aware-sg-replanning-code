import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose
from probabilistic_voxel_sg.mapping.occupancy import (
    depth_observation_probabilities,
    project_old_map_to_depth,
)


def _camera() -> CameraIntrinsics:
    return CameraIntrinsics(fx=10.0, fy=10.0, cx=1.0, cy=1.0, width=3, height=3)


def test_projected_points_preserve_signed_continuous_residuals() -> None:
    points = np.asarray(
        [[0.0, 0.0, 1.01], [0.0, 0.0, 1.02], [0.0, 0.0, 0.98]]
    )
    depth = np.ones((3, 3), dtype=np.float32)

    result = project_old_map_to_depth(points, depth, _camera(), CameraPose.identity())

    np.testing.assert_array_equal(result.pixels_uv, [[1, 1], [1, 1], [1, 1]])
    np.testing.assert_allclose(
        result.residual_m, [0.01, 0.02, -0.02], atol=1e-6
    )


def test_invalid_depth_and_out_of_view_points_produce_no_evidence() -> None:
    points = np.asarray([[0.0, 0.0, 1.0], [10.0, 0.0, 1.0], [0.0, 0.0, -1.0]])
    depth = np.zeros((3, 3), dtype=np.float32)

    result = project_old_map_to_depth(points, depth, _camera(), CameraPose.identity())

    assert np.isnan(result.residual_m).all()


def test_world_points_are_transformed_into_current_camera_frame() -> None:
    transform = np.eye(4)
    transform[0, 3] = 1.0
    points = np.asarray([[1.0, 0.0, 1.0]])
    depth = np.ones((3, 3), dtype=np.float32)

    result = project_old_map_to_depth(points, depth, _camera(), CameraPose(transform))

    np.testing.assert_array_equal(result.pixels_uv, [[1, 1]])
    assert result.residual_m[0] == 0.0


def test_three_by_three_median_rejects_single_pixel_depth_outlier() -> None:
    points = np.asarray([[0.0, 0.0, 1.0]])
    depth = np.ones((3, 3), dtype=np.float32)
    depth[1, 1] = 1.2

    robust = project_old_map_to_depth(
        points, depth, _camera(), CameraPose.identity(), patch_radius_px=1
    )
    center_only = project_old_map_to_depth(
        points, depth, _camera(), CameraPose.identity(), patch_radius_px=0
    )

    assert robust.measured_depth_m[0] == 1.0
    assert robust.residual_m[0] == 0.0
    assert np.isclose(center_only.residual_m[0], -0.2)


def test_patch_with_no_valid_depth_remains_invalid() -> None:
    result = project_old_map_to_depth(
        np.asarray([[0.0, 0.0, 1.0]]),
        np.zeros((3, 3), dtype=np.float32),
        _camera(),
        CameraPose.identity(),
        patch_radius_px=1,
    )

    assert np.isnan(result.residual_m[0])


def test_continuous_probabilities_cover_surface_occlusion_and_empty_space() -> None:
    probabilities = depth_observation_probabilities(
        np.asarray([0.0, 0.15, -0.15, np.nan]),
        standard_deviation_m=0.03,
    )

    assert probabilities.surface[0] == 1.0
    assert probabilities.occluded[1] > 0.99
    assert probabilities.empty[2] > 0.99
    np.testing.assert_allclose(
        probabilities.surface[:3]
        + probabilities.occluded[:3]
        + probabilities.empty[:3],
        np.ones(3),
    )
    assert not probabilities.valid[3]
    assert (
        probabilities.surface[3]
        + probabilities.occluded[3]
        + probabilities.empty[3]
    ) == 0.0


def test_larger_uncertainty_softens_the_same_depth_residual() -> None:
    certain = depth_observation_probabilities(np.asarray([0.03]), 0.01)
    uncertain = depth_observation_probabilities(np.asarray([0.03]), 0.10)

    assert uncertain.surface[0] > certain.surface[0]
    assert uncertain.occluded[0] < certain.occluded[0]
