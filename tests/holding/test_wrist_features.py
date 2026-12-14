import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics
from probabilistic_voxel_sg.holding.wrist_features import measure_wrist_object_geometry


def test_wrist_geometry_records_projection_depth_and_fingertip_distance():
    result = measure_wrist_object_geometry(
        object_position_world_m=np.asarray((0.0, 0.0, 1.0)),
        wrist_from_world=np.eye(4),
        intrinsics=CameraIntrinsics(100, 100, 50, 50, 100, 100),
        depth_m=np.ones((100, 100), dtype=np.float32),
        fingertip_positions_world_m={"left": np.asarray((0.0, 0.0, 0.8))},
    )

    assert result["measurement_kind"] == "geometric_projection_only"
    assert result["in_image"] is True
    assert result["view_centrality"] == 1.0
    assert result["projected_depth_residual_m"] == 0.0
    assert np.isclose(result["nearest_fingertip_distance_m"], 0.2)


def test_wrist_geometry_is_explicit_when_transform_is_missing():
    result = measure_wrist_object_geometry(
        object_position_world_m=np.asarray((0.0, 0.0, 1.0)),
        wrist_from_world=None,
        intrinsics=None,
    )

    assert result == {
        "available": False,
        "reason": "wrist_transform_or_intrinsics_unavailable",
    }


def test_rounded_pixel_past_bottom_or_right_edge_has_no_depth():
    for position in ((0., 239.7, 1.), (319.7, 0., 1.)):
        result = measure_wrist_object_geometry(
            object_position_world_m=np.asarray(position),
            wrist_from_world=np.eye(4),
            intrinsics=CameraIntrinsics(1, 1, 0, 0, 320, 240),
            depth_m=np.ones((240, 320), dtype=np.float32),
        )
        assert result['in_image'] is True
        assert result['projected_depth_valid'] is False
        assert result['projected_depth_m'] is None
