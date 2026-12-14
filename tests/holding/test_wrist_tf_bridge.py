import numpy as np

from probabilistic_voxel_sg.holding.wrist_tf_bridge import configured_wrist_camera_tf_bridge


def test_identity_bridge_matches_previous_static_transform_publisher():
    edge, matrix = configured_wrist_camera_tf_bridge({
        "identity_urdf_to_driver_link": True,
        "urdf_camera_link": "camera_r_link",
        "driver_camera_link": "camera_right_link",
    })

    assert edge == ("camera_r_link", "camera_right_link")
    assert np.array_equal(matrix, np.eye(4))


def test_bridge_is_not_invented_when_calibration_is_disabled():
    assert configured_wrist_camera_tf_bridge({}) is None
