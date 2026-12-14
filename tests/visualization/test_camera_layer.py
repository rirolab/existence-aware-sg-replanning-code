import unittest

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose
from probabilistic_voxel_sg.visualization import camera_frontmost_indices


class CameraLayerTest(unittest.TestCase):
    def test_nearest_object_layer_hides_rear_voxel_at_same_pixel(self):
        indices = camera_frontmost_indices(
            np.asarray([[0.0, 0.0, 0.8], [0.0, 0.0, 1.2]]),
            CameraIntrinsics(100.0, 100.0, 5.0, 5.0, 11, 11),
            CameraPose.identity(),
        )
        np.testing.assert_array_equal(indices, [0])

    def test_keeps_points_at_different_camera_pixels(self):
        indices = camera_frontmost_indices(
            np.asarray([[0.0, 0.0, 1.0], [0.1, 0.0, 1.0]]),
            CameraIntrinsics(20.0, 20.0, 5.0, 5.0, 20, 20),
            CameraPose.identity(),
        )
        np.testing.assert_array_equal(indices, [0, 1])


if __name__ == "__main__":
    unittest.main()
