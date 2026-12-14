import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.container_height import (
    ContainerHeightCalibrator,
    object_local_z,
)


class ContainerHeightCalibratorTest(unittest.TestCase):
    def test_envelope_filters_tall_interior_outlier_in_object_coordinates(self):
        calibrator = ContainerHeightCalibrator(
            required_observations=3, margin_m=0.01, minimum_points=3,
        )
        pose = np.eye(4)
        pose[:3, 3] = (1.0, -0.5, 0.8)
        shell = np.array([
            [0.0, 0.0, -0.08], [0.1, 0.0, -0.02], [0.0, 0.1, 0.05],
            [0.1, 0.1, 0.09],
        ]) + pose[:3, 3]
        for _ in range(3):
            calibrator.observe(shell, pose)
        self.assertTrue(calibrator.ready)
        self.assertEqual(calibrator.observation_count, 3)
        observed = np.vstack((shell, np.array([[1.05, -0.45, 1.18]])))
        keep = calibrator.keep_mask(observed, pose)
        self.assertEqual(keep.tolist(), [True, True, True, True, False])

    def test_provisional_pose_keeps_same_height_after_world_translation(self):
        calibrator = ContainerHeightCalibrator(
            required_observations=1, margin_m=0.01, minimum_points=3,
        )
        initial_pose = np.eye(4)
        shell_local = np.array([
            [0.0, 0.0, -0.05], [0.1, 0.0, 0.00], [0.0, 0.1, 0.07],
        ])
        calibrator.observe(shell_local, initial_pose)
        moved_pose = np.eye(4)
        moved_pose[:3, 3] = (0.3, -0.1, 0.4)
        moved_shell = shell_local + moved_pose[:3, 3]
        self.assertTrue(calibrator.keep_mask(moved_shell, moved_pose).all())
        self.assertTrue(np.allclose(object_local_z(moved_shell, moved_pose), shell_local[:, 2]))


if __name__ == "__main__":
    unittest.main()
