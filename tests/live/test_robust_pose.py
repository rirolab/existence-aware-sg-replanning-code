import unittest
import numpy as np
from probabilistic_voxel_sg.mapping.robust_pose import RobustPoseFilter


class RobustPoseFilterTest(unittest.TestCase):
    def test_large_depth_outlier_has_small_continuous_weight(self):
        filt = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        update = filt.update(np.array([2., 0., 1.]), 1./30., 1.0)
        self.assertLess(update.measurement_weight, 0.1)
        self.assertLess(update.position_world_m[0], 0.1)

    def test_zero_measurement_weight_preserves_position(self):
        filt = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        update = filt.update(
            np.array([2., 0., 1.]), 1.0, 1.0, measurement_weight=0.0
        )
        self.assertEqual(update.measurement_weight, 0.0)
        np.testing.assert_allclose(update.position_world_m, (0.0, 0.0, 1.0))

    def test_fractional_measurement_weight_scales_update(self):
        filt = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        update = filt.update(
            np.array([0., 0., 1.]), 1.0 / 30.0, 1.0, measurement_weight=0.25
        )
        self.assertAlmostEqual(update.measurement_weight, 0.25)

    def test_missing_measurement_uses_zero_weight_prediction(self):
        filt = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        update = filt.update(None, 1.0, 1.0, measurement_weight=0.0)
        self.assertEqual(update.measurement_weight, 0.0)
        np.testing.assert_allclose(update.position_world_m, (0.0, 0.0, 1.0))

    def test_occlusion_holds_mean_but_increases_next_clean_correction(self):
        recovered = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        baseline = RobustPoseFilter(np.array([0., 0., 1.]), 0.)
        for timestamp in (0.25, 0.5, 0.75, 1.0):
            held = recovered.update(
                None, timestamp, 1.0, measurement_weight=0.0
            )
            np.testing.assert_allclose(held.position_world_m, (0.0, 0.0, 1.0))
        after_occlusion = recovered.update(
            np.array([0.4, 0.0, 1.0]), 1.01, 1.0, measurement_weight=1.0
        )
        without_occlusion = baseline.update(
            np.array([0.4, 0.0, 1.0]), 0.01, 1.0, measurement_weight=1.0
        )
        self.assertGreater(
            after_occlusion.position_world_m[0],
            without_occlusion.position_world_m[0],
        )


if __name__ == '__main__':
    unittest.main()
