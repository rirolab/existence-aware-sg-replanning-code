import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.submap import (
    ObjectVisibility,
    occlusion_protected_position,
)


class OcclusionProtectionTest(unittest.TestCase):
    def test_foreground_occlusion_keeps_depth_measurement_near_saved_pose(self):
        protected = occlusion_protected_position(
            np.asarray((0.0, 0.0, 1.0)),
            np.asarray((1.0, 0.0, 1.0)),
            0.99,
        )
        self.assertLess(protected[0], 0.02)

    def test_unoccluded_measurement_is_preserved(self):
        protected = occlusion_protected_position(
            np.asarray((0.0, 0.0, 1.0)),
            np.asarray((1.0, 0.0, 1.0)),
            0.0,
        )
        np.testing.assert_allclose(protected, (1.0, 0.0, 1.0))

    def test_foreground_dominant_visibility_holds_geometry(self):
        visibility = ObjectVisibility(
            visibility_probability=0.1,
            field_of_view_fraction=1.0,
            valid_depth_fraction=1.0,
            mean_unoccluded_probability=0.18,
            mean_surface_probability=0.0005,
            mean_empty_probability=0.176,
            mean_occluded_probability=0.823,
            voxel_count=10,
            in_view_voxel_count=10,
            evaluated_ray_count=10,
        )
        self.assertTrue(visibility.foreground_occlusion_is_most_likely)

    def test_empty_space_dominant_visibility_does_not_hold_geometry(self):
        visibility = ObjectVisibility(
            visibility_probability=0.8,
            field_of_view_fraction=1.0,
            valid_depth_fraction=1.0,
            mean_unoccluded_probability=0.9,
            mean_surface_probability=0.1,
            mean_empty_probability=0.8,
            mean_occluded_probability=0.1,
            voxel_count=10,
            in_view_voxel_count=10,
            evaluated_ray_count=10,
        )
        self.assertFalse(visibility.foreground_occlusion_is_most_likely)


if __name__ == "__main__":
    unittest.main()
