"""Regression tests for geometry that becomes visible outside its first extent."""

import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap


class UnboundedLocalGeometryTest(unittest.TestCase):
    def test_later_surface_is_not_rejected_by_first_observation_extent(self):
        submap = ObjectSubmap("basket-1", "rattan basket", voxel_size_m=0.1)
        colors = np.zeros((1, 3), dtype=np.uint8)
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]), colors, np.eye(4), sequence_id=0
        )

        update = submap.integrate_surface(
            np.asarray([[2.01, 0.01, 1.01]]), colors, np.eye(4), sequence_id=1
        )

        self.assertEqual(update.observed_voxel_count, 1)
        self.assertEqual(update.allocated_voxel_count, 1)
        self.assertEqual(submap.allocated_voxel_count, 2)


if __name__ == "__main__":
    unittest.main()
