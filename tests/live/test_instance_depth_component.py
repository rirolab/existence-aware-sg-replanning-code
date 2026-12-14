import unittest

import numpy as np

from probabilistic_voxel_sg.geometry import (
    InstanceDepthComponentConfig,
    select_instance_depth_component,
)


class InstanceDepthComponentTest(unittest.TestCase):
    def test_keeps_mask_connected_dominant_depth_layer(self):
        depth = np.full((16, 16), np.nan, dtype=np.float32)
        mask = np.zeros((16, 16), dtype=bool)
        mask[2:10, 2:10] = True
        mask[11:14, 11:14] = True
        depth[2:10, 2:10] = 1.0
        depth[11:14, 11:14] = 1.5
        result = select_instance_depth_component(
            depth, mask, InstanceDepthComponentConfig(minimum_component_pixels=4)
        )
        self.assertEqual(result.reason, "ok")
        self.assertEqual(result.input_pixels, 73)
        self.assertEqual(result.retained_pixels, 64)
        self.assertTrue(np.all(result.mask[2:10, 2:10]))
        self.assertFalse(np.any(result.mask[11:14, 11:14]))

    def test_keeps_detector_mask_separate_when_depth_is_missing(self):
        mask = np.ones((8, 8), dtype=bool)
        result = select_instance_depth_component(
            np.full((8, 8), np.nan, dtype=np.float32),
            mask, InstanceDepthComponentConfig(),
        )
        self.assertEqual(result.reason, "no_valid_depth")
        self.assertEqual(result.retained_pixels, 0)
        self.assertFalse(np.any(result.mask))

    def test_foreground_is_excluded_before_depth_layer_selection(self):
        depth = np.full((12, 12), np.nan, dtype=np.float32)
        object_mask = np.zeros((12, 12), dtype=bool)
        object_mask[2:10, 2:10] = True
        foreground_mask = np.zeros((12, 12), dtype=bool)
        foreground_mask[2:10, 6:10] = True
        depth[2:10, 2:6] = 1.0
        depth[2:10, 6:10] = 0.5

        geometry_mask = object_mask & ~foreground_mask
        result = select_instance_depth_component(
            depth,
            geometry_mask,
            InstanceDepthComponentConfig(minimum_component_pixels=4),
        )

        self.assertEqual(result.reason, "ok")
        self.assertTrue(np.all(result.mask[2:10, 2:6]))
        self.assertFalse(np.any(result.mask & foreground_mask))


if __name__ == "__main__":
    unittest.main()
