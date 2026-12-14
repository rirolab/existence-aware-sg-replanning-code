import unittest

import numpy as np

from probabilistic_voxel_sg.runtime.projection_debug import draw_projected_depth_overlay


class ProjectionDebugTest(unittest.TestCase):
    def test_closer_depth_is_drawn_as_red_occlusion(self):
        image = np.zeros((20, 20, 3), dtype=np.uint8)
        result = draw_projected_depth_overlay(
            image,
            label="onion",
            color_rgb=(231, 75, 192),
            pixels_uv=np.array([[10, 10]], dtype=np.int32),
            projected_depth_m=np.array([0.90], dtype=np.float32),
            measured_depth_m=np.array([0.60], dtype=np.float32),
            residual_m=np.array([0.30], dtype=np.float32),
        )
        blue, green, red = result[10, 10]
        self.assertGreater(int(red), int(green))
        self.assertGreater(int(red), int(blue))

    def test_points_outside_image_do_not_change_overlay(self):
        image = np.zeros((10, 10, 3), dtype=np.uint8)
        result = draw_projected_depth_overlay(
            image,
            label="onion",
            color_rgb=(231, 75, 192),
            pixels_uv=np.array([[-1, -1]], dtype=np.int32),
            projected_depth_m=np.array([0.90], dtype=np.float32),
            measured_depth_m=np.array([0.60], dtype=np.float32),
            residual_m=np.array([0.30], dtype=np.float32),
        )
        self.assertTrue(np.array_equal(result, image))


if __name__ == "__main__":
    unittest.main()
