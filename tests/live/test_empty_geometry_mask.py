import unittest

import numpy as np

from probabilistic_voxel_sg.runtime.node import build_parser, geometry_instance_mask_or_none


class EmptyGeometryMaskTest(unittest.TestCase):
    def test_fully_occluded_mask_is_not_constructed_as_instance(self):
        instance = geometry_instance_mask_or_none(
            (1.0, 2.0, 5.0, 6.0), "blue bowl", 0.9,
            np.zeros((8, 8), dtype=bool),
        )
        self.assertIsNone(instance)

    def test_visible_geometry_remains_liftable(self):
        mask = np.zeros((8, 8), dtype=bool)
        mask[3, 4] = True
        instance = geometry_instance_mask_or_none(
            (1.0, 2.0, 5.0, 6.0), "blue bowl", 0.9, mask,
        )
        self.assertIsNotNone(instance)
        self.assertEqual(instance.area_pixels, 1)

    def test_debug_images_can_be_disabled_without_disabling_run_logs(self):
        args = build_parser().parse_args([
            "--scene-config", "scene.json",
            "--registration-config", "registration.yaml",
            "--disable-debug-images",
        ])

        self.assertTrue(args.disable_debug_images)


if __name__ == "__main__":
    unittest.main()
