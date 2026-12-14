import unittest

import numpy as np

from probabilistic_voxel_sg.perception.features.masked_crop import masked_context_crop


class MaskedContextCropTest(unittest.TestCase):
    def test_keeps_object_mask_and_a_small_context_ring(self):
        image = np.zeros((20, 30, 3), dtype=np.uint8)
        mask = np.zeros((20, 30), dtype=bool)
        mask[8:12, 10:16] = True

        crop = masked_context_crop(image, mask, context_fraction=0.25)

        self.assertIsNotNone(crop)
        assert crop is not None
        self.assertEqual(crop.xyxy, (8, 7, 18, 13))
        self.assertEqual(crop.mask.shape, (6, 10))
        self.assertEqual(int(crop.mask.sum()), 24)

    def test_empty_mask_has_no_comparison_input(self):
        self.assertIsNone(masked_context_crop(
            np.zeros((8, 8, 3), dtype=np.uint8), np.zeros((8, 8), dtype=bool)
        ))


if __name__ == "__main__":
    unittest.main()
