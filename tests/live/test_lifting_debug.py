import unittest

import numpy as np

from probabilistic_voxel_sg.runtime.lifting_debug import draw_lifting_pipeline_board


class LiftingDebugBoardTest(unittest.TestCase):
    def test_board_contains_four_pipeline_panels(self):
        image = np.zeros((12, 20, 3), dtype=np.uint8)
        mask = np.zeros((12, 20), dtype=bool)
        mask[2:8, 3:10] = True
        valid = np.zeros((12, 20), dtype=bool)
        valid[3:7, 4:9] = True
        board = draw_lifting_pipeline_board(
            image,
            object_id="basket_0001",
            label="rattan basket",
            raw_mask=mask,
            valid_depth_mask=valid,
            active_voxel_pixels_uv=np.array([[5, 5]], dtype=np.int32),
            counts={
                "mask_pixels": 42,
                "valid_depth_pixels": 20,
                "lifted_points": 20,
                "integrated_voxels": 8,
                "allocated_voxels": 3,
                "active_voxels": 8,
            },
            object_color_rgb=(80, 210, 180),
        )
        self.assertEqual(board.shape[1], 40)
        self.assertGreaterEqual(board.shape[0], 24)
        self.assertTrue(np.any(board))


if __name__ == "__main__":
    unittest.main()
