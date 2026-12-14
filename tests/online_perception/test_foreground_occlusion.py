from types import SimpleNamespace
import unittest

import numpy as np

from probabilistic_voxel_sg.perception.online.person_mask import (
    dilate_person_mask,
    foreground_occlusion_probability,
    reliable_observation_probability,
    union_person_masks,
)


class ForegroundOcclusionTest(unittest.TestCase):
    def test_robot_and_human_are_symmetric_foreground_evidence(self):
        robot = foreground_occlusion_probability(
            depth_occlusion=0.0, robot_overlap=0.4, human_overlap=0.0
        )
        human = foreground_occlusion_probability(
            depth_occlusion=0.0, robot_overlap=0.0, human_overlap=0.4
        )
        self.assertAlmostEqual(robot, human)

    def test_combined_occluders_continuously_reduce_observation_weight(self):
        occlusion = foreground_occlusion_probability(
            depth_occlusion=0.5, robot_overlap=0.2, human_overlap=0.25
        )
        self.assertGreater(occlusion, 0.5)
        self.assertLess(
            reliable_observation_probability(occlusion, exponent=2.0), 0.25
        )

    def test_yolo_person_masks_are_unioned_and_dilated(self):
        data = np.zeros((2, 8, 8), dtype=np.float32)
        data[0, 1:3, 1:3] = 1.0
        data[1, 5:7, 5:7] = 1.0
        result = SimpleNamespace(masks=SimpleNamespace(data=data))
        mask, count = union_person_masks(result, (8, 8))
        self.assertEqual(count, 2)
        self.assertTrue(mask[1, 1])
        self.assertTrue(mask[6, 6])
        self.assertGreater(np.count_nonzero(dilate_person_mask(mask, 1)), np.count_nonzero(mask))


if __name__ == "__main__":
    unittest.main()
