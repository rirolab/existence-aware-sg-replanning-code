import unittest

import numpy as np

from probabilistic_voxel_sg.runtime.robot_head_exclusion import (
    RobotHeadExclusion,
    RobotHeadExclusionConfig,
)


class RobotHeadExclusionTest(unittest.TestCase):
    def test_locks_only_repeated_bottom_near_component(self):
        config = RobotHeadExclusionConfig(
            warmup_frames=3,
            search_roi=(0.0, 0.5, 1.0, 1.0),
            min_component_pixels=4,
            min_strong_pixels=4,
            dilation_px=0,
        )
        exclusion = RobotHeadExclusion(config)
        depth = np.full((12, 16), 1.4, dtype=np.float32)
        depth[8:12, 6:10] = 0.55
        self.assertIsNone(exclusion.update(depth))
        self.assertIsNone(exclusion.update(depth))
        mask = exclusion.update(depth)
        self.assertTrue(exclusion.ready)
        self.assertTrue(np.all(mask[8:12, 6:10]))
        self.assertFalse(np.any(mask[:8]))
        rgb_exclusion = exclusion.model_rgb_exclusion_mask()
        self.assertFalse(np.any(rgb_exclusion[:8]))
        self.assertTrue(np.all(rgb_exclusion[8:]))

    def test_depth_seed_is_completed_to_the_bottom_head_silhouette(self):
        config = RobotHeadExclusionConfig(
            warmup_frames=1,
            search_roi=(0.0, 0.5, 1.0, 1.0),
            min_component_pixels=4,
            min_strong_pixels=4,
            dilation_px=0,
        )
        exclusion = RobotHeadExclusion(config)
        depth = np.full((12, 16), 1.4, dtype=np.float32)
        depth[7:9, 6:10] = 0.55
        mask = exclusion.update(depth)
        self.assertTrue(exclusion.ready)
        self.assertTrue(np.all(mask[7:12, 6:10]))

    def test_does_not_learn_from_a_late_scene_interaction(self):
        config = RobotHeadExclusionConfig(
            warmup_frames=3,
            max_attempt_frames=3,
            search_roi=(0.0, 0.5, 1.0, 1.0),
            min_component_pixels=4,
            min_strong_pixels=4,
            dilation_px=0,
        )
        exclusion = RobotHeadExclusion(config)
        empty = np.full((12, 16), 1.4, dtype=np.float32)
        for _ in range(3):
            self.assertIsNone(exclusion.update(empty))
        late_near_component = empty.copy()
        late_near_component[8:12, 6:10] = 0.55
        self.assertIsNone(exclusion.update(late_near_component))
        self.assertTrue(exclusion.failed)
        self.assertFalse(exclusion.ready)


if __name__ == "__main__":
    unittest.main()
