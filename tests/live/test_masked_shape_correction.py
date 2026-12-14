"""Regression tests for mask-owned local voxel geometry."""

import unittest

import numpy as np

from probabilistic_voxel_sg.core import CameraIntrinsics, CameraPose, RGBDFrame
from probabilistic_voxel_sg.mapping.submap import ObjectSubmap


def frame(depth_m: float) -> RGBDFrame:
    return RGBDFrame(
        rgb=np.zeros((5, 5, 3), dtype=np.uint8),
        depth_m=np.full((5, 5), depth_m, dtype=np.float32),
        intrinsics=CameraIntrinsics(10.0, 10.0, 2.0, 2.0, 5, 5),
        pose=CameraPose.identity(),
        timestamp_s=0.0,
        frame_id="camera",
    )


class MaskedShapeCorrectionTest(unittest.TestCase):
    def _submap(self) -> ObjectSubmap:
        submap = ObjectSubmap("pot-1", "pot", voxel_size_m=0.01)
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]),
            np.zeros((1, 3), dtype=np.uint8),
            np.eye(4),
            sequence_id=0,
        )
        return submap

    def test_first_mask_does_not_immediately_activate_new_geometry(self):
        self.assertEqual(self._submap().active_voxel_count, 0)

    def test_visible_voxel_outside_current_mask_is_weakened(self):
        submap = self._submap()
        inside = np.ones((5, 5), dtype=np.bool_)
        for sequence_id in range(1, 4):
            submap.update_from_masked_depth(
                frame(1.01), inside, np.eye(4), sequence_id=sequence_id
            )
        self.assertEqual(submap.active_voxel_count, 1)

        outside = np.zeros((5, 5), dtype=np.bool_)
        update = submap.update_from_masked_depth(
            frame(1.01), outside, np.eye(4), sequence_id=4
        )
        self.assertGreater(update.weakened_voxel_count, 0)
        # One missing frame weakens a previously observed surface but does not
        # immediately delete it; repeated negative evidence is required.
        self.assertEqual(submap.active_voxel_count, 1)

    def test_foreground_occlusion_outside_current_mask_preserves_voxel(self):
        submap = self._submap()
        inside = np.ones((5, 5), dtype=np.bool_)
        for sequence_id in range(1, 4):
            submap.update_from_masked_depth(
                frame(1.01), inside, np.eye(4), sequence_id=sequence_id
            )
        self.assertEqual(submap.active_voxel_count, 1)

        update = submap.update_from_masked_depth(
            frame(0.50), np.zeros((5, 5), dtype=np.bool_), np.eye(4), sequence_id=4
        )
        self.assertGreater(update.occluded_voxel_count, 0)
        self.assertEqual(submap.active_voxel_count, 1)

    def test_low_shared_mask_support_does_not_erase_existing_shape(self):
        submap = self._submap()
        inside = np.ones((5, 5), dtype=np.bool_)
        for sequence_id in range(1, 4):
            submap.update_from_masked_depth(
                frame(1.01), inside, np.eye(4), sequence_id=sequence_id
            )
        weak_mask = np.zeros((5, 5), dtype=np.bool_)
        weak_mask[0, 0] = True
        weak_support = np.zeros((5, 5), dtype=np.float32)
        weak_support[0, 0] = 0.001
        update = submap.update_from_masked_depth(
            frame(1.01), weak_mask, np.eye(4),
            sequence_id=4, pixel_responsibility=weak_support,
        )
        self.assertGreater(update.weakened_voxel_count, 0)
        self.assertEqual(submap.active_voxel_count, 1)

    def test_only_frontmost_voxel_at_one_pixel_receives_depth_evidence(self):
        submap = ObjectSubmap("layered-pot", "pot", voxel_size_m=0.01)
        colors = np.zeros((1, 3), dtype=np.uint8)
        submap.integrate_surface(
            np.asarray([[0.0, 0.0, 1.0]]), colors, np.eye(4), sequence_id=0
        )
        submap.integrate_surface(
            np.asarray([[0.0, 0.0, 2.0]]), colors, np.eye(4), sequence_id=1
        )

        update = submap.update_from_masked_depth(
            frame(2.0), np.ones((5, 5), dtype=np.bool_), np.eye(4), sequence_id=2
        )

        # The old far voxel matches depth, but the nearer saved surface owns
        # this camera ray and must be considered first.
        self.assertEqual(update.evaluated_voxel_count, 1)
        self.assertEqual(update.strengthened_voxel_count, 0)


if __name__ == "__main__":
    unittest.main()
