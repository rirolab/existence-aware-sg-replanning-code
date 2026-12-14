import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.ownership import (
    exclude_receptacle_foreground_masks,
    resolve_mask_ownership,
)


class MaskOwnershipTest(unittest.TestCase):
    def test_support_mask_excludes_detected_contents_before_mapping(self):
        tray = np.ones((5, 5), dtype=bool)
        bowl = np.zeros((5, 5), dtype=bool)
        bowl[1:4, 1:4] = True
        result = exclude_receptacle_foreground_masks(
            {"tray": tray, "bowl": bowl},
            {"tray": "support", "bowl": "none"},
        )
        self.assertEqual(result.foreground_excluded_pixels_by_key["tray"], 9)
        self.assertFalse(np.any(result.masks_by_key["tray"] & bowl))
        self.assertTrue(np.array_equal(result.masks_by_key["bowl"], bowl))

    def test_support_mask_excludes_three_pixel_content_margin_before_mapping(self):
        tray = np.ones((9, 9), dtype=bool)
        bowl = np.zeros((9, 9), dtype=bool)
        bowl[4, 4] = True
        result = exclude_receptacle_foreground_masks(
            {"tray": tray, "bowl": bowl},
            {"tray": "support", "bowl": "none"},
            foreground_margin_px=3,
        )
        self.assertEqual(result.foreground_excluded_pixels_by_key["tray"], 49)
        self.assertEqual(np.count_nonzero(result.foreign_masks_by_key["tray"]), 1)
        self.assertEqual(np.count_nonzero(result.dilated_foreground_masks_by_key["tray"]), 49)
        self.assertFalse(np.any(result.masks_by_key["tray"][1:8, 1:8]))

    def test_front_bowl_owns_overlap_not_deeper_tray(self):
        bowl = np.zeros((3, 3), dtype=bool); bowl[1, 1] = True
        tray = np.zeros((3, 3), dtype=bool); tray[1, 1] = True
        depth = np.full((3, 3), np.nan, dtype=np.float32); depth[1, 1] = 0.80
        bowl_expected = np.full((3, 3), np.nan, dtype=np.float32); bowl_expected[1, 1] = 0.80
        tray_expected = np.full((3, 3), np.nan, dtype=np.float32); tray_expected[1, 1] = 0.90
        result = resolve_mask_ownership(
            {"bowl": bowl, "tray": tray},
            {"bowl": bowl_expected, "tray": tray_expected}, depth,
            depth_standard_deviation_m=0.03,
        )
        self.assertTrue(result.masks_by_object_id["bowl"][1, 1])
        self.assertFalse(result.masks_by_object_id["tray"][1, 1])
        self.assertEqual(result.overlap_pixels, 1)

    def test_unknown_overlap_is_not_copied_to_both_objects(self):
        mask = np.ones((2, 2), dtype=bool)
        result = resolve_mask_ownership(
            {"a": mask, "b": mask},
            {"a": np.full((2, 2), np.nan, dtype=np.float32), "b": np.full((2, 2), np.nan, dtype=np.float32)},
            np.ones((2, 2), dtype=np.float32), depth_standard_deviation_m=0.03,
        )
        self.assertFalse(np.any(result.masks_by_object_id["a"]))
        self.assertFalse(np.any(result.masks_by_object_id["b"]))
        self.assertEqual(result.unassigned_pixels, 4)
        self.assertEqual(result.ambiguous_object_ids, ("a", "b"))

    def test_movable_object_has_priority_over_support_without_depth_template(self):
        bowl = np.zeros((3, 3), dtype=bool); bowl[1, 1] = True
        tray = np.zeros((3, 3), dtype=bool); tray[1, 1] = True
        unknown = np.full((3, 3), np.nan, dtype=np.float32)
        result = resolve_mask_ownership(
            {"bowl": bowl, "tray": tray},
            {"bowl": unknown, "tray": unknown},
            np.full((3, 3), 0.8, dtype=np.float32),
            depth_standard_deviation_m=0.03,
            receptacle_role_by_object_id={"bowl": "none", "tray": "support"},
        )
        self.assertTrue(result.masks_by_object_id["bowl"][1, 1])
        self.assertFalse(result.masks_by_object_id["tray"][1, 1])

    def test_same_depth_overlap_prefers_continuously_supported_move(self):
        stationary = np.zeros((3, 3), dtype=bool); stationary[1, 1] = True
        moved = np.zeros((3, 3), dtype=bool); moved[1, 1] = True
        depth = np.full((3, 3), np.nan, dtype=np.float32); depth[1, 1] = 0.80
        expected = np.full((3, 3), np.nan, dtype=np.float32); expected[1, 1] = 0.80
        result = resolve_mask_ownership(
            {"stationary": stationary, "moved": moved},
            {"stationary": expected, "moved": expected}, depth,
            depth_standard_deviation_m=0.03,
            motion_evidence_by_object_id={"stationary": 0.0, "moved": 0.9},
        )
        self.assertFalse(result.masks_by_object_id["stationary"][1, 1])
        self.assertTrue(result.masks_by_object_id["moved"][1, 1])
        self.assertLess(
            result.responsibilities_by_object_id["stationary"][1, 1],
            result.responsibilities_by_object_id["moved"][1, 1],
        )

    def test_unknown_overlap_preserves_raw_masks_but_has_no_shape_support(self):
        mask = np.ones((2, 2), dtype=bool)
        result = resolve_mask_ownership(
            {"a": mask, "b": mask},
            {"a": np.full((2, 2), np.nan, dtype=np.float32), "b": np.full((2, 2), np.nan, dtype=np.float32)},
            np.ones((2, 2), dtype=np.float32), depth_standard_deviation_m=0.03,
        )
        self.assertTrue(np.array_equal(result.masks_by_object_id["a"], np.zeros((2, 2), dtype=bool)))
        self.assertTrue(np.array_equal(result.responsibilities_by_object_id["a"], np.zeros((2, 2), dtype=np.float32)))
