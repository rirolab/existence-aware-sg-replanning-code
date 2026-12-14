import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.motion import (
    apply_motion_consistency_weight,
    bbox_motion_diagnostics,
    bbox_iou,
    direct_track_motion_evidence,
    fast_relocalization_weight,
    motion_consistency_probability,
    pose_and_shape_measurement_weights,
    projected_mask_overlap,
    update_reliable_bbox_reference,
)


class DirectMotionEvidenceTest(unittest.TestCase):
    def test_high_appearance_and_displaced_mask_support_motion(self):
        old = np.zeros((8, 8), dtype=bool)
        old[:2, :2] = True
        current = np.zeros((8, 8), dtype=bool)
        current[5:, 5:] = True
        evidence = direct_track_motion_evidence(
            detector_score=0.9,
            tracking_score=0.9,
            dino_similarity=0.9,
            temporal_2d_overlap=projected_mask_overlap(current, old),
            position_displacement_m=0.20,
        )
        self.assertGreater(evidence, 0.7)

    def test_arm_like_low_appearance_cannot_override_occlusion(self):
        evidence = direct_track_motion_evidence(
            detector_score=0.95,
            tracking_score=0.95,
            dino_similarity=-0.1,
            temporal_2d_overlap=0.0,
            position_displacement_m=0.20,
        )
        self.assertEqual(evidence, 0.0)

    def test_clear_displaced_direct_track_gets_fast_relocalization_weight(self):
        weight = fast_relocalization_weight(
            detector_score=0.68,
            depth_quality=1.0,
            effective_direct_motion=0.40,
            is_receptacle=False,
        )
        self.assertAlmostEqual(weight, 0.544)

    def test_effective_motion_is_continuous_but_receptacle_fast_path_is_disabled(self):
        self.assertGreater(
            fast_relocalization_weight(
                detector_score=0.9, depth_quality=1.0,
                effective_direct_motion=0.08,
                is_receptacle=False,
            ),
            0.0,
        )
        self.assertEqual(
            fast_relocalization_weight(
                detector_score=0.9, depth_quality=1.0,
                effective_direct_motion=0.8,
                is_receptacle=True,
            ),
            0.0,
        )

    def test_response_gain_doubles_only_clear_movable_fast_path(self):
        weight = fast_relocalization_weight(
            detector_score=0.68,
            depth_quality=1.0,
            effective_direct_motion=0.40,
            is_receptacle=False,
            response_gain=2.0,
        )
        self.assertAlmostEqual(weight, 1.0)
        self.assertEqual(
            fast_relocalization_weight(
                detector_score=0.68,
                depth_quality=1.0,
                effective_direct_motion=0.0,
                is_receptacle=False,
                response_gain=2.0,
            ),
            0.0,
        )

    def test_pose_uses_reliability_once_but_shape_remains_more_conservative(self):
        pose, shape, support = pose_and_shape_measurement_weights(
            detector_score=0.8,
            depth_quality=0.9,
            reliable_observation=0.5,
            surface_support=0.2,
            direct_motion=0.75,
            responsibility_support=0.8,
            has_pose_measurement=True,
            has_shape_measurement=True,
        )
        self.assertAlmostEqual(support, 0.8)
        self.assertAlmostEqual(pose, 0.288)
        self.assertAlmostEqual(shape, 0.1152)

    def test_task3_green_cup_recovers_continuously_after_occlusion(self):
        heavily_occluded = fast_relocalization_weight(
            detector_score=0.68,
            depth_quality=0.75,
            effective_direct_motion=0.0005002,
            is_receptacle=False,
            response_gain=2.0,
        )
        first_cleaner_observation = fast_relocalization_weight(
            detector_score=0.68,
            depth_quality=0.75,
            effective_direct_motion=0.2760963,
            is_receptacle=False,
            response_gain=2.0,
        )
        self.assertLess(heavily_occluded, 0.002)
        self.assertGreater(first_cleaner_observation, 0.5)

    def test_temporal_mask_and_box_overlap_preserve_a_stationary_detection(self):
        previous = np.zeros((8, 8), dtype=bool); previous[2:6, 2:6] = True
        current = np.zeros((8, 8), dtype=bool); current[2:6, 2:6] = True
        self.assertEqual(projected_mask_overlap(previous, current), 1.0)
        self.assertGreater(
            bbox_iou((10.0, 10.0, 30.0, 30.0), (11.0, 10.0, 31.0, 30.0)),
            0.9,
        )

    def test_high_temporal_overlap_does_not_cancel_a_real_3d_move(self):
        evidence = direct_track_motion_evidence(
            detector_score=0.8,
            tracking_score=0.8,
            dino_similarity=0.9,
            temporal_2d_overlap=0.98,
            position_displacement_m=0.15,
        )
        self.assertGreater(evidence, 0.5)

    def test_bbox_motion_distinguishes_stationary_and_shifted_boxes(self):
        reference = (0.0, 0.0, 100.0, 100.0)
        stationary = bbox_motion_diagnostics(
            reference, (1.0, 0.0, 101.0, 100.0),
            observation_reliability=1.0,
        )
        shifted = bbox_motion_diagnostics(
            reference, (80.0, 0.0, 180.0, 100.0),
            observation_reliability=1.0,
        )
        self.assertLess(stationary.motion_probability, 0.01)
        self.assertGreater(shifted.motion_probability, 0.99)

    def test_occlusion_makes_bbox_motion_ambiguous_instead_of_certain(self):
        reference = (0.0, 0.0, 100.0, 100.0)
        clear = bbox_motion_diagnostics(
            reference, (80.0, 0.0, 180.0, 100.0),
            observation_reliability=1.0,
        )
        occluded = bbox_motion_diagnostics(
            reference, (80.0, 0.0, 180.0, 100.0),
            observation_reliability=0.1,
        )
        self.assertLess(occluded.motion_probability, clear.motion_probability)

    def test_reliable_bbox_reference_has_no_binary_clear_gate(self):
        updated, rate = update_reliable_bbox_reference(
            (0.0, 0.0, 100.0, 100.0),
            (20.0, 0.0, 120.0, 100.0),
            observation_reliability=0.5,
        )
        self.assertAlmostEqual(rate, 0.1)
        self.assertEqual(updated, (2.0, 0.0, 102.0, 100.0))

    def test_large_3d_jump_requires_2d_motion_for_consistency(self):
        stationary = motion_consistency_probability(
            bbox_motion_probability=0.01,
            displacement_3d_m=0.33,
        )
        moving = motion_consistency_probability(
            bbox_motion_probability=0.9,
            displacement_3d_m=0.33,
        )
        self.assertLess(stationary, 0.02)
        self.assertGreater(moving, 0.89)

    def test_motion_consistency_scales_geometry_measurement_weight(self):
        self.assertAlmostEqual(
            apply_motion_consistency_weight(0.8, 0.25), 0.2
        )

    def test_missing_motion_comparison_preserves_measurement_weight(self):
        self.assertAlmostEqual(
            apply_motion_consistency_weight(0.8, None), 0.8
        )

    def test_task3_stationary_receptacles_are_suppressed_but_green_cup_moves(self):
        tray_consistency = motion_consistency_probability(
            bbox_motion_probability=0.000437,
            displacement_3d_m=0.06966,
        )
        basket_consistency = motion_consistency_probability(
            bbox_motion_probability=0.025318,
            displacement_3d_m=0.28109,
        )
        cup_consistency = motion_consistency_probability(
            bbox_motion_probability=1.0,
            displacement_3d_m=0.53497,
        )

        self.assertLess(
            apply_motion_consistency_weight(0.75641, tray_consistency), 0.06
        )
        self.assertLess(
            apply_motion_consistency_weight(0.343769, basket_consistency), 0.01
        )
        self.assertAlmostEqual(
            apply_motion_consistency_weight(1.0, cup_consistency), 1.0
        )


if __name__ == "__main__":
    unittest.main()
