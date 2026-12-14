"""Regression tests for positive evidence from accepted 2D observations."""

import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.registry import (
    CandidateRegistrationConfig,
    MovableObjectCandidateRegistrar,
    MovableObjectObservation,
    load_candidate_registration_config,
)


def observation(score: float) -> MovableObjectObservation:
    return MovableObjectObservation(
        track_id=4,
        label="small glass salt shaker",
        position_world_m=np.asarray((0.0, 0.0, 1.0)),
        bbox_xyxy=(10.0, 10.0, 40.0, 40.0),
        detection_confidence=score,
        tracking_confidence=score,
        depth_quality=1.0,
        median_depth_m=1.0,
    )


class RegistrationEvidenceTest(unittest.TestCase):
    def test_live_policy_promotes_boundary_score_without_admitting_weaker_detection(self):
        config = load_candidate_registration_config("configs/registration/candidate_policy.yaml")
        self.assertEqual(config.minimum_new_object_score, 0.45)
        self.assertEqual(config.existence_evidence_neutral_score, 0.30)
        self.assertEqual(CandidateRegistrationConfig.from_dict(config.to_dict()), config)
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",), config=config,
            freeze_registered_existence=True,
        )
        rejected = registrar.update(frame_index=0, timestamp_s=0.0,
                                    observations=(observation(0.44),))
        self.assertEqual(rejected.candidates, ())
        self.assertEqual(rejected.promotions, ())
        for index in range(1, 5):
            update = registrar.update(frame_index=index, timestamp_s=index / 5,
                                      observations=(observation(0.45),))
            if index < 4:
                self.assertEqual(update.promotions, ())
        self.assertEqual(len(update.promotions), 1)
        object_id = update.promotions[0].object_id
        before = registrar.registered_object(object_id).existence_probability
        registrar.update(frame_index=12, timestamp_s=12 / 5,
                         observations=(observation(0.9),))
        self.assertEqual(registrar.registered_object(object_id).existence_probability, before)

    def test_score_0463_promotes_in_four_observations_instead_of_nine(self):
        from dataclasses import replace
        policy = load_candidate_registration_config("configs/registration/candidate_policy.yaml")
        counts = []
        for neutral in (.40, .30):
            registrar = MovableObjectCandidateRegistrar(
                movable_labels=("small glass salt shaker",),
                config=replace(policy, existence_evidence_neutral_score=neutral),
            )
            for index in range(12):
                update = registrar.update(frame_index=index, timestamp_s=index/5,
                                          observations=(observation(.463),))
                if update.promotions:
                    counts.append(index+1)
                    break
        self.assertEqual(counts, [9, 4])
        self.assertEqual(policy.depth_stability_probability, .70)
        self.assertTrue(policy.require_depth_for_registration)

    def test_slow_frames_keep_candidate_through_one_miss_and_reset_on_matching(self):
        from dataclasses import replace
        policy = load_candidate_registration_config("configs/registration/candidate_policy.yaml")
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",), config=policy,
        )
        first = registrar.update(frame_index=0, timestamp_s=0, observations=(observation(.45),))
        candidate_id = first.candidates[0].candidate_id
        missed = registrar.update(frame_index=1, timestamp_s=10, observations=())
        self.assertEqual(missed.candidates[0].candidate_id, candidate_id)
        # A non-consecutive frame index still counts one processed update.
        matched = registrar.update(frame_index=100, timestamp_s=20,
                                   observations=(observation(.45),))
        self.assertEqual(matched.candidates[0].candidate_id, candidate_id)
        for index in (101, 102):
            update = registrar.update(frame_index=index, timestamp_s=index, observations=())
            self.assertEqual(update.candidates[0].candidate_id, candidate_id)
        expired = registrar.update(frame_index=103, timestamp_s=103, observations=())
        self.assertEqual(expired.candidates, ())
        self.assertEqual(expired.promotions, ())
        # Legacy callers retain time-based expiry.
        legacy = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=replace(policy, maximum_consecutive_candidate_misses=None),
        )
        legacy.update(frame_index=0, timestamp_s=0, observations=(observation(.45),))
        self.assertEqual(legacy.update(frame_index=1, timestamp_s=10, observations=()).candidates, ())

    def test_candidate_miss_limit_roundtrip_and_validation(self):
        policy = load_candidate_registration_config("configs/registration/candidate_policy.yaml")
        self.assertEqual(policy.maximum_consecutive_candidate_misses, 3)
        self.assertEqual(CandidateRegistrationConfig.from_dict(policy.to_dict()), policy)
        for value in (0, -1, True, 2.5, float('nan'), '3'):
            with self.assertRaises(ValueError):
                CandidateRegistrationConfig.from_dict({'maximum_consecutive_candidate_misses': value})

    def test_evidence_neutral_score_validation_and_legacy_roundtrip(self):
        legacy = CandidateRegistrationConfig()
        self.assertEqual(CandidateRegistrationConfig.from_dict(legacy.to_dict()), legacy)
        for value in (-0.1, 0.46, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                CandidateRegistrationConfig.from_dict({
                    "minimum_new_object_score": 0.45,
                    "existence_evidence_neutral_score": value,
                })

    def test_exposes_exact_detection_and_dino_evidence_components(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        self.assertEqual(
            registrar.observation_log_odds_evidence(observation(0.35)), 0.0
        )
        self.assertEqual(
            registrar.observation_log_odds_evidence(observation(0.9)), 1.0
        )

    def test_score_at_or_above_registration_boundary_never_reduces_existence(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        first = registrar.update(frame_index=0, timestamp_s=0.0, observations=(observation(0.9),))
        second = registrar.update(frame_index=1, timestamp_s=1 / 30, observations=(observation(0.9),))
        object_id = second.promotions[0].object_id
        before = registrar.registered_object(object_id).existence_probability

        registrar.update(frame_index=2, timestamp_s=2 / 30, observations=(observation(0.35),))
        at_boundary = registrar.registered_object(object_id).existence_probability
        registrar.update(frame_index=3, timestamp_s=3 / 30, observations=(observation(0.399),))
        above_boundary = registrar.registered_object(object_id).existence_probability

        self.assertAlmostEqual(at_boundary, before)
        self.assertGreater(above_boundary, at_boundary)

    def test_verified_empty_space_reduces_registered_existence(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        registrar.update(frame_index=0, timestamp_s=0.0, observations=(observation(0.9),))
        promoted = registrar.update(frame_index=1, timestamp_s=1 / 30, observations=(observation(0.9),)).promotions[0]
        before = registrar.registered_object(promoted.object_id).existence_probability
        after = registrar.apply_depth_visibility_evidence(
            promoted.object_id, surface_probability=0.01, empty_space_probability=0.99,
        ).existence_probability

        self.assertLess(after, before)

    def test_strong_visible_empty_space_hides_a_saturated_object_without_a_speed_constant(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        registrar.update(frame_index=0, timestamp_s=0.0, observations=(observation(0.9),))
        promoted = registrar.update(frame_index=1, timestamp_s=1 / 30, observations=(observation(0.9),)).promotions[0]
        for frame_index in range(2, 10):
            registrar.update(frame_index=frame_index, timestamp_s=frame_index / 30, observations=(observation(0.9),))
        self.assertGreater(registrar.registered_object(promoted.object_id).existence_probability, 0.99)

        after = registrar.apply_depth_visibility_evidence(
            promoted.object_id, surface_probability=0.001, empty_space_probability=0.999,
        )
        self.assertLess(after.existence_probability, 0.7)

    def test_occluded_or_uncheckable_depth_does_not_change_existence(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        registrar.update(frame_index=0, timestamp_s=0.0, observations=(observation(0.9),))
        promoted = registrar.update(frame_index=1, timestamp_s=1 / 30, observations=(observation(0.9),)).promotions[0]
        before = registrar.registered_object(promoted.object_id).existence_probability
        after = registrar.apply_depth_visibility_evidence(
            promoted.object_id, surface_probability=0.0, empty_space_probability=0.0,
        ).existence_probability
        self.assertEqual(after, before)

    def test_aggregated_voxel_evidence_updates_registered_existence(self):
        registrar = MovableObjectCandidateRegistrar(
            movable_labels=("small glass salt shaker",),
            config=CandidateRegistrationConfig(require_depth_for_registration=False),
        )
        registrar.update(frame_index=0, timestamp_s=0.0, observations=(observation(0.9),))
        promoted = registrar.update(
            frame_index=1, timestamp_s=1 / 30, observations=(observation(0.9),)
        ).promotions[0]

        after = registrar.apply_voxel_evidence(
            promoted.object_id, log_odds_evidence=-0.25
        )

        self.assertAlmostEqual(
            after.existence_log_odds, promoted.existence_log_odds - 0.25
        )


if __name__ == "__main__":
    unittest.main()
