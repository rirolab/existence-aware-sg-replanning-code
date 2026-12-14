"""Regression tests for protecting confirmed geometry after MASA ID changes."""

import unittest

import numpy as np

from probabilistic_voxel_sg.mapping.registry import (
    CandidateRegistrationConfig,
    MovableObjectCandidateRegistrar,
    MovableObjectObservation,
)


def observation(
    track_id: int,
    position: tuple[float, float, float],
    *,
    bbox_xyxy: tuple[float, float, float, float] = (10.0, 10.0, 40.0, 40.0),
    dino_feature: tuple[float, float] = (1.0, 0.0),
) -> MovableObjectObservation:
    return MovableObjectObservation(
        track_id=track_id,
        label="green bowl",
        position_world_m=np.asarray(position, dtype=np.float64),
        bbox_xyxy=bbox_xyxy,
        detection_confidence=0.90,
        tracking_confidence=0.90,
        depth_quality=1.0,
        dino_feature=np.asarray(dino_feature, dtype=np.float32),
        median_depth_m=1.0,
    )


class ReassociationGuardTest(unittest.TestCase):
    def setUp(self) -> None:
        self.registrar = MovableObjectCandidateRegistrar(
            movable_labels=("green bowl",),
            config=CandidateRegistrationConfig(
                require_depth_for_registration=False,
            ),
        )
        self.registrar.update(
            frame_index=0, timestamp_s=0.0, observations=(observation(1, (0.0, 0.0, 1.0)),)
        )
        created = self.registrar.update(
            frame_index=1, timestamp_s=1.0 / 30.0, observations=(observation(1, (0.0, 0.0, 1.0)),)
        )
        self.object_id = created.promotions[0].object_id

    def test_changed_track_is_held_without_mutating_registered_identity(self) -> None:
        before = self.registrar.registered_object(self.object_id)
        update = self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(9, (2.0, 0.0, 1.0)),),
        )
        after = self.registrar.registered_object(self.object_id)

        self.assertEqual(update.direct_matches, ())
        self.assertEqual(update.geometry_matches, ())
        self.assertEqual(len(update.reassociation_hypotheses), 1)
        self.assertEqual(after.track_id, before.track_id)
        np.testing.assert_allclose(after.position_world_m, before.position_world_m)

    def test_same_track_authorizes_live_geometry_but_preserves_reference_memory(self) -> None:
        update = self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(1, (1.0, 0.0, 1.0)),),
        )
        after = self.registrar.registered_object(self.object_id)

        self.assertEqual(update.direct_matches, ((1, self.object_id),))
        self.assertEqual(update.geometry_matches, ((1, self.object_id),))
        np.testing.assert_allclose(after.position_world_m, [0.0, 0.0, 1.0])

    def test_changed_track_reconnects_only_after_accumulated_evidence(self) -> None:
        first = self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(9, (1.0, 0.0, 1.0)),),
        )
        held = self.registrar.registered_object(self.object_id)
        confirmed_observation = observation(9, (1.0, 0.0, 1.0))
        second = self.registrar.update(
            frame_index=3, timestamp_s=3.0 / 30.0,
            observations=(confirmed_observation,),
        )

        self.assertEqual(first.confirmed_reassociations, ())
        self.assertEqual(len(first.reassociation_hypotheses), 1)
        np.testing.assert_allclose(held.position_world_m, [0.0, 0.0, 1.0])
        self.assertEqual(second.confirmed_reassociations, ((9, self.object_id),))
        self.assertTrue(self.registrar.commit_registered_memory(
            self.object_id, confirmed_observation,
            position_world_m=confirmed_observation.position_world_m,
        ))
        connected = self.registrar.registered_object(self.object_id)
        self.assertGreater(connected.position_world_m[0], 0.0)

    def test_high_dino_similarity_reconnects_after_motion_without_box_overlap(self) -> None:
        first = self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(
                9, (1.0, 0.0, 1.0), bbox_xyxy=(60.0, 60.0, 90.0, 90.0),
            ),),
        )
        second = self.registrar.update(
            frame_index=3, timestamp_s=3.0 / 30.0,
            observations=(observation(
                9, (1.0, 0.0, 1.0), bbox_xyxy=(60.0, 60.0, 90.0, 90.0),
            ),),
        )

        self.assertEqual(len(first.reassociation_hypotheses), 1)
        self.assertGreater(first.reassociation_hypotheses[0].same_object_probability, 0.7)
        self.assertEqual(second.confirmed_reassociations, ((9, self.object_id),))

    def test_unrelated_same_label_does_not_protect_missing_registered_object(self) -> None:
        update = self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(
                9, (2.0, 0.0, 1.0),
                bbox_xyxy=(60.0, 60.0, 90.0, 90.0),
                dino_feature=(-1.0, 0.0),
            ),),
        )

        self.assertEqual(update.missing_evidence_hold_object_ids, frozenset())

    def test_changed_track_logs_counterfactual_trajectory_without_changing_match(self) -> None:
        self.registrar.update(
            frame_index=2, timestamp_s=2.0 / 30.0,
            observations=(observation(
                1, (0.0, 0.0, 1.0), bbox_xyxy=(20.0, 10.0, 50.0, 40.0),
            ),),
        )
        first = self.registrar.update(
            frame_index=3, timestamp_s=3.0 / 30.0,
            observations=(observation(
                9, (1.0, 0.0, 1.0), bbox_xyxy=(30.0, 10.0, 60.0, 40.0),
                dino_feature=(0.70, 0.71),
            ),),
        )
        second = self.registrar.update(
            frame_index=4, timestamp_s=4.0 / 30.0,
            observations=(observation(
                10, (2.0, 0.0, 1.0), bbox_xyxy=(40.0, 10.0, 70.0, 40.0),
                dino_feature=(0.70, 0.71),
            ),),
        )

        self.assertEqual(len(first.reassociation_trajectory_diagnostics), 1)
        diagnostic = second.reassociation_trajectory_diagnostics[0]
        self.assertEqual(diagnostic.history_length, 2)
        self.assertLess(diagnostic.center_prediction_error_ratio, 1e-6)
        self.assertGreater(diagnostic.trajectory_likelihood, 0.99)
        self.assertGreater(
            diagnostic.fused_same_object_probability,
            diagnostic.visual_same_object_probability,
        )
        self.assertEqual(second.geometry_matches, ())


if __name__ == "__main__":
    unittest.main()
