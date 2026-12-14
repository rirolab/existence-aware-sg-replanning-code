import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap


def test_negative_likelihood_does_not_delete_a_still_confident_voxel() -> None:
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    for sequence_id in (0, 1, 2):
        submap.integrate_surface(
            np.asarray([[0.01, 0.01, 1.01]]),
            np.asarray([[10, 20, 30]], dtype=np.uint8),
            np.eye(4), sequence_id=sequence_id,
        )
    current = submap.snapshot()
    update = submap.apply_unassociated_voxel_evidence(
        current.voxel_indices_object,
        np.asarray([-0.25], dtype=np.float32),
        stored_voxel_count=current.voxel_count,
        reference_voxel_count=4,
    )

    assert update.stored_voxel_count == 1
    assert update.reference_voxel_count == 4
    assert update.object_log_odds_evidence == 0.0
    assert update.absent_fraction == 0.0


def test_frozen_reference_remains_usable_after_active_map_surface_shrinks() -> None:
    """Object evidence keeps querying the episode-start surface."""
    submap = ObjectSubmap("banana-1", "banana", voxel_size_m=0.1)
    points = np.asarray([[0.01, 0.01, 1.01], [0.11, 0.01, 1.01]])
    colors = np.asarray([[10, 20, 30], [40, 50, 60]], dtype=np.uint8)
    for sequence_id in (0, 1, 2):
        submap.integrate_surface(points, colors, np.eye(4), sequence_id=sequence_id)
    frozen = submap.snapshot()

    submap.apply_unassociated_voxel_evidence(
        frozen.voxel_indices_object,
        np.full(frozen.voxel_count, -10.0, dtype=np.float32),
        stored_voxel_count=frozen.voxel_count,
        reference_voxel_count=frozen.voxel_count,
    )
    assert submap.snapshot().voxel_count == 0

    repeated = submap.apply_unassociated_voxel_evidence(
        frozen.voxel_indices_object,
        np.full(frozen.voxel_count, -1.0, dtype=np.float32),
        stored_voxel_count=frozen.voxel_count,
        reference_voxel_count=frozen.voxel_count,
    )

    assert repeated.evaluated_voxel_count == frozen.voxel_count
    assert repeated.g_sum == pytest.approx(-2.0)
    assert repeated.object_log_odds_evidence == pytest.approx(-1.0)


def test_occluded_low_probability_voxel_cannot_repeat_object_deletion():
    submap = ObjectSubmap('x', 'x', voxel_size_m=.1)
    for sequence_id in range(3):
        submap.integrate_surface(np.array([[.01, .01, 1.01]]),
                                 np.zeros((1, 3), dtype=np.uint8), np.eye(4),
                                 sequence_id=sequence_id)
    frozen = submap.snapshot()
    def update(delta, eligible=True, **kwargs):
        return submap.apply_unassociated_voxel_evidence(
            frozen.voxel_indices_object, np.array([delta]),
            stored_voxel_count=1, evidence_eligible_mask=np.array([eligible]), **kwargs)
    assert update(-100).object_log_odds_evidence == -1
    state = next(iter(submap._voxels.values()))
    assert state.voxel_occupancy_log_odds == submap.config.minimum_log_odds
    assert update(-100, False).object_log_odds_evidence == 0
    assert state.voxel_occupancy_log_odds == submap.config.minimum_log_odds
    assert update(0).object_log_odds_evidence == 0
    assert update(-1, apply_object_evidence=False).object_log_odds_evidence == 0
    assert update(100).object_log_odds_evidence == 0
    assert state.voxel_occupancy_log_odds == submap.config.maximum_log_odds


def test_partial_occlusion_keeps_unknown_voxels_in_denominator():
    submap = ObjectSubmap('x', 'x', voxel_size_m=.1)
    for sequence_id in range(3):
        submap.integrate_surface(np.array([[.01, .01, 1.01], [.11, .01, 1.01]]),
                                 np.zeros((2, 3), dtype=np.uint8), np.eye(4),
                                 sequence_id=sequence_id)
    frozen = submap.snapshot()
    result = submap.apply_unassociated_voxel_evidence(
        frozen.voxel_indices_object, np.array([-100., 0.]), stored_voxel_count=2,
        evidence_eligible_mask=np.array([True, False]))
    assert result.observable_voxel_count == 1
    assert result.absent_fraction == .5
    assert result.object_log_odds_evidence == -.5


@pytest.mark.parametrize('absent_count', [0, 13, 15, 16, 20, 32])
def test_whole_reference_absence_threshold_survives_repeated_updates(absent_count):
    submap = ObjectSubmap('potato-1', 'yellow potato', voxel_size_m=.1)
    points = np.column_stack((np.arange(32) * .1 + .01,
                              np.full(32, .01), np.full(32, 1.01)))
    for sequence_id in range(3):
        submap.integrate_surface(points, np.zeros((32, 3), dtype=np.uint8),
                                 np.eye(4), sequence_id=sequence_id)
    frozen = submap.snapshot()
    assert frozen.voxel_count == 32
    eligible = np.arange(32) < absent_count
    # Even erroneous nonzero values must not update ineligible voxels.
    for _ in range(10):
        result = submap.apply_unassociated_voxel_evidence(
            frozen.voxel_indices_object, np.full(32, -100.),
            stored_voxel_count=32, reference_voxel_count=32,
            evidence_eligible_mask=eligible)
        assert result.reference_voxel_count == 32
        assert result.observable_voxel_count == absent_count
        assert result.absent_voxel_count == absent_count
        assert result.updated_voxel_count == absent_count
        assert result.absent_fraction == pytest.approx(absent_count / 32)
        expected = -absent_count / 32 if absent_count >= 16 else 0.
        assert result.object_log_odds_evidence == pytest.approx(expected)
        assert result.active_voxel_count == 32 - absent_count
        for index, can_observe, prior in zip(
            frozen.voxel_indices_object, eligible, frozen.voxel_occupancy_log_odds
        ):
            if not can_observe:
                assert submap._voxels[tuple(index)].voxel_occupancy_log_odds == pytest.approx(prior)


def test_absence_uses_reference_count_not_current_stored_count():
    submap = ObjectSubmap('x', 'x', voxel_size_m=.1)
    for sequence_id in range(3):
        submap.integrate_surface(np.array([[.01, .01, 1.01]]),
                                 np.zeros((1, 3), dtype=np.uint8), np.eye(4),
                                 sequence_id=sequence_id)
    frozen = submap.snapshot()
    result = submap.apply_unassociated_voxel_evidence(
        frozen.voxel_indices_object, np.array([-100.]),
        stored_voxel_count=1, reference_voxel_count=4,
        evidence_eligible_mask=np.array([True]))
    assert result.absent_voxel_count == 1
    assert result.absent_fraction == .25
    assert result.object_log_odds_evidence == 0.
