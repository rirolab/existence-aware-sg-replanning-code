"""A confirmed identity must not replace absence memory with an empty map."""

from types import SimpleNamespace

import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.mapping.container_height import ContainerHeightCalibrator
from probabilistic_voxel_sg.geometry.bbox_height import BBoxTopCalibrator
from probabilistic_voxel_sg.runtime.node import (
    LiveObjectGeometry, prepare_geometry_recovery, commit_geometry_recovery,
    geometry_recovery_status,
)
from probabilistic_voxel_sg.runtime.status_log import minimal_status_record


POINTS = np.array([[x, y, 1.] for x in (.01, .05, .09) for y in (.01, .05, .09)])
COLORS = np.zeros((len(POINTS), 3), dtype=np.uint8)


def exhausted_item():
    submap = ObjectSubmap('tomato_1', 'tomato', voxel_size_m=.02)
    for frame in range(3):
        submap.integrate_surface(POINTS, COLORS, np.eye(4), sequence_id=frame)
    old = LiveObjectGeometry('tomato_1', 'tomato', submap, np.zeros(3), 1, 2, .2)
    old.aabb_bootstrap.handed_off = True
    old.empirical_reference_snapshot = submap.snapshot()
    old.empirical_reference_voxel_count = old.empirical_reference_snapshot.voxel_count
    submap.apply_unassociated_voxel_evidence(
        old.empirical_reference_snapshot.voxel_indices_object,
        np.full(old.empirical_reference_voxel_count, -100.),
        stored_voxel_count=old.empirical_reference_voxel_count,
    )
    assert old.submap.active_voxel_count == 0
    return old


def prepare(old, **kwargs):
    arguments = dict(confirmed_observation=True, points_world=POINTS,
                     position_world_m=np.median(POINTS, axis=0), track_id=9,
                     frame_index=10, timestamp_s=1.)
    arguments.update(kwargs)
    return prepare_geometry_recovery(old, **arguments)


def test_recovery_diagnostics_survive_minimal_log_without_stale_weights():
    old = exhausted_item()
    prepare(old, confirmed_observation=False)
    assert geometry_recovery_status(old, 10)['reason'] == 'observation_not_authorized'
    prepare(old, points_world=None)
    assert geometry_recovery_status(old, 10)['reason'] == 'invalid_points_or_pose'
    fresh = prepare(old)
    fresh.geometry_measurement_weight = .2
    assert not commit_geometry_recovery({old.object_id: old}, {}, old.object_id)
    diagnostic = geometry_recovery_status(old, 10)
    assert diagnostic['reason'] == 'no_active_voxels'
    assert diagnostic['active_voxel_count'] == 0
    assert diagnostic['shape_weight'] == .2
    result = minimal_status_record({'objects': [{'geometry_recovery': diagnostic}]})
    assert result['objects'][0]['geometry_recovery'] == diagnostic
    next_frame = geometry_recovery_status(old, 11)
    assert next_frame['reason'] == 'recovery_not_attempted_this_frame'
    assert 'shape_weight' not in next_frame


@pytest.mark.parametrize('changes', [dict(confirmed_observation=False),
    dict(points_world=None), dict(points_world=np.empty((0, 3))),
    dict(points_world=np.full((1, 3), np.nan)), dict(position_world_m=None)])
def test_candidate_or_invalid_depth_cannot_replace_old_reference(changes):
    old = exhausted_item()
    reference = old.empirical_reference_snapshot
    assert prepare(old, **changes) is None
    old.pause_missing_evidence(confirmed_observation=True)
    assert old.geometry_recovery is None
    assert old.empirical_reference_snapshot is reference
    assert old.empirical_reference_voxel_count == len(POINTS)


def test_fresh_geometry_is_staged_until_active_then_swapped_with_same_id():
    old = exhausted_item()
    old.reference_required_for_publication = True
    old.deferred_absence_evidence = [-2., -1.]
    old.shadow_deferred_absence_evidence = [-.5]
    reference = old.empirical_reference_snapshot
    old_pose = old.pose().copy()
    objects, archives = {old.object_id: old}, {}
    fresh = prepare(old)
    assert fresh.reference_required_for_publication
    assert fresh is not old and fresh.object_id == old.object_id
    assert not fresh.aabb_bootstrap.handed_off
    assert fresh.submap.config == old.submap.config
    assert fresh.submap.allocated_voxel_count == 0
    assert not commit_geometry_recovery(objects, archives, old.object_id)
    # Normal evidence accumulation, not force-activating a voxel on the first hit.
    for frame in range(10, 40):
        assert prepare(old, frame_index=frame) is fresh
        fresh.submap.integrate_surface(POINTS, COLORS, fresh.pose(),
                                       sequence_id=frame, observation_weight=.2)
        if commit_geometry_recovery(objects, archives, old.object_id):
            break
        assert objects[old.object_id] is old
        assert old.empirical_reference_snapshot is reference
        np.testing.assert_array_equal(old.pose(), old_pose)
    else:
        pytest.fail('fresh geometry never became active')
    assert frame > 10
    assert objects[old.object_id] is fresh
    assert archives[old.object_id] is old
    assert old.empirical_reference_snapshot is reference
    assert old.geometry_recovery is None
    assert fresh.empirical_reference_snapshot is None
    assert fresh.submap.active_voxel_count > 0
    assert fresh.geometry_update_reason == 'confirmed_geometry_rebuilt'
    assert fresh.deferred_absence_evidence == [-2., -1.]
    assert fresh.deferred_absence_evidence is not old.deferred_absence_evidence
    assert fresh.shadow_deferred_absence_evidence == [-.5]
    assert geometry_recovery_status(fresh, frame)['state'] == 'committed'


def test_failed_recovery_keeps_old_voxels_available_for_fresh_absence_checks():
    old = exhausted_item()
    reference = old.empirical_reference_snapshot
    prepare(old)
    old.pause_missing_evidence(confirmed_observation=True)
    result = old.submap.apply_unassociated_voxel_evidence(
        reference.voxel_indices_object, np.full(reference.voxel_count, -1.),
        stored_voxel_count=reference.voxel_count,
        reference_voxel_count=old.empirical_reference_voxel_count,
    )
    assert result.object_log_odds_evidence == -1.


def test_filtered_out_recovery_does_not_replace_old_geometry(monkeypatch):
    old = exhausted_item()
    fresh = prepare(old)
    for frame in range(10, 13):
        fresh.submap.integrate_surface(POINTS, COLORS, fresh.pose(), sequence_id=frame)
    assert fresh.submap.active_voxel_count > 0
    monkeypatch.setattr('probabilistic_voxel_sg.runtime.node.finalize_world_geometry',
                        lambda *args, **kwargs: SimpleNamespace(aabb=None))
    objects, archives = {old.object_id: old}, {}
    assert not commit_geometry_recovery(objects, archives, old.object_id)
    assert objects[old.object_id] is old
    assert old.empirical_reference_voxel_count == len(POINTS)
    assert archives == {}


def test_retired_object_uses_existing_reactivation_path_instead():
    old = exhausted_item()
    old.retired = True
    assert prepare(old) is None


def test_active_occluded_geometry_and_initial_accumulation_are_not_rebuilt():
    old = exhausted_item()
    for frame in range(3, 43):
        old.submap.integrate_surface(POINTS, COLORS, old.pose(), sequence_id=frame)
    assert old.submap.active_voxel_count > 0
    assert prepare(old) is None
    initial = LiveObjectGeometry('new', 'tomato', ObjectSubmap('new', 'tomato', voxel_size_m=.02),
                                  np.zeros(3), 1, 0, 0.)
    assert prepare(initial) is None


def test_container_calibrations_restart_and_track_change_discards_pending_only():
    old = exhausted_item()
    old.receptacle_role = 'container'
    old.container_height_calibrator = ContainerHeightCalibrator(required_observations=1)
    old.bbox_top_calibrator = BBoxTopCalibrator(required_observations=1)
    points = np.repeat(POINTS, 10, axis=0)
    old.container_height_calibrator.observe(points, old.pose())
    old.bbox_top_calibrator.observe(points[:, 2], len(points))
    assert old.container_height_calibrator.ready and old.bbox_top_calibrator.ready
    fresh = prepare(old)
    assert not fresh.container_height_calibrator.ready
    assert not fresh.bbox_top_calibrator.ready
    assert fresh.receptacle_role == 'container'
    replacement = prepare(old, track_id=10)
    assert replacement is not fresh
    assert old.empirical_reference_voxel_count == len(POINTS)
