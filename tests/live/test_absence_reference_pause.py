"""Tentative reassociation must not restart a shrinking absence reference."""

import ast
from pathlib import Path

import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.runtime.node import LiveObjectGeometry


def make_item():
    submap = ObjectSubmap('potato_1', 'yellow potato', voxel_size_m=.02)
    points = np.column_stack((np.arange(40) * .04, np.zeros(40), np.ones(40)))
    for frame in range(3):
        submap.integrate_surface(points, np.zeros((40, 3), dtype=np.uint8),
                                 np.eye(4), sequence_id=frame)
    item = LiveObjectGeometry('potato_1', 'yellow potato', submap, np.zeros(3), 1, 2, .2)
    item.empirical_reference_snapshot = submap.snapshot()
    item.empirical_reference_voxel_count = 40
    return item


def apply_absence(item, delta):
    reference = item.empirical_reference_snapshot
    return item.submap.apply_unassociated_voxel_evidence(
        reference.voxel_indices_object, delta,
        stored_voxel_count=reference.voxel_count,
        reference_voxel_count=item.empirical_reference_voxel_count,
    )


def test_repeated_hypotheses_keep_40_voxel_reference_after_only_two_remain():
    item = make_item()
    reference = item.empirical_reference_snapshot
    assert reference.voxel_count == 40
    evidence = np.r_[np.full(38, -100.), 0., 0.]
    first = apply_absence(item, evidence)
    assert item.submap.active_voxel_count == 2
    assert first.object_log_odds_evidence == pytest.approx(-.95)

    # Each tentative candidate pauses checks without changing saved evidence.
    for _ in range(4):
        before = item.submap.snapshot()
        item.pause_missing_evidence(confirmed_observation=False)
        assert item.empirical_reference_snapshot is reference
        assert item.empirical_reference_voxel_count == 40
        np.testing.assert_array_equal(item.submap.snapshot().voxel_occupancy_log_odds,
                                      before.voxel_occupancy_log_odds)
        # After candidate expiry, fresh negative measurements still query all
        # old voxels, including the 38 now inactive in the mutable map.
        resumed = apply_absence(item, evidence)
        assert resumed.reference_voxel_count == 40
        assert resumed.absent_voxel_count == 38
        assert resumed.object_log_odds_evidence == pytest.approx(-.95)


def test_confirmed_observation_releases_reference_without_resetting_voxel_beliefs():
    item = make_item()
    before = item.submap.snapshot()
    item.pause_missing_evidence(confirmed_observation=True)
    assert item.empirical_reference_snapshot is None
    assert item.empirical_reference_voxel_count is None
    np.testing.assert_array_equal(item.submap.snapshot().voxel_occupancy_log_odds,
                                  before.voxel_occupancy_log_odds)


def test_pause_without_existing_reference_does_not_create_one():
    item = make_item()
    item.empirical_reference_snapshot = None
    item.empirical_reference_voxel_count = None
    item.pause_missing_evidence(confirmed_observation=False)
    assert item.empirical_reference_snapshot is None
    assert item.empirical_reference_voxel_count is None


def test_runtime_resets_only_for_geometry_authorised_matches():
    path = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(path.read_text())
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and isinstance(n.func, ast.Name) and n.func.id == 'update_object_depth_belief']
    assert any(keyword.arg == 'confirmed_observation'
               and ast.unparse(keyword.value) == 'object_id in geometry_reference_refresh_ids'
               for call in calls for keyword in call.keywords)
    guards = [n for n in ast.walk(tree) if isinstance(n, ast.If)
              and ast.unparse(n.test) == 'item.shape_updated and item.submap.active_voxel_count > 0']
    assert any('geometry_reference_refresh_ids.add(object_id)' in ast.unparse(n) for n in guards)
