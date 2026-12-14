"""Exact representative-color and state checks for grouped surface fusion."""
import numpy as np
import pytest

from probabilistic_voxel_sg.mapping.submap import ObjectSubmap
from probabilistic_voxel_sg.mapping.submap import map as submap_module


@pytest.mark.parametrize("seed", range(5))
def test_stable_grouping_matches_full_scan_including_ties(seed):
    rng = np.random.default_rng(seed)
    points = rng.uniform(-.2, .2, (5000, 3))
    # Symmetric and repeated points test argmin's first-occurrence policy.
    points[:4] = [[1.01, 1.02, 1.02], [1.03, 1.02, 1.02]] * 2
    colors = rng.integers(0, 256, (5000, 3), dtype=np.uint8)
    points, colors = points[::-1], colors[::-1]  # Non-contiguous input.
    indices = np.floor(points / .05).astype(np.int64)
    unique, inverse, counts = np.unique(indices, axis=0, return_inverse=True, return_counts=True)
    for rows in [np.arange(len(unique)), np.arange(len(unique))[::3], np.array([], dtype=int)]:
        actual = submap_module._group_reference_indices(points, inverse, counts, rows)
        assert set(actual) == set(rows)
        for row in rows:
            members = np.flatnonzero(inverse == row)
            centroid = np.mean(points[members], axis=0)
            distances = np.sum((points[members] - centroid) ** 2, axis=1)
            expected = members[np.argmin(distances)]
            assert actual[row] == expected
            np.testing.assert_array_equal(colors[actual[row]], colors[expected])


@pytest.mark.parametrize("reinforce", [False, True])
@pytest.mark.parametrize("weight", [0., .37, 1.])
def test_existing_colors_are_never_recomputed_and_new_cells_keep_real_colors(monkeypatch, reinforce, weight):
    observed_rows = []
    original = submap_module._group_reference_indices

    def record(*args):
        observed_rows.append(len(args[-1]))
        return original(*args)

    monkeypatch.setattr(submap_module, "_group_reference_indices", record)
    submap = ObjectSubmap("tray", "white tray", voxel_size_m=.1)
    # Binary-exact symmetric coordinates make this a true distance tie.
    points = np.array([[.015625, .01, .01], [.046875, .01, .01], [.11, .01, .01]])
    colors = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=np.uint8)
    for sequence, current_colors in enumerate([colors, 255 - colors]):
        update = submap.integrate_surface(points, current_colors, np.eye(4),
            sequence_id=sequence, observation_weight=weight, reinforce_existing=reinforce)
        assert update.observed_voxel_count == 2
        assert update.allocated_voxel_count == (2 if sequence == 0 else 0)
    assert observed_rows == [2, 0]
    for key, count, color in [((0, 0, 0), 4, colors[0]), ((1, 0, 0), 2, colors[2])]:
        state = submap._voxels[key]
        assert state.point_count == count and state.observation_count == 2
        assert state.last_observed_sequence == 1
        np.testing.assert_array_equal(state.reference_color_rgb, color)
        assert state.voxel_occupancy_log_odds == (submap.config.surface_increment * weight if reinforce else 0.)
    update = submap.integrate_surface(np.vstack([points, [.21, .01, .01]]),
        np.vstack([255 - colors, [10, 20, 30]]), np.eye(4), sequence_id=2)
    assert update.allocated_voxel_count == 1 and observed_rows[-1] == 1
    np.testing.assert_array_equal(submap._voxels[(2, 0, 0)].reference_color_rgb, [10, 20, 30])


def test_first_surface_does_not_allocate_disconnected_noise():
    submap = ObjectSubmap("tray", "tray", voxel_size_m=.1)
    points = np.array([[.01, .01, .01], [.11, .01, .01], [2., 2., 2.]])
    update = submap.integrate_surface(points, np.zeros((3, 3), dtype=np.uint8),
                                      np.eye(4), sequence_id=0)
    assert update.observed_voxel_count == update.allocated_voxel_count == 2
    assert (20, 20, 20) not in submap._voxels
