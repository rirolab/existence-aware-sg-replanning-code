"""Radius-query regression against a dense DBSCAN graph oracle."""
import numpy as np
import pytest
from scipy.sparse.csgraph import connected_components

from probabilistic_voxel_sg.geometry.workspace import _largest_dbscan_cluster


def dense_largest_cluster(points, eps, minimum):
    delta = points[:, None, :] - points[None, :, :]
    adjacent = np.einsum('ijk,ijk->ij', delta, delta) <= eps*eps
    core = adjacent.sum(axis=1) >= minimum
    if not core.any():
        return points.copy()
    count, components = connected_components(adjacent[np.ix_(core, core)], directed=False)
    labels = np.full(len(points), -1)
    labels[core] = components
    for index in np.flatnonzero(~core):
        neighbors = labels[core & adjacent[index]]
        if len(neighbors):
            labels[index] = neighbors.min()
    sizes = np.bincount(labels[labels >= 0], minlength=count)
    return points[labels == np.argmax(sizes)]


@pytest.mark.parametrize('seed', range(12))
def test_radius_search_matches_dense_core_and_border_components(seed):
    rng = np.random.default_rng(seed)
    points = np.r_[rng.normal(0, .012, (30, 3)),
                   rng.normal([.2, 0, 0], .018, (25, 3)),
                   rng.uniform(-.3, .3, (15, 3))]
    rng.shuffle(points)
    original = points.copy()
    expected = dense_largest_cluster(points, .04, 5)
    actual = _largest_dbscan_cluster(points, eps_m=.04, min_samples=5)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(points, original)


def test_radius_boundary_and_duplicate_points_keep_original_inclusive_rule():
    eps = .05
    points = np.array([[0, 0, 0], [0, 0, 0], [eps, 0, 0],
                       [np.nextafter(eps, np.inf), 0, 0], [1, 1, 1]])
    np.testing.assert_array_equal(
        _largest_dbscan_cluster(points, eps_m=eps, min_samples=4),
        dense_largest_cluster(points, eps, 4),
    )


def test_equal_size_clusters_select_first_and_all_noise_falls_back_to_all_points():
    points = np.array([[0, 0, 0], [.01, 0, 0], [1, 0, 0], [1.01, 0, 0]])
    np.testing.assert_array_equal(
        _largest_dbscan_cluster(points, eps_m=.02, min_samples=2), points[:2])
    np.testing.assert_array_equal(
        _largest_dbscan_cluster(points, eps_m=.001, min_samples=2), points)
    assert _largest_dbscan_cluster(np.empty((0, 3)), eps_m=.02, min_samples=2).shape == (0, 3)
