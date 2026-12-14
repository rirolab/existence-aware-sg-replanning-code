"""Live geometry must not inherit the countertop's XY footprint."""

import ast
from pathlib import Path

import numpy as np
import pytest

from probabilistic_voxel_sg.geometry.workspace import WorkspaceModel
from probabilistic_voxel_sg.runtime.node import build_spatial_relation_status
from probabilistic_voxel_sg.scene_graph import SpatialRelationConfig, finalize_world_geometry
from probabilistic_voxel_sg.scene_graph.observation_bootstrap import ObservationAABBBootstrap


def workspace():
    return WorkspaceModel(
        origin_world_m=np.array([0., 0., .82]), axes_world=np.eye(3),
        countertop_xy_bounds_m=(np.array([.41, -.71]), np.array([.94, .98])),
        countertop_min_z_m=-.01, sink_xy_bounds_m=None, sink_min_z_m=None,
    )


def test_runtime_disables_countertop_xy_clipping_in_all_geometry_paths():
    # Include initial observation fallback and exhausted-geometry recovery.
    source = Path(__file__).resolve().parents[2] / 'src/probabilistic_voxel_sg/runtime/node.py'
    tree = ast.parse(source.read_text())
    options = {'clip_countertop_xy_when_anchored': [],
               'intersect_aabb_with_countertop_xy': []}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            for keyword in node.keywords:
                if keyword.arg in options:
                    options[keyword.arg].append(ast.literal_eval(keyword.value))
    assert options['clip_countertop_xy_when_anchored'] == [False, False, False]
    assert options['intersect_aabb_with_countertop_xy'] == [False]


@pytest.mark.parametrize('label', ['big wooden shelf', 'compact refrigerator'])
def test_structure_keeps_its_own_extent_beyond_countertop(label):
    points = np.array([[.80, -.22, .84], [1.065, .295, 1.255]])
    result = finalize_world_geometry(
        'structure', label, points, .01, workspace_model=workspace(),
        intersect_aabb_with_countertop_xy=False,
        apply_workspace_point_filter=False, clip_points_to_final_aabb=True,
    )
    np.testing.assert_array_equal(result.points_world, points)
    assert result.aabb_clipped_count == 0
    assert result.aabb.max_xyz[0] > 1.06
    np.testing.assert_array_equal(result.aabb.max_xyz, result.unconstrained_aabb.max_xyz)


def test_cloth_crossing_countertop_anchor_boundary_keeps_extent_and_relation():
    shelf = finalize_world_geometry(
        'shelf', 'big wooden shelf',
        np.array([[.80, -.22, .84], [1.065, .295, 1.255]]), .01,
        workspace_model=workspace(), apply_workspace_point_filter=False,
        clip_points_to_final_aabb=True,
    )
    widths = []
    # Median moves across x=.94 while both physical extents stay the same.
    for center in [.939, .941, .939, .941]:
        points = np.array([[.855, -.045, 1.195], [center, .03, 1.205],
                           [1.025, .105, 1.215]])
        result = finalize_world_geometry(
            'cloth', 'blue dishcloth', points, .01, workspace_model=workspace(),
            clip_countertop_xy_when_anchored=False,
        )
        np.testing.assert_array_equal(result.points_world, points)
        assert result.countertop_xy_removed_count == 0
        widths.append(result.aabb.max_xyz[0] - result.aabb.min_xyz[0])
        edges, _ = build_spatial_relation_status(
            [result.aabb, shelf.aabb], SpatialRelationConfig(min_relation_confidence=.5))
        assert any(e['child'] == 'cloth' and e['parent'] == 'shelf'
                   and e['relation'] == 'in' for e in edges)
    np.testing.assert_allclose(widths, [.18] * 4)


def test_bootstrap_keeps_overhang_and_no_height_ceiling_but_preserves_floor_filter():
    points = np.array([[.85, 0., 1.2], [1.025, 0., 1.2],
                       [.94, 0., 2.5], [.94, 0., .5]])
    options = dict(workspace_model=workspace(), clip_countertop_xy_when_anchored=False)
    empty = finalize_world_geometry('cloth', 'cloth', np.empty((0, 3)), .01, **options)
    bootstrap = ObservationAABBBootstrap()
    bootstrap.observe(points, np.eye(4), 1)
    result, source = bootstrap.resolve(empty, 'cloth', 'cloth', np.eye(4), .01, **options)
    assert source == 'observation_bootstrap'
    assert result.workspace_removed_count == 1
    np.testing.assert_array_equal(result.points_world, points[:3])
    assert result.aabb.max_xyz[0] > 1.02
    assert result.aabb.max_xyz[2] > 2.5
