import unittest

import numpy as np

from probabilistic_voxel_sg.runtime.node import build_spatial_relation_status
from probabilistic_voxel_sg.scene_graph import SpatialRelationConfig, WorldAABB


class SceneGraphStatusTest(unittest.TestCase):
    def test_in_only_parent_never_takes_on_evidence(self):
        # 2026-10-14 bowl rule: ON evidence is not relabelled as IN.
        shelf = WorldAABB('shelf_1', 'shelf', np.array([.8, -.14, .82]),
                          np.array([1.07, .42, 1.26]), 100)
        carrot = WorldAABB('carrot_1', 'carrot', np.array([.86, .06, 1.24]),
                           np.array([.94, .18, 1.34]), 17)
        edges, diagnostics = build_spatial_relation_status(
            [carrot, shelf], SpatialRelationConfig(min_relation_confidence=.5),
            receptacle_capabilities={'shelf': ('in',)},
        )
        self.assertEqual(edges, [])
        self.assertEqual(diagnostics['candidates'][0]['relation'], 'in')
        self.assertGreater(diagnostics['candidates'][0]['geometry_scores']['on'], .5)
        self.assertLess(diagnostics['candidates'][0]['score'], .5)

    def test_on_only_shelf_accepts_in_evidence_as_on(self):
        # 2026-11-02: a child inside an ON-only shelf box is ON it.
        shelf = WorldAABB('shelf_1', 'shelf', np.array([.8, -.14, .82]),
                          np.array([1.07, .42, 1.26]), 100)
        cup = WorldAABB('cup_1', 'cup', np.array([.86, .06, .84]),
                        np.array([.94, .14, .96]), 17)
        edges, _ = build_spatial_relation_status(
            [cup, shelf], SpatialRelationConfig(min_relation_confidence=.5),
            receptacle_capabilities={'shelf': ('on',)},
        )
        self.assertEqual([(e['child'], e['relation'], e['parent']) for e in edges], [('cup_1', 'on', 'shelf_1')])
        self.assertEqual(edges[0]['score'], max(edges[0]['geometry_scores'].values()))
        self.assertGreater(edges[0]['geometry_scores']['in'], edges[0]['geometry_scores']['on'])

    def test_status_exposes_selected_edges_and_candidate_features(self):
        countertop = WorldAABB(
            "countertop_1", "countertop",
            np.asarray([-1.0, -1.0, -0.1]),
            np.asarray([1.0, 1.0, 0.0]), 10,
        )
        cup = WorldAABB(
            "cup_1", "cup",
            np.asarray([-0.05, -0.05, 0.0]),
            np.asarray([0.05, 0.05, 0.1]), 10,
        )

        edges, diagnostics = build_spatial_relation_status(
            [cup, countertop], SpatialRelationConfig()
        )

        self.assertEqual(len(edges), 1)
        self.assertEqual(edges[0]["child"], "cup_1")
        self.assertEqual(edges[0]["relation"], "on")
        self.assertEqual(edges[0]["parent"], "countertop_1")
        self.assertGreater(diagnostics["candidate_count"], 0)
        self.assertIn("xy_coverage", diagnostics["candidates"][0]["features"])
        constrained, diag = build_spatial_relation_status(
            [cup, countertop], SpatialRelationConfig(),
            receptacle_capabilities={"countertop": ("on",)},
        )
        self.assertEqual(constrained, edges)
        self.assertTrue(all(c["relation"] == "on" for c in diag["candidates"]))
        disabled, _ = build_spatial_relation_status(
            [cup, countertop], SpatialRelationConfig(), receptacle_capabilities={}
        )
        self.assertEqual(disabled, [])


if __name__ == "__main__":
    unittest.main()


class TwoLevelStatusTest(unittest.TestCase):
    def test_level_from_child_centre_against_parent_half_height(self):
        shelf = WorldAABB('shelf_1', 'big wooden shelf', np.array([0., 0., 1.]), np.array([.4, .3, 1.4]), 100)
        lower = WorldAABB('cup_1', 'cup', np.array([.1, .1, 1.02]), np.array([.18, .18, 1.12]), 20)
        upper = WorldAABB('can_1', 'can', np.array([.25, .1, 1.22]), np.array([.32, .17, 1.32]), 20)
        config = SpatialRelationConfig(two_level_labels=(('big wooden shelf', ('on', 'in')),))
        edges, _ = build_spatial_relation_status([lower, upper, shelf], config)
        levels = {edge['child']: edge.get('level') for edge in edges if edge['parent'] == 'shelf_1'}
        self.assertEqual(levels, {'cup_1': 1, 'can_1': 2})
        # Fridge-style IN-only levels: a child ON the parent gets no level.
        fridge = WorldAABB('fridge_1', 'compact refrigerator', np.array([0., 0., 0.]), np.array([.4, .4, .5]), 100)
        top = WorldAABB('cup_2', 'cup', np.array([.1, .1, .5]), np.array([.2, .2, .6]), 20)
        inside = WorldAABB('can_2', 'can', np.array([.1, .1, .05]), np.array([.2, .2, .15]), 20)
        config = SpatialRelationConfig(two_level_labels=(('compact refrigerator', ('in',)),))
        edges, _ = build_spatial_relation_status([top, inside, fridge], config)
        found = {edge['child']: (edge['relation'], edge.get('level')) for edge in edges}
        self.assertEqual(found['can_2'], ('in', 1))
        self.assertEqual(found['cup_2'], ('on', None))
        plain, _ = build_spatial_relation_status([lower, upper, shelf], SpatialRelationConfig())
        self.assertTrue(all('level' not in edge for edge in plain))
