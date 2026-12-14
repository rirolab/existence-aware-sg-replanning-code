import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from probabilistic_voxel_sg.scene_graph import (
    SpatialRelationConfig,
    WorldAABB,
    infer_spatial_relations,
    load_spatial_relation_config,
    relation_confidences,
)


def box(object_id, label, minimum, maximum):
    return WorldAABB(
        object_id,
        label,
        np.asarray(minimum, dtype=np.float64),
        np.asarray(maximum, dtype=np.float64),
        1,
    )


class SpatialRelationsTest(unittest.TestCase):
    def test_close_scores_still_select_highest_allowed_candidate(self):
        parent = box("counter", "countertop", [-1, -1, -.1], [1, 1, 0])
        child = box("cloth", "cloth", [-.05, -.05, 0], [.05, .05, .1])
        _, features = relation_confidences(child, parent, SpatialRelationConfig())
        with patch("probabilistic_voxel_sg.scene_graph.spatial_relations.relation_confidences",
                   return_value=({"on": .80, "in": .81}, features)):
            result = infer_spatial_relations([child, parent], receptacle_capabilities={"countertop": ("on", "in")})
            self.assertEqual(result.edges[0].relation, "in")
            self.assertTrue(result.edges[0].ambiguous)  # diagnostic only
            on_only = infer_spatial_relations([child, parent], receptacle_capabilities={"countertop": ("on",)})
            self.assertEqual(on_only.edges[0].relation, "on")
            self.assertEqual(on_only.edges[0].score, .81)  # ON-only parent takes IN evidence as ON

    def test_below_threshold_candidate_cannot_win_with_specificity_bonus(self):
        child = box("cloth", "cloth", [-.05, -.05, 0], [.05, .05, .1])
        valid = box("valid", "support", [-1, -1, -.1], [1, 1, 0])
        weak = box("weak", "support", [-1, -1, -.1], [1, 1, 0])
        _, features = relation_confidences(child, valid, SpatialRelationConfig())
        def confidences(c, p, config):
            return {"on": .60 if p.object_id == "valid" else .54}, features
        def rank(score, features, config):
            return .99 if score == .54 else .65
        with patch("probabilistic_voxel_sg.scene_graph.spatial_relations.relation_confidences", side_effect=confidences), patch(
                "probabilistic_voxel_sg.scene_graph.spatial_relations._direct_parent_score", side_effect=rank):
            result = infer_spatial_relations([child, valid, weak], receptacle_capabilities={"support": ("on",)})
            self.assertEqual(self.edge_for(result, "cloth").parent_id, "valid")

    def test_single_on_predicate_takes_in_evidence_as_on(self):
        parent = box("counter", "countertop", [0, 0, 0], [1, 1, 1])
        child = box("cloth", "cloth", [.4, .4, .9], [.5, .5, .99])
        self.assertEqual(self.edge_for(infer_spatial_relations([child, parent]), "cloth").relation, "in")
        result = infer_spatial_relations([child, parent], receptacle_capabilities={"countertop": ("on",)})
        self.assertEqual(self.edge_for(result, "cloth").relation, "on")

    def test_lower_shelf_tier_is_on_shelf(self):
        # 2026-11-02 live T10: blue cloth on the lower tier, 14 cm below the shelf box top.
        shelf = box("shelf", "big wooden shelf", [.70, -.62, .84], [.93, -.20, 1.098])
        cloth = box("cloth", "blue cloth", [.74, -.55, .93], [.86, -.42, .96])
        result = infer_spatial_relations([cloth, shelf], receptacle_capabilities={"big wooden shelf": ("on",)})
        self.assertEqual((self.edge_for(result, "cloth").relation, self.edge_for(result, "cloth").parent_id), ("on", "shelf"))

    def test_in_only_container_still_never_takes_on_evidence(self):
        bowl = box("bowl", "purple bowl", [0, 0, 0], [.2, .2, .08])
        cup = box("cup", "pink cup", [.05, .05, .08], [.15, .15, .18])  # resting on the rim
        on_score, _ = relation_confidences(cup, bowl, SpatialRelationConfig())
        self.assertGreater(on_score["on"], .5)
        result = infer_spatial_relations([cup, bowl], receptacle_capabilities={"purple bowl": ("in",)})
        self.assertEqual(result.edges, ())

    def test_object_in_sink_prefers_sink_over_counter(self):
        counter = box("counter", "countertop", [0, 0, .6], [1.2, 1, .84])
        sink = box("sink", "silver sink", [.1, .1, .62], [.5, .5, .84])
        plate = box("plate", "pink plate", [.2, .2, .64], [.35, .35, .67])
        result = infer_spatial_relations([plate, sink, counter], receptacle_capabilities={
            "countertop": ("on",), "silver sink": ("in",)})
        edge = self.edge_for(result, "plate")
        self.assertEqual((edge.relation, edge.parent_id), ("in", "sink"))

    def test_carrot_on_shelf_does_not_become_in_without_sufficient_containment(self):
        shelf = box('shelf', 'big wooden shelf', [.8, -.14, .82], [1.07, .42, 1.26])
        carrot = box('carrot', 'orange carrot', [.86, .06, 1.24], [.94, .18, 1.34])
        config = SpatialRelationConfig(min_relation_confidence=.5)
        result = infer_spatial_relations([carrot, shelf], config,
                    receptacle_capabilities={'big wooden shelf': ('in',)})
        self.assertEqual(result.edges, ())
        for allowed in [('on',), ('on', 'in')]:
            result = infer_spatial_relations([carrot, shelf], config,
                    receptacle_capabilities={'big wooden shelf': allowed})
            edge = self.edge_for(result, 'carrot')
            self.assertEqual(edge.relation, 'on')
            self.assertAlmostEqual(edge.score, .912749967194707, places=6)

    def test_single_predicate_does_not_connect_weak_geometry(self):
        parent = box('parent', 'shelf', [0, 0, 0], [1, 1, 1])
        child = box('child', 'cup', [.4, .4, 1.5], [.5, .5, 1.6])
        for allowed in [('on',), ('in',), ('on', 'in')]:
            with self.subTest(allowed=allowed):
                result = infer_spatial_relations([child, parent],
                    receptacle_capabilities={'shelf': allowed})
                self.assertEqual(result.edges, ())

    def test_explicit_empty_capabilities_disable_all_parents(self):
        parent = box("counter", "countertop", [-1, -1, -.1], [1, 1, 0])
        child = box("cup", "cup", [-.05, -.05, 0], [.05, .05, .1])
        self.assertTrue(infer_spatial_relations([child, parent]).edges)
        self.assertEqual(infer_spatial_relations([child, parent], receptacle_capabilities={}).candidates, ())

    def test_fridge_can_allow_both_inside_and_on_top(self):
        fridge = box("fridge", "fridge", [0, 0, 0], [1, 1, 1])
        inside = box("inside", "cup", [.4, .4, .3], [.5, .5, .4])
        top = box("top", "cup", [.6, .6, 1], [.7, .7, 1.1])
        result = infer_spatial_relations([fridge, inside, top], receptacle_capabilities={"fridge": ("on", "in")})
        self.assertEqual(self.edge_for(result, "inside").relation, "in")
        self.assertEqual(self.edge_for(result, "top").relation, "on")

    def test_repository_yaml_loads_established_thresholds(self):
        config_path = (
            Path(__file__).resolve().parents[2]
            / "configs/scene_graph/spatial_relations.yaml"
        )

        config = load_spatial_relation_config(config_path)

        self.assertEqual(config.min_relation_confidence, 0.50)
        self.assertEqual(config.on_gap_sigma_above_m, 0.04)
        self.assertEqual(config.direct_parent_specificity_weight, 0.35)
        self.assertTrue(config.countertop_fallback_only)

    def edge_for(self, result, child_id):
        return next(edge for edge in result.edges if edge.child_id == child_id)

    def test_object_touching_countertop_is_on(self):
        countertop = box(
            "countertop_1", "countertop", [-1, -1, -0.1], [1, 1, 0]
        )
        cup = box("cup_1", "cup", [-0.05, -0.05, 0], [0.05, 0.05, 0.1])

        edge = self.edge_for(
            infer_spatial_relations([cup, countertop]), "cup_1"
        )

        self.assertEqual(edge.relation, "on")
        self.assertEqual(edge.parent_id, "countertop_1")

    def test_contained_object_is_in_refrigerator(self):
        refrigerator = box(
            "fridge_1", "compact refrigerator", [0, 0, 0], [1, 1, 1]
        )
        potato = box(
            "potato_1", "yellow potato", [0.4, 0.4, 0.3], [0.5, 0.5, 0.4]
        )

        edge = self.edge_for(
            infer_spatial_relations([potato, refrigerator]), "potato_1"
        )

        self.assertEqual(edge.relation, "in")
        self.assertEqual(edge.parent_id, "fridge_1")

    def test_bowl_is_immediate_parent_instead_of_countertop(self):
        countertop = box(
            "countertop", "countertop",
            [-0.260, -0.634, -0.005], [0.425, 1.120, 0.005],
        )
        bowl = box(
            "bowl", "green bowl",
            [0.054, 0.364, -0.015], [0.211, 0.553, 0.080],
        )
        onion = box(
            "onion", "purple onion",
            [0.072, 0.387, 0.015], [0.136, 0.464, 0.081],
        )

        edge = self.edge_for(
            infer_spatial_relations([onion, bowl, countertop]), "onion"
        )

        self.assertEqual(edge.relation, "in")
        self.assertEqual(edge.parent_id, "bowl")
        self.assertIn("countertop", edge.suppressed_ancestor_ids)

    def test_distant_pair_does_not_create_relation(self):
        first = box("first", "cup", [0, 0, 0], [0.1, 0.1, 0.1])
        second = box("second", "bowl", [2, 2, 0], [2.2, 2.2, 0.2])

        result = infer_spatial_relations([first, second])

        self.assertEqual(result.edges, ())
        self.assertEqual(result.candidates, ())

    def test_valid_intermediate_parent_overrides_stronger_ancestor(self):
        # Generic labels: no pot/stove or structural/movable class special case.
        support = box("support", "support", [-.1, -.1, -.1], [.4, .4, 0])
        container = box("container", "container", [0, 0, 0], [.3, .3, .2])
        child = box("child", "child", [-.06, .08, .01], [.14, .22, .1])
        result = infer_spatial_relations(
            [child, container, support],
            receptacle_capabilities={"support": ("on",), "container": ("in",)},
        )
        candidates = {c.parent_id: c for c in result.candidates if c.child_id == "child"}
        self.assertGreater(candidates["support"].score, candidates["container"].score)
        self.assertGreater(candidates["support"].direct_parent_score,
                           candidates["container"].direct_parent_score)
        edge = self.edge_for(result, "child")
        self.assertEqual(edge.parent_id, "container")
        self.assertIn("support", edge.suppressed_ancestor_ids)

    def test_intermediate_parent_keeps_overlap_score_and_chain_gates(self):
        support = box("support", "support", [-.1, -.1, -.1], [.4, .4, 0])
        container = box("container", "container", [0, 0, 0], [.3, .3, .2])
        capabilities = {"support": ("on",), "container": ("in",)}
        # A child centred outside the intermediate box or a weak intermediate
        # candidate keeps the score ranking.
        for left, config in (
            (-.16, SpatialRelationConfig()),
            (-.06, SpatialRelationConfig(min_relation_confidence=.60)),
        ):
            with self.subTest(left=left, config=config):
                child = box("child", "child", [left, .08, .01], [.14, .22, .1])
                edge = self.edge_for(infer_spatial_relations(
                    [child, container, support], config,
                    receptacle_capabilities=capabilities,
                ), "child")
                self.assertEqual(edge.parent_id, "support")
                self.assertNotIn("support", edge.suppressed_ancestor_ids)
        # Without a valid intermediate->ancestor edge, retain score ranking.
        child = box("child", "child", [-.06, .08, .01], [.14, .22, .1])
        def confidence(child_box, parent_box, config):
            scores, features = relation_confidences(child_box, parent_box, config)
            if child_box.object_id == "container" and parent_box.object_id == "support":
                scores = {"on": 0.0, "in": 0.0}
            return scores, features
        with patch("probabilistic_voxel_sg.scene_graph.spatial_relations.relation_confidences",
                   side_effect=confidence):
            edge = self.edge_for(infer_spatial_relations(
                [child, container, support], receptacle_capabilities=capabilities,
            ), "child")
        self.assertEqual(edge.parent_id, "support")

    def test_child_centred_inside_intermediate_ignores_low_coverage(self):
        # A mask spill shrinks footprint coverage, not the centre (T09_C05).
        support = box("support", "support", [-.1, -.1, -.1], [.4, .4, 0])
        container = box("container", "container", [0, 0, 0], [.3, .3, .2])
        child = box("child", "child", [-.06, .08, .01], [.14, .22, .1])
        config = SpatialRelationConfig(ancestor_suppression_min_xy_coverage=.75)
        edge = self.edge_for(infer_spatial_relations(
            [child, container, support], config,
            receptacle_capabilities={"support": ("on",), "container": ("in",)},
        ), "child")
        self.assertEqual(edge.parent_id, "container")
        self.assertIn("support", edge.suppressed_ancestor_ids)

    def test_relation_confidence_exposes_geometry_evidence(self):
        support = box("support", "shelf", [-1, -1, -0.1], [1, 1, 0])
        child = box("child", "cup", [-0.1, -0.1, 0], [0.1, 0.1, 0.2])

        confidence, features = relation_confidences(child, support)

        self.assertAlmostEqual(features.vertical_gap, 0.0)
        self.assertAlmostEqual(features.xy_coverage, 1.0)
        self.assertAlmostEqual(confidence["on"], 0.95)

    def test_cycle_resolution_removes_one_equal_strength_edge(self):
        first = box("a", "box", [0, 0, 0], [0.2, 0.2, 0.2])
        second = box("b", "box", [0, 0, 0], [0.2, 0.2, 0.2])

        result = infer_spatial_relations(
            [first, second],
            SpatialRelationConfig(countertop_fallback_only=False),
        )

        self.assertEqual(len(result.edges), 1)
        self.assertEqual(len(result.cycle_removed_edges), 1)
        self.assertNotEqual(result.edges[0].child_id, result.edges[0].parent_id)


if __name__ == "__main__":
    unittest.main()


def test_fridge_demo_height_rule_top_inside_and_other_parent():
    from dataclasses import replace
    cfg = SpatialRelationConfig(refrigerator_height_rule_label="compact refrigerator")
    fridge = box("fridge", "compact refrigerator", [.54, -.78, .84], [.97, -.44, 1.27])
    bowl = box("bowl", "bowl", [.76, -.70, 1.22], [.86, -.56, 1.28])
    scores, features = relation_confidences(bowl, fridge, cfg)
    assert scores["on"] > 0.5 and scores["in"] == 0
    assert features.refrigerator_height_rule == 1
    carrot = box("carrot", "carrot", [.68, -.70, 1.02], [.86, -.60, 1.12])
    scores, features = relation_confidences(carrot, fridge, cfg)
    assert scores["in"] > 0.5 and scores["on"] == 0
    assert features.refrigerator_height_rule == -1
    other = replace(fridge, label="shelf")
    assert relation_confidences(bowl, other, cfg) == relation_confidences(bowl, other)
    transition = box("transition", "cup", [.76, -.70, 1.18], [.86, -.56, 1.24])
    assert relation_confidences(transition, fridge, cfg)[1].refrigerator_height_rule == 0
    high = box("high", "cup", [.76, -.70, 1.60], [.86, -.56, 1.70])
    assert relation_confidences(high, fridge, cfg)[1].refrigerator_height_rule == 0


def test_tomato_above_bowl_selects_fridge_and_real_containment_selects_pot():
    cfg = SpatialRelationConfig(on_gap_sigma_penetration_m=.07,
                               refrigerator_height_rule_label="compact refrigerator")
    fridge = box("fridge", "compact refrigerator", [.54, -.78, .84], [.97, -.44, 1.27])
    bowl = box("bowl", "yellow bowl", [.66, -.66, 1.02], [.78, -.5, 1.18])
    tomato = box("tomato", "tomato", [.68, -.62, 1.22], [.78, -.5, 1.32])
    result = infer_spatial_relations([tomato, bowl, fridge], cfg,
        receptacle_capabilities={"yellow bowl": ("in",), "compact refrigerator": ("on", "in")})
    edges = [e for e in result.edges if e.child_id == "tomato"]
    assert len(edges) == 1 and edges[0].parent_id == "fridge" and edges[0].relation == "on"
    assert not any(c.child_id == "tomato" and c.parent_id == "bowl" for c in result.candidates)
    stove = box("stove", "stove", [0, 0, .8], [1, 1, .9])
    pot = box("pot", "pot", [.2, .2, .9], [.6, .6, 1.1])
    carrot = box("carrot", "carrot", [.3, .3, .93], [.5, .5, 1.06])
    result = infer_spatial_relations([stove, pot, carrot], cfg,
        receptacle_capabilities={"stove": ("on",), "pot": ("in",)})
    assert any(e.child_id == "carrot" and e.parent_id == "pot" and e.relation == "in"
               for e in result.edges)
    assert any(e.child_id == "pot" and e.parent_id == "stove" and e.relation == "on"
               for e in result.edges)
