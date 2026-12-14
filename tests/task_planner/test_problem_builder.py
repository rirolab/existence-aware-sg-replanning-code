import unittest
from pathlib import Path

from probabilistic_voxel_sg.task_planner import (
    GoalSpec,
    TaskPlanningConfig,
    build_pddl_problem,
    canonical_initial_plan,
    load_task_planning_config,
    object_id_to_pddl_symbol,
    pddl_symbol_to_object_id,
)


CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs/planning/task4.yaml"
)
TASK2_CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs/planning/task2.yaml"
)


def movable(object_id, label, probability=0.99):
    return {
        "object_id": object_id,
        "label": label,
        "existence_probability": probability,
    }


def structure(object_id, label):
    return {
        "object_id": object_id,
        "label": label,
        "role": "structural",
        "fixed_identity": True,
    }


class ProblemBuilderTest(unittest.TestCase):
    def test_conflicting_parents_still_block_even_without_margin_wait(self):
        from probabilistic_voxel_sg.task_planner.problem_builder import ObservationUnavailable
        self.edges.append({"child": "bowl_1", "relation": "on", "parent": "countertop_1"})
        with self.assertRaisesRegex(ObservationUnavailable, "multiple ON/IN"):
            build_pddl_problem(self.config, self.movables, self.structures, self.edges)

    def setUp(self):
        self.config = load_task_planning_config(CONFIG_PATH)
        self.movables = [
            movable("bowl_1", "blue bowl"),
            movable("cup_1", "pink cup"),
            movable("carrot_1", "orange carrot"),
            movable("potato_1", "yellow potato"),
            movable("basket_1", "rattan basket"),
        ]
        self.structures = [
            structure("sink_1", "silver sink"),
            structure("shelf_1", "big wooden shelf"),
            structure("countertop_1", "countertop"),
        ]
        self.edges = [
            {"child": "bowl_1", "relation": "in", "parent": "shelf_1"},
            {"child": "cup_1", "relation": "in", "parent": "shelf_1"},
            {"child": "carrot_1", "relation": "in", "parent": "shelf_1"},
            {"child": "potato_1", "relation": "in", "parent": "shelf_1"},
            {"child": "basket_1", "relation": "on", "parent": "countertop_1"},
        ]

    def test_task4_scene_graph_builds_four_active_goals(self):
        result = build_pddl_problem(
            self.config, self.movables, self.structures, self.edges
        )

        self.assertEqual(len(result.active_goals), 4)
        self.assertEqual(result.suspended_goals, ())
        bowl = object_id_to_pddl_symbol("bowl_1")
        sink = object_id_to_pddl_symbol("sink_1")
        basket = object_id_to_pddl_symbol("basket_1")
        self.assertIn(f"(in {bowl} {sink})", result.pddl)
        self.assertIn(f"(movable {basket})", result.pddl)
        self.assertIn(f"(can-place-in {basket})", result.pddl)

    def test_low_existence_object_suspends_goal_without_erasing_master_goal(self):
        self.movables[3] = movable("potato_1", "yellow potato", 0.2)

        result = build_pddl_problem(
            self.config, self.movables, self.structures, self.edges
        )

        self.assertEqual(len(result.active_goals), 3)
        self.assertEqual(len(result.suspended_goals), 1)
        self.assertEqual(result.suspended_goals[0].reason, "missing_object")
        self.assertEqual(
            result.suspended_goals[0].goal.object_label, "yellow potato"
        )
        self.assertNotIn(object_id_to_pddl_symbol("potato_1"), result.pddl)

    def test_readded_label_with_new_id_reactivates_suspended_goal(self):
        self.movables[3] = movable("potato_9", "yellow potato")

        result = build_pddl_problem(
            self.config, self.movables, self.structures, self.edges
        )

        potato_goal = next(
            goal for goal in result.active_goals
            if goal.object_label == "yellow potato"
        )
        self.assertEqual(potato_goal.object_id, "potato_9")
        self.assertEqual(result.suspended_goals, ())

    def test_ambiguous_label_suspends_goal_instead_of_guessing_instance(self):
        self.movables.append(movable("potato_2", "yellow potato"))

        result = build_pddl_problem(
            self.config, self.movables, self.structures, self.edges
        )

        suspended = next(
            item for item in result.suspended_goals
            if item.goal.object_label == "yellow potato"
        )
        self.assertEqual(suspended.reason, "ambiguous_object")

    def test_held_object_uses_plan_state_and_suppresses_stale_scene_edge(self):
        result = build_pddl_problem(
            self.config, self.movables, self.structures, self.edges,
            held_object_id="potato_1",
        )

        potato = object_id_to_pddl_symbol("potato_1")
        shelf = object_id_to_pddl_symbol("shelf_1")
        self.assertIn(f"(holding {potato})", result.pddl)
        self.assertEqual(result.pddl.count("(hand-empty)"), 1)
        self.assertNotIn(f"(in {potato} {shelf})", result.pddl)

    def test_movable_receptacle_has_both_orthogonal_facts(self):
        config = TaskPlanningConfig(
            scene_id="tray-task",
            receptacle_capabilities=(("white tray", frozenset({"on"})),),
            goals=(GoalSpec("pink cup", "on", "white tray"),),
        )
        result = build_pddl_problem(
            config,
            [movable("tray_1", "white tray"), movable("cup_1", "pink cup")],
            [],
            [{"child": "cup_1", "relation": "on", "parent": "tray_1"}],
        )

        tray = object_id_to_pddl_symbol("tray_1")
        self.assertIn(f"(movable {tray})", result.pddl)
        self.assertIn(f"(can-place-on {tray})", result.pddl)

    def test_object_symbol_round_trip_preserves_runtime_id(self):
        object_id = "yellow_potato_0001"
        self.assertEqual(
            pddl_symbol_to_object_id(object_id_to_pddl_symbol(object_id)),
            object_id,
        )

    def test_task2_hidden_inventory_grounds_closed_fridge_initial_plan(self):
        config = load_task_planning_config(TASK2_CONFIG_PATH)
        movables = [
            movable("pot_1", "big aluminum pot"),
            movable("bowl_1", "green bowl"),
            movable("salt_1", "small glass salt shaker"),
        ]
        structures = [
            structure("fridge_1", "compact refrigerator"),
            structure("stove_1", "black tabletop gas stove"),
            structure("countertop_1", "countertop"),
            structure("shelf_1", "big wooden shelf"),
        ]
        structures[0]["attributes"] = {"door_state": "closed"}

        result = build_pddl_problem(config, movables, structures, [])

        self.assertEqual(
            result.placeholder_object_ids,
            frozenset({
                "assumed_yellow_potato_1",
                "assumed_tomato_1",
                "assumed_purple_onion_1",
            }),
        )
        self.assertEqual(result.suspended_goals, ())
        self.assertEqual(len(result.initial_plan), 14)
        self.assertEqual(len(canonical_initial_plan(result)), 14)
        self.assertIn(
            ("assumed_yellow_potato_1", "in", "fridge_1"),
            result.spatial_facts,
        )

    def test_real_active_object_replaces_same_label_hidden_inventory(self):
        config = load_task_planning_config(TASK2_CONFIG_PATH)
        movables = [
            movable("pot_1", "big aluminum pot"),
            movable("bowl_1", "green bowl"),
            movable("salt_1", "small glass salt shaker"),
            movable("potato_real_1", "yellow potato"),
        ]
        structures = [
            structure("fridge_1", "compact refrigerator"),
            structure("stove_1", "black tabletop gas stove"),
            structure("countertop_1", "countertop"),
            structure("shelf_1", "big wooden shelf"),
        ]
        structures[0]["attributes"] = {"door_state": "open"}
        edges = [{
            "child": "potato_real_1", "relation": "in", "parent": "fridge_1"
        }]

        result = build_pddl_problem(config, movables, structures, edges)

        self.assertNotIn("assumed_yellow_potato_1", dict(result.objects))
        self.assertNotIn(
            "assumed_yellow_potato_1", result.placeholder_object_ids
        )
        potato_goal = next(
            goal for goal in result.active_goals
            if goal.object_label == "yellow potato"
        )
        self.assertEqual(potato_goal.object_id, "potato_real_1")
        self.assertEqual(result.initial_plan[3].object_id, "potato_real_1")


if __name__ == "__main__":
    unittest.main()
