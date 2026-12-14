import unittest
from pathlib import Path

from probabilistic_voxel_sg.task_planner import (
    PlanAction,
    PlanValidationError,
    build_pddl_problem,
    load_task_planning_config,
    object_id_to_pddl_symbol,
    parse_plan,
    render_action_sequence,
    validate_plan,
)

from test_problem_builder import movable, structure


CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs/planning/task4.yaml"
)


def task4_problem():
    config = load_task_planning_config(CONFIG_PATH)
    movables = [
        movable("bowl_1", "blue bowl"),
        movable("cup_1", "pink cup"),
        movable("carrot_1", "orange carrot"),
        movable("potato_1", "yellow potato"),
        movable("basket_1", "rattan basket"),
    ]
    structures = [
        structure("sink_1", "silver sink"),
        structure("shelf_1", "big wooden shelf"),
        structure("countertop_1", "countertop"),
    ]
    edges = [
        {"child": item[0], "relation": "in", "parent": "shelf_1"}
        for item in (
            ("bowl_1",), ("cup_1",), ("carrot_1",), ("potato_1",)
        )
    ] + [{"child": "basket_1", "relation": "on", "parent": "countertop_1"}]
    return build_pddl_problem(config, movables, structures, edges)


class FastDownwardTest(unittest.TestCase):
    def test_task2_open_pick_and_close_sequence_is_valid(self):
        config = load_task_planning_config(
            Path(__file__).resolve().parents[2] / "configs/planning/task2.yaml"
        )
        movables = [
            movable("pot_1", "big aluminum pot"),
            movable("bowl_1", "green bowl"),
            movable("potato_1", "yellow potato"),
            movable("tomato_1", "tomato with stem"),
            movable("onion_1", "purple onion"),
            movable("salt_1", "small glass salt shaker"),
        ]
        structures = [
            structure("fridge_1", "compact refrigerator") | {
                "attributes": {"door_state": "closed"}
            },
            structure("stove_1", "black tabletop gas stove"),
            structure("countertop_1", "countertop"),
            structure("shelf_1", "big wooden shelf"),
        ]
        edges = [
            {"child": object_id, "relation": "in", "parent": "fridge_1"}
            for object_id in ("potato_1", "tomato_1", "onion_1")
        ]
        problem = build_pddl_problem(config, movables, structures, edges)
        actions = tuple(
            PlanAction(action.action, action.object_id, action.reference_id)
            for action in problem.initial_plan
        )

        validate_plan(problem, actions)
        self.assertEqual(actions[2], PlanAction("open", "fridge_1"))
        self.assertEqual(actions[-1], PlanAction("close", "fridge_1"))

    def test_pick_inside_closed_fridge_requires_open(self):
        config = load_task_planning_config(
            Path(__file__).resolve().parents[2] / "configs/planning/task2.yaml"
        )
        problem = build_pddl_problem(
            config,
            [
                movable("pot_1", "big aluminum pot"),
                movable("bowl_1", "green bowl"),
                movable("potato_1", "yellow potato"),
                movable("tomato_1", "tomato with stem"),
                movable("onion_1", "purple onion"),
                movable("salt_1", "small glass salt shaker"),
            ],
            [
                structure("fridge_1", "compact refrigerator") | {
                    "attributes": {"door_state": "closed"}
                },
                structure("stove_1", "black tabletop gas stove"),
                structure("countertop_1", "countertop"),
                structure("shelf_1", "big wooden shelf"),
            ],
            [{"child": "potato_1", "relation": "in", "parent": "fridge_1"}],
        )

        with self.assertRaisesRegex(PlanValidationError, "source.*is not open"):
            validate_plan(problem, (PlanAction("pick-up", "potato_1"),))

    def test_parser_restores_generic_pick_and_relation_place_to_runtime_ids(self):
        bowl = object_id_to_pddl_symbol("bowl_1")
        shelf = object_id_to_pddl_symbol("shelf_1")
        sink = object_id_to_pddl_symbol("sink_1")
        actions = parse_plan(
            f"(pick-up {bowl})\n"
            f"(place-in {bowl} {sink})\n"
            "; cost = 2 (unit cost)\n"
        )

        self.assertEqual(actions, (
            PlanAction("pick-up", "bowl_1"),
            PlanAction("place-in", "bowl_1", "sink_1"),
        ))

    def test_valid_task4_sequence_satisfies_every_goal(self):
        problem = task4_problem()
        actions = []
        for object_id, target_id in (
            ("bowl_1", "sink_1"),
            ("cup_1", "sink_1"),
            ("carrot_1", "basket_1"),
            ("potato_1", "basket_1"),
        ):
            actions.extend((
                PlanAction("pick-up", object_id),
                PlanAction("place-in", object_id, target_id),
            ))

        validate_plan(problem, actions)

        rendered = render_action_sequence(problem, actions)
        self.assertIn("pick_up(blue bowl #bowl_1)", rendered)
        self.assertIn("place_in(yellow potato #potato_1", rendered)

    def test_generic_pick_accepts_object_without_a_spatial_parent(self):
        problem = task4_problem()
        parentless_problem = problem.__class__(
            **{
                **problem.__dict__,
                "spatial_facts": tuple(
                    fact for fact in problem.spatial_facts
                    if fact[0] != "bowl_1"
                ),
            }
        )

        with self.assertRaisesRegex(PlanValidationError, "final state"):
            validate_plan(parentless_problem, (PlanAction("pick-up", "bowl_1"),))

    def test_validator_rejects_place_disallowed_by_target_capability(self):
        problem = task4_problem()

        with self.assertRaisesRegex(PlanValidationError, "does not allow ON"):
            validate_plan(problem, (
                PlanAction("pick-up", "bowl_1"),
                PlanAction("place-on", "bowl_1", "sink_1"),
            ))

    def test_validator_rejects_incomplete_plan(self):
        problem = task4_problem()

        with self.assertRaisesRegex(PlanValidationError, "goal not satisfied"):
            validate_plan(problem, ())

    def test_validator_reports_first_blocking_condition(self):
        problem = task4_problem()

        with self.assertRaises(PlanValidationError) as caught:
            validate_plan(problem, (
                PlanAction("place-in", "bowl_1", "sink_1"),
            ))

        report = caught.exception.report
        self.assertIsNotNone(report)
        self.assertEqual(report.simulated_action_count, 0)
        self.assertEqual(report.goal_count, 4)
        self.assertIsNotNone(report.failure)
        self.assertEqual(report.failure.kind, "object_not_held")
        self.assertEqual(report.failure.step, 1)
        self.assertEqual(
            report.failure.action,
            PlanAction("place-in", "bowl_1", "sink_1"),
        )
        self.assertEqual(
            report.failure.expected,
            "bowl_1 held_by right gripper",
        )


if __name__ == "__main__":
    unittest.main()
