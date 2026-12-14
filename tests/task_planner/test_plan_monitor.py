import unittest
from dataclasses import replace
from pathlib import Path

from probabilistic_voxel_sg.task_planner import (
    PlanAction,
    PlanMonitor,
    load_task_planning_config,
)

from test_problem_builder import movable, structure


CONFIG_PATH = (
    Path(__file__).resolve().parents[2] / "configs/planning/task4.yaml"
)


def scene():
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
        {"child": object_id, "relation": "in", "parent": "shelf_1"}
        for object_id in ("bowl_1", "cup_1", "carrot_1", "potato_1")
    ] + [{"child": "basket_1", "relation": "on", "parent": "countertop_1"}]
    return movables, structures, edges


def deterministic_solver(problem):
    actions = []
    facts = set(problem.spatial_facts)
    for goal in problem.active_goals:
        if (goal.object_id, goal.relation, goal.target_id) in facts:
            continue
        actions.extend((
            PlanAction("pick-up", goal.object_id),
            PlanAction(f"place-{goal.relation}", goal.object_id, goal.target_id),
        ))
    return tuple(actions)


def confirm(monitor, movables, structures, edges):
    decision = None
    for _ in range(monitor.config.confirmation_frames):
        decision = monitor.observe(movables, structures, edges)
    return decision


class PlanMonitorTest(unittest.TestCase):
    def test_close_spatial_scores_use_winner_after_frame_confirmation(self):
        for edge in self.edges:
            edge["ambiguous"] = True
        self.assertIsNone(self.monitor.observe(self.movables, self.structures, self.edges))
        self.assertIsNone(self.monitor.observe(self.movables, self.structures, self.edges))
        decision = self.monitor.observe(self.movables, self.structures, self.edges)
        self.assertEqual(decision.kind, "INITIAL_PLAN")

    def setUp(self):
        self.config = load_task_planning_config(CONFIG_PATH)
        self.monitor = PlanMonitor(self.config, solver=deterministic_solver)
        self.movables, self.structures, self.edges = scene()

    def initialize(self):
        decision = confirm(
            self.monitor, self.movables, self.structures, self.edges
        )
        self.assertEqual(decision.kind, "INITIAL_PLAN")
        return decision

    def test_initial_plan_uses_configured_goal_order_and_waits_three_frames(self):
        self.assertIsNone(self.monitor.observe(
            self.movables, self.structures, self.edges
        ))
        self.assertIsNone(self.monitor.observe(
            self.movables, self.structures, self.edges
        ))

        decision = self.monitor.observe(
            self.movables, self.structures, self.edges
        )

        self.assertEqual(decision.kind, "INITIAL_PLAN")
        self.assertEqual([action.object_id for action in decision.actions[::2]], [
            "carrot_1", "potato_1", "bowl_1", "cup_1",
        ])
        self.assertEqual(decision.generation, 1)

    def test_unrequested_observations_do_not_monitor_during_action(self):
        self.initialize()
        moved_edges = [
            edge for edge in self.edges if edge["child"] != "carrot_1"
        ] + [{"child": "carrot_1", "relation": "in", "parent": "basket_1"}]

        for _ in range(5):
            self.assertIsNone(self.monitor.observe(
                self.movables, self.structures, moved_edges
            ))

        self.assertEqual(self.monitor.generation, 1)

    def test_non_goal_location_change_keeps_cached_plan_at_checkpoint(self):
        self.initialize()
        moved_edges = [
            edge for edge in self.edges if edge["child"] != "potato_1"
        ] + [{"child": "potato_1", "relation": "in", "parent": "bowl_1"}]
        self.monitor.request_evaluation()

        decision = confirm(
            self.monitor, self.movables, self.structures, moved_edges
        )

        self.assertEqual(decision.kind, "KEEP")
        self.assertEqual(decision.generation, 1)

    def test_one_frame_relation_wobble_does_not_complete_confirmation(self):
        self.initialize()
        moved_edges = [
            edge for edge in self.edges if edge["child"] != "potato_1"
        ] + [{"child": "potato_1", "relation": "in", "parent": "bowl_1"}]
        self.monitor.request_evaluation()

        self.assertIsNone(self.monitor.observe(
            self.movables, self.structures, moved_edges
        ))
        self.assertIsNone(self.monitor.observe(
            self.movables, self.structures, self.edges
        ))
        self.assertIsNone(self.monitor.observe(
            self.movables, self.structures, self.edges
        ))
        decision = self.monitor.observe(
            self.movables, self.structures, self.edges
        )

        self.assertEqual(decision.kind, "KEEP")

    def test_human_satisfied_goal_replans_without_redundant_pair(self):
        self.initialize()
        changed_edges = [
            edge for edge in self.edges if edge["child"] != "bowl_1"
        ] + [{"child": "bowl_1", "relation": "in", "parent": "sink_1"}]
        self.monitor.request_evaluation()

        decision = confirm(
            self.monitor, self.movables, self.structures, changed_edges
        )

        self.assertEqual(decision.kind, "REPLAN")
        self.assertNotIn("bowl_1", {action.object_id for action in decision.actions})
        self.assertEqual(len(decision.actions), 6)

    def test_deleted_goal_is_suspended_and_readded_new_id_is_restored(self):
        self.monitor.config = replace(self.monitor.config, goal_matching="class")
        self.initialize()
        without_potato = [
            item for item in self.movables if item["label"] != "yellow potato"
        ]
        self.monitor.request_evaluation()
        deleted = confirm(
            self.monitor, without_potato, self.structures, self.edges
        )
        self.assertEqual(deleted.kind, "REPLAN")
        self.assertEqual(deleted.problem.suspended_goals[0].reason, "missing_object")
        self.assertNotIn("potato_1", {
            action.object_id for action in deleted.actions
        })

        readded = without_potato + [movable("potato_9", "yellow potato")]
        self.monitor.request_evaluation()
        restored = confirm(self.monitor, readded, self.structures, self.edges)
        self.assertEqual(restored.kind, "REPLAN")
        self.assertIn("potato_9", {
            action.object_id for action in restored.actions
        })

    def test_deleted_target_suspends_every_goal_that_uses_it(self):
        self.initialize()
        without_basket = [
            item for item in self.movables if item["label"] != "rattan basket"
        ]
        self.monitor.request_evaluation()

        decision = confirm(
            self.monitor, without_basket, self.structures, self.edges
        )

        self.assertEqual(decision.kind, "REPLAN")
        suspended_labels = {
            item.goal.object_label for item in decision.problem.suspended_goals
        }
        self.assertEqual(suspended_labels, {"orange carrot", "yellow potato"})
        self.assertEqual(len(decision.actions), 4)

    def test_unrelated_added_object_keeps_plan(self):
        self.initialize()
        objects = self.movables + [movable("spoon_1", "spoon")]
        self.monitor.request_evaluation()

        decision = confirm(self.monitor, objects, self.structures, self.edges)

        self.assertEqual(decision.kind, "KEEP")
        self.assertEqual(decision.generation, 1)

    def held_edges(self):
        return [e for e in self.edges if e['child'] != 'carrot_1'] + [
            {'child': 'carrot_1', 'relation': 'held_by', 'parent': 'gripper'}]

    def test_completed_pick_uses_observed_holding_state(self):
        self.initialize()
        self.monitor.mark_action_succeeded()

        decision = confirm(
            self.monitor, self.movables, self.structures, self.held_edges()
        )

        self.assertEqual(decision.kind, "KEEP")
        self.assertEqual(decision.problem.held_object_id, "carrot_1")
        self.assertEqual(self.monitor.next_action.action, "place-in")

    def test_completed_place_uses_observed_relation(self):
        self.initialize()
        self.monitor.mark_action_succeeded()
        confirm(self.monitor, self.movables, self.structures, self.held_edges())
        self.monitor.mark_action_succeeded()

        placed = [e for e in self.edges if e['child'] != 'carrot_1'] + [
            {'child': 'carrot_1', 'relation': 'in', 'parent': 'basket_1'}]
        decision = confirm(self.monitor, self.movables, self.structures, placed)

        self.assertEqual(decision.kind, "KEEP")
        self.assertIn(
            ("carrot_1", "in", "basket_1"), decision.problem.spatial_facts
        )
        self.assertEqual(self.monitor.next_action.object_id, "potato_1")

    def test_success_report_without_actual_pick_replans_from_observation(self):
        self.initialize()
        self.monitor.mark_action_succeeded()
        decision = confirm(self.monitor, self.movables, self.structures, self.edges)
        self.assertEqual(decision.kind, 'REPLAN')
        self.assertIsNone(decision.problem.held_object_id)
        self.assertEqual(decision.actions[0], PlanAction('pick-up', 'carrot_1'))
        self.assertIn(('carrot_1', 'in', 'shelf_1'), decision.problem.spatial_facts)

    def test_wrong_place_replans_without_overwriting_graph(self):
        self.initialize()
        self.monitor.mark_action_succeeded()
        confirm(self.monitor, self.movables, self.structures, self.held_edges())
        self.monitor.mark_action_succeeded()
        decision = confirm(self.monitor, self.movables, self.structures, self.edges)
        self.assertEqual(decision.kind, 'REPLAN')
        self.assertEqual(decision.actions[0], PlanAction('pick-up', 'carrot_1'))
        self.assertIn(('carrot_1', 'in', 'shelf_1'), decision.problem.spatial_facts)
        self.assertNotIn(('carrot_1', 'in', 'basket_1'), decision.problem.spatial_facts)

    def test_missing_or_conflicting_relation_waits_and_restarts_confirmation(self):
        self.initialize()
        self.monitor.mark_action_succeeded()
        held = self.held_edges()
        self.assertIsNone(self.monitor.observe(self.movables, self.structures, held))
        missing = [e for e in self.edges if e['child'] != 'carrot_1']
        for uncertain in (missing, self.edges + held[-1:],
                          missing + [{**held[-1], 'ambiguous': True}]):
            self.assertIsNone(confirm(self.monitor, self.movables, self.structures, uncertain))
            self.assertTrue(self.monitor.waiting_reason)
            self.assertTrue(self.monitor.evaluation_pending)
        for _ in range(self.config.confirmation_frames - 1):
            self.assertIsNone(self.monitor.observe(self.movables, self.structures, held))
        self.assertEqual(self.monitor.observe(self.movables, self.structures, held).kind, 'KEEP')
        self.assertIsNone(self.monitor.waiting_reason)

    def test_initial_state_with_satisfied_goal_skips_that_goal(self):
        changed_edges = [
            edge for edge in self.edges if edge["child"] != "bowl_1"
        ] + [{"child": "bowl_1", "relation": "in", "parent": "sink_1"}]

        decision = confirm(
            self.monitor, self.movables, self.structures, changed_edges
        )

        self.assertEqual(decision.kind, "INITIAL_PLAN")
        self.assertEqual(decision.generation, 1)
        self.assertNotIn("bowl_1", {action.object_id for action in decision.actions})
        self.assertTrue(decision.actions)

    def test_missing_goal_object_rejects_initial_state_unless_declared_absent(self):
        movables = [row for row in self.movables if row["object_id"] != "cup_1"]
        edges = [edge for edge in self.edges if edge["child"] != "cup_1"]

        rejected = self.monitor.observe_verified(movables, self.structures, edges)
        self.assertEqual(rejected.kind, "INITIAL_STATE_INVALID")
        self.assertIn("pink cup", rejected.reason)

        config = replace(self.config, initially_absent_objects=("pink cup",))
        accepted = PlanMonitor(config, solver=deterministic_solver).observe_verified(
            movables, self.structures, edges
        )
        self.assertEqual(accepted.kind, "INITIAL_PLAN")
        self.assertEqual(
            [item.goal.object_label for item in accepted.problem.suspended_goals],
            ["pink cup"],
        )
        self.assertNotIn("cup_1", {action.object_id for action in accepted.actions})

    def test_declared_absent_object_does_not_excuse_another_missing_object(self):
        movables = [row for row in self.movables if row["object_id"] not in {"cup_1", "carrot_1"}]
        edges = [edge for edge in self.edges if edge["child"] not in {"cup_1", "carrot_1"}]
        config = replace(self.config, initially_absent_objects=("pink cup",))

        decision = PlanMonitor(config, solver=deterministic_solver).observe_verified(
            movables, self.structures, edges
        )

        self.assertEqual(decision.kind, "INITIAL_STATE_INVALID")
        self.assertIn("orange carrot", decision.reason)
        self.assertNotIn("pink cup", decision.reason)

    def test_initially_absent_label_must_appear_in_a_goal(self):
        with self.assertRaisesRegex(ValueError, "not in any goal"):
            replace(self.config, initially_absent_objects=("pink cupp",))

    def test_operator_verified_observation_skips_frame_confirmation(self):
        decision = self.monitor.observe_verified(
            self.movables, self.structures, self.edges
        )

        self.assertEqual(decision.kind, "INITIAL_PLAN")
        self.assertFalse(self.monitor.evaluation_pending)


if __name__ == "__main__":
    unittest.main()
