"""Goal-level class matching must not masquerade as instance verification."""
from dataclasses import replace

import pytest

from probabilistic_voxel_sg.task_planner import GoalSpec, PlanAction, PlanMonitor, TaskPlanningConfig


def make_monitor(mode):
    config = TaskPlanningConfig(
        scene_id="matching", goal_matching=mode, action_mode="move",
        receptacle_capabilities=(("pot", frozenset({"in"})), ("table", frozenset({"on"}))),
        goals=(GoalSpec("onion", "in", "pot"),),
    )
    structures = [{"object_id": name, "label": name, "existence_probability": 1.}
                  for name in ("pot", "table")]

    def solver(problem):
        facts = set(problem.spatial_facts)
        return tuple(PlanAction("move-in", goal.object_id, goal.target_id)
                     for goal in problem.active_goals
                     if (goal.object_id, "in", goal.target_id) not in facts)

    monitor = PlanMonitor(config, solver=solver)
    monitor.observe_verified([obj("onion1")], structures, [edge("onion1", "table", "on")])
    return monitor, structures


def obj(object_id):
    return {"object_id": object_id, "label": "onion", "existence_probability": 1.}


def edge(child, parent="pot", relation="in"):
    return {"child": child, "parent": parent, "relation": relation}


def test_class_goal_can_be_satisfied_by_unique_new_id_with_separate_audit():
    monitor, structures = make_monitor("class")
    monitor.mark_action_succeeded()
    decision = monitor.observe_verified([obj("onion2")], structures, [edge("onion2")])
    assert not decision.actions
    assert not decision.problem.suspended_goals
    assert decision.completed_action_source == "class_goal"
    assert decision.completed_action_observed is None
    assert "identity unverified" in decision.details[-1]


def test_instance_goal_remains_bound_even_after_missing_checkpoint():
    monitor, structures = make_monitor("instance")
    monitor.mark_action_succeeded()
    decision = monitor.observe_verified([], structures, [])
    assert decision.problem.suspended_goals[0].reason == "missing_object"
    monitor.request_evaluation()
    decision = monitor.observe_verified([obj("onion2")], structures, [edge("onion2")])
    assert decision.problem.suspended_goals[0].reason == "missing_object"


def test_duplicate_class_does_not_auto_verify_even_if_original_has_goal_relation():
    monitor, structures = make_monitor("class")
    monitor.mark_action_succeeded()
    decision = monitor.observe_verified([obj("onion1"), obj("onion2")], structures,
                                        [edge("onion1"), edge("onion2")])
    assert decision.problem.suspended_goals[0].reason == "ambiguous_object"
    assert decision.completed_action_observed is None
    assert decision.completed_action_source == "ambiguous_class"


def test_class_replans_to_unique_new_instance_when_goal_unsatisfied():
    monitor, structures = make_monitor("class")
    monitor.request_evaluation()
    decision = monitor.observe_verified([obj("onion2")], structures,
                                        [edge("onion2", "table", "on")])
    assert decision.actions == (PlanAction("move-in", "onion2", "pot"),)


def test_invalid_matching_mode_rejected():
    monitor, _ = make_monitor("instance")
    with pytest.raises(ValueError, match="goal_matching"):
        replace(monitor.config, goal_matching="typo")


@pytest.mark.parametrize('mode,restored', [('class', 'onion2'), ('instance', 'onion1')])
def test_suspended_goal_returns_when_allowed_identity_reappears(mode, restored):
    monitor, structures = make_monitor(mode)
    monitor.request_evaluation()
    missing = monitor.observe_verified([], structures, [])
    assert missing.problem.suspended_goals
    monitor.request_evaluation()
    returned = monitor.observe_verified([obj(restored)], structures,
                                        [edge(restored, 'table', 'on')])
    assert not returned.problem.suspended_goals
    assert returned.actions == (PlanAction('move-in', restored, 'pot'),)


def test_confirmed_removal_is_failure_not_unknown_observation():
    monitor, structures = make_monitor('instance')
    monitor.mark_action_succeeded()
    removed = obj('onion1') | {'scene_graph_active': False, 'geometry_lifecycle': 'retired'}
    decision = monitor.observe_verified([removed], structures, [])
    assert decision.completed_action_observed is False
    assert decision.completed_action_source == 'object_removed'
