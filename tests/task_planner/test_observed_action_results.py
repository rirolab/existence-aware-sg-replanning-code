"""Reported execution success is not an observed physical effect."""
from copy import deepcopy

import pytest

from probabilistic_voxel_sg.task_planner import (
    GoalSpec, PlanAction, PlanMonitor, TaskPlanningConfig, build_pddl_problem,
)
from probabilistic_voxel_sg.task_planner.problem_builder import ObservationUnavailable


def fixture():
    config = TaskPlanningConfig(
        scene_id='observed-results', confirmation_frames=2,
        receptacle_capabilities=(('pot', frozenset({'in'})), ('table', frozenset({'on'}))),
        goals=(GoalSpec('potato', 'in', 'pot'),),
    )
    objects = [{'object_id': name, 'label': name, 'existence_probability': 1.0}
               for name in ('potato', 'pot', 'table')]

    def solver(problem):
        if ('potato', 'in', 'pot') in problem.spatial_facts:
            return ()
        pick = () if problem.held_object_id == 'potato' else (PlanAction('pick-up', 'potato'),)
        return (*pick, PlanAction('place-in', 'potato', 'pot'))

    monitor = PlanMonitor(config, solver=solver)
    monitor.observe_verified(objects, [], edge('on', 'table'))
    return config, objects, monitor


def edge(relation, parent):
    return [{'child': 'potato', 'relation': relation, 'parent': parent}]


@pytest.mark.parametrize('relation,parent,kind,expected', [
    ('on', 'table', 'REPLAN', 'pick-up'),
    ('held_by', 'gripper', 'REPLAN', 'place-in'),
    ('in', 'pot', 'KEEP', None),
])
def test_last_place_requires_observed_goal_even_when_no_actions_remain(relation, parent, kind, expected):
    _, objects, monitor = fixture()
    monitor.mark_action_succeeded()
    assert monitor.observe_verified(objects, [], edge('held_by', 'gripper')).kind == 'KEEP'
    monitor.mark_action_succeeded()
    observations = edge(relation, parent)
    original = deepcopy(observations)
    decision = monitor.observe_verified(objects, [], observations)
    assert observations == original
    assert decision.kind == kind
    assert decision.completed_action_observed is (expected is None)
    assert (decision.actions[0].action if decision.actions else None) == expected
    assert monitor.waiting_reason is None


def test_missing_relation_after_last_place_waits_even_with_empty_remaining_plan():
    _, objects, monitor = fixture()
    monitor.mark_action_succeeded()
    monitor.observe_verified(objects, [], edge('held_by', 'gripper'))
    monitor.mark_action_succeeded()
    assert monitor.actions == ()
    for _ in range(5):
        assert monitor.observe(objects, [], []) is None
    assert monitor.evaluation_pending
    assert 'held_by' in monitor.waiting_reason


@pytest.mark.parametrize('place_relation,place_parent,expected', [
    ('in', 'pot', 'KEEP'), ('on', 'table', 'REPLAN'),
])
def test_explicit_gt_pick_is_local_and_never_supplies_place_result(place_relation, place_parent, expected):
    _, objects, monitor = fixture()
    original = edge('on', 'table')
    monitor.mark_action_succeeded(gt_held_by=True)
    assert monitor.observe(objects, [], original) is None
    decision = monitor.observe(objects, [], original)
    assert decision.kind == 'KEEP'
    assert decision.problem.held_object_id == 'potato'
    assert decision.completed_action_observed is None
    assert decision.completed_action_source == 'operator_gt'
    assert original == edge('on', 'table')
    monitor.mark_action_succeeded()
    assert monitor.observe_verified(objects, [], []) is None
    decision = monitor.observe_verified(objects, [], edge(place_relation, place_parent))
    assert decision.kind == expected
    assert decision.problem.held_object_id is None
    assert decision.completed_action_source == 'observation'


def test_gt_cannot_resurrect_missing_target_or_hide_another_held_object():
    _, objects, monitor = fixture()
    monitor.mark_action_succeeded(gt_held_by=True)
    assert monitor.observe_verified(objects[1:], [], []) is None
    assert monitor.observe_verified(objects, [], [{'child': 'pot', 'relation': 'held_by', 'parent': 'gripper'}]) is None
    assert monitor.evaluation_pending


def test_gt_rejects_non_boolean_and_non_pick_before_retiring_action():
    _, objects, monitor = fixture()
    for value in ('false', 1, None):
        with pytest.raises(ValueError):
            monitor.mark_action_succeeded(gt_held_by=value)
        assert monitor.next_action.is_pick
    monitor.mark_action_succeeded(gt_held_by=True)
    monitor.observe_verified(objects, [], [])
    with pytest.raises(ValueError):
        monitor.mark_action_succeeded(gt_held_by=True)
    assert monitor.next_action.action == 'place-in'


@pytest.mark.parametrize('edges', [
    edge('held_by', 'gripper') + [{'child': 'pot', 'relation': 'held_by', 'parent': 'gripper'}],
    edge('held_by', 'left') + edge('held_by', 'right'),
    edge('held_by', 'gripper') + edge('on', 'table'),
    edge('held_by', ''),
    [{'child': 'missing', 'relation': 'held_by', 'parent': 'gripper'}],
])
def test_inconsistent_holding_never_becomes_a_planning_fact(edges):
    config, objects, _ = fixture()
    with pytest.raises(ObservationUnavailable):
        build_pddl_problem(config, objects, [], edges)


def test_unknown_door_after_report_does_not_inherit_success():
    config = TaskPlanningConfig(
        scene_id='door-result', confirmation_frames=2,
        receptacle_capabilities=(('fridge', frozenset({'in'})), ('pot', frozenset({'in'}))),
        openable_receptacles=('fridge',), goals=(GoalSpec('potato', 'in', 'pot'),),
    )
    # Explicit first action needed for the closed-fridge initial state.
    from dataclasses import replace
    from probabilistic_voxel_sg.task_planner.model import InitialActionSpec
    config = replace(config, initial_plan=(
        InitialActionSpec('open', 'fridge'), InitialActionSpec('pick-up', 'potato'),
        InitialActionSpec('place-in', 'potato', 'pot'),
    ))
    objects = [{'object_id': name, 'label': name, 'existence_probability': 1.0}
               for name in ('potato', 'pot')]
    fridge = {'object_id': 'fridge', 'label': 'fridge', 'attributes': {'door_state': 'closed'}}
    calls = []
    def solver(problem):
        calls.append(problem)
        return (PlanAction('open', 'fridge'), PlanAction('pick-up', 'potato'),
                PlanAction('place-in', 'potato', 'pot'))
    monitor = PlanMonitor(config, solver=solver)
    assert monitor.observe_verified(objects, [fridge], edge('in', 'fridge')).kind == 'INITIAL_PLAN'
    monitor.mark_action_succeeded()
    fridge['attributes']['door_state'] = 'unknown'
    assert monitor.observe_verified(objects, [fridge], edge('in', 'fridge')) is None
    assert calls == []
    fridge['attributes']['door_state'] = 'closed'
    decision = monitor.observe_verified(objects, [fridge], edge('in', 'fridge'))
    assert decision.kind == 'REPLAN'
    assert decision.actions[0].action == 'open'
