from pathlib import Path
from copy import deepcopy

import pytest

from probabilistic_voxel_sg.task_planner import PlanAction, PlanMonitor, load_task_planning_config
from test_problem_builder import movable, structure
from test_plan_monitor import deterministic_solver


def setup_opening():
    config = load_task_planning_config(
        Path(__file__).resolve().parents[2] / 'configs/planning/task2.yaml'
    )
    calls = []

    def solver(problem):
        calls.append(problem)
        opening = (
            (PlanAction('open', 'fridge'),)
            if dict(problem.door_states).get('fridge') == 'closed' else ()
        )
        return (*opening, *deterministic_solver(problem), PlanAction('close', 'fridge'))

    monitor = PlanMonitor(config, solver=solver)
    objects = [movable('pot', 'big aluminum pot'), movable('bowl', 'green bowl'),
               movable('salt', 'small glass salt shaker')]
    structures = [structure('fridge', 'compact refrigerator'),
                  structure('stove', 'black tabletop gas stove'),
                  structure('counter', 'countertop'), structure('shelf', 'big wooden shelf')]
    structures[0]['attributes'] = {'door_state': 'closed'}
    edges = []
    assert monitor.observe_verified(objects, structures, edges).kind == 'INITIAL_PLAN'
    monitor.mark_action_succeeded()  # pick pot
    edges.append({'child': 'pot', 'relation': 'held_by', 'parent': 'gripper'})
    assert monitor.observe_verified(objects, structures, edges).kind == 'KEEP'
    monitor.mark_action_succeeded()  # place pot
    edges.clear()
    edges.append({'child': 'pot', 'relation': 'on', 'parent': 'stove'})
    assert monitor.observe_verified(objects, structures, edges).kind == 'KEEP'
    monitor.mark_action_succeeded()  # open fridge
    structures[0]['attributes'] = {'door_state': 'open'}
    return monitor, objects, structures, edges, calls


def reveal(objects, edges):
    for object_id, label in [('potato', 'yellow potato'), ('tomato', 'tomato with stem'),
                             ('onion', 'purple onion')]:
        objects.append(movable(object_id, label))
        edges.append({'child': object_id, 'relation': 'in', 'parent': 'fridge'})


def test_revealing_contents_preserves_initial_order_without_solver():
    monitor, objects, structures, edges, calls = setup_opening()
    reveal(objects, edges)
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'KEEP'
    assert decision.generation == 1
    assert calls == []
    assert [a.object_id for a in decision.actions if a.is_pick] == [
        'potato', 'tomato', 'onion', 'bowl', 'salt'
    ]
    assert len(decision.details) == 3
    assert not any('assumed_' in a.object_id for a in decision.actions)
    monitor.request_evaluation()
    assert monitor.observe_verified(objects, structures, edges).details == ()


def test_real_goal_change_still_replans_after_binding():
    monitor, objects, structures, edges, calls = setup_opening()
    reveal(objects, edges)
    next(e for e in edges if e['child'] == 'potato')['parent'] = 'pot'
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'REPLAN'
    assert 'goal_satisfied_before_execution' in decision.reason
    assert 'active_goals_changed' not in decision.reason
    assert len(calls) == 1
    assert not any(a.object_id == 'potato' for a in decision.actions)


def test_binding_does_not_hide_a_real_closed_fridge_precondition():
    monitor, objects, structures, edges, calls = setup_opening()
    reveal(objects, edges)
    structures[0]['attributes'] = {'door_state': 'closed'}
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'REPLAN'
    assert decision.reason == 'remaining_plan_invalid'
    assert any("source 'fridge' is not open" in detail for detail in decision.details)
    assert monitor.next_action == PlanAction('open', 'fridge')
    assert len(calls) == 1


def test_held_placeholder_binds_and_later_deletion_does_not_restore_prior():
    monitor, objects, structures, edges, calls = setup_opening()
    assert monitor.observe_verified(objects, structures, edges).kind == 'KEEP'
    monitor.mark_action_succeeded()  # successful pick of assumed potato
    reveal(objects, edges)
    next(e for e in edges if e['child'] == 'potato').update(relation='held_by', parent='gripper')
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'KEEP'
    assert decision.problem.held_object_id == 'potato'
    assert monitor.next_action == PlanAction('place-in', 'potato', 'pot')
    monitor.mark_action_succeeded()
    next(e for e in edges if e['child'] == 'potato').update(relation='in', parent='pot')
    assert monitor.observe_verified(objects, structures, edges).kind == 'KEEP'
    objects[:] = [o for o in objects if o['object_id'] != 'potato']
    monitor.request_evaluation()
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'REPLAN'
    assert not decision.problem.placeholder_object_ids
    assert any(g.goal.object_label == 'yellow potato' and g.reason == 'missing_object'
               for g in decision.problem.suspended_goals)
    objects.append(movable('potato', 'yellow potato'))
    next(e for e in edges if e['child'] == 'potato')['parent'] = 'fridge'
    monitor.request_evaluation()
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'REPLAN'
    assert any(a.object_id == 'potato' for a in decision.actions)
    assert not decision.problem.placeholder_object_ids


def test_ambiguous_real_instances_are_not_bound():
    monitor, objects, structures, edges, calls = setup_opening()
    reveal(objects, edges)
    objects.append(movable('potato2', 'yellow potato'))
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'REPLAN'
    assert 'assumed_yellow_potato_1' not in monitor._resolved_placeholders
    assert any(g.reason == 'ambiguous_object' for g in decision.problem.suspended_goals)


def test_stable_observation_does_not_commit_a_transient_identity():
    monitor, objects, structures, edges, calls = setup_opening()
    reveal(objects, edges)
    for _ in range(monitor.config.confirmation_frames - 1):
        assert monitor.observe(objects, structures, edges) is None
    assert monitor.next_action.object_id == 'assumed_yellow_potato_1'
    next(o for o in objects if o['object_id'] == 'potato')['object_id'] = 'potato_new'
    next(e for e in edges if e['child'] == 'potato')['child'] = 'potato_new'
    for _ in range(monitor.config.confirmation_frames - 1):
        assert monitor.observe(objects, structures, edges) is None
    decision = monitor.observe(objects, structures, edges)
    assert decision.kind == 'KEEP'
    assert monitor.next_action.object_id == 'potato_new'
    assert calls == []


def test_potato_seen_only_between_checkpoints_is_suspended_when_gone():
    monitor, objects, structures, edges, calls = setup_opening()
    assert monitor.observe_verified(objects, structures, edges).kind == 'KEEP'
    seen = [*objects, movable('potato', 'yellow potato')]
    original = deepcopy(seen)
    actions, problem = monitor.actions, monitor._problem
    monitor.note_observation(seen, structures)
    assert seen == original
    assert monitor.actions == actions and monitor._problem is problem
    assert not monitor.evaluation_pending
    assert monitor.generation == 1 and calls == []
    assert monitor._resolved_placeholders['assumed_yellow_potato_1'] == 'potato'
    # T08_C04: the person removes the potato before the next checkpoint.
    monitor.request_evaluation()
    decision = monitor.observe_verified(objects, structures, edges, snapshot=True)
    assert decision.kind == 'REPLAN'
    assert 'assumed_yellow_potato_1' not in decision.problem.placeholder_object_ids
    assert all(a.object_id not in {'potato', 'assumed_yellow_potato_1'} for a in decision.actions)
    assert any(g.goal.object_label == 'yellow potato' and g.reason == 'missing_object'
               for g in decision.problem.suspended_goals)


@pytest.mark.parametrize('potatoes', [[], [movable('p1', 'yellow potato'), movable('p2', 'yellow potato')]])
def test_never_seen_or_ambiguous_intermediate_inventory_keeps_hidden_prior(potatoes):
    monitor, objects, structures, edges, calls = setup_opening()
    monitor.note_observation([*objects, *potatoes], structures)
    assert 'assumed_yellow_potato_1' not in monitor._resolved_placeholders
    decision = monitor.observe_verified(objects, structures, edges)
    assert decision.kind == 'KEEP'
    assert monitor.next_action.object_id == 'assumed_yellow_potato_1'
    assert calls == []


def test_note_observation_uses_checkpoint_activity_rule_and_never_rebinds():
    monitor, objects, structures, edges, calls = setup_opening()
    monitor._active_probability_threshold = .9
    for fields in ({'existence_probability': .8}, {'scene_graph_active': False},
                   {'scene_graph_active': True, 'geometry_lifecycle': 'retired'}):
        monitor.note_observation([movable('inactive', 'yellow potato') | fields])
        assert 'assumed_yellow_potato_1' not in monitor._resolved_placeholders
    monitor.note_observation([], [structure('structure', 'yellow potato')])
    assert 'assumed_yellow_potato_1' not in monitor._resolved_placeholders
    monitor.note_observation([movable('first', 'yellow potato') | {'scene_graph_active': True,
                                                                'existence_probability': .01}])
    monitor.note_observation([movable('second', 'yellow potato')])
    assert monitor._resolved_placeholders['assumed_yellow_potato_1'] == 'first'
