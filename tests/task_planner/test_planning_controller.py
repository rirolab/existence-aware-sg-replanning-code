from unittest.mock import Mock

import pytest

from probabilistic_voxel_sg.task_planner import PlanMonitor, PlanValidationError, load_task_planning_config
from probabilistic_voxel_sg.task_planner.planning_controller import ControllerChoice
from test_plan_monitor import CONFIG_PATH, scene, deterministic_solver


def monitor_with(*tools, solver=None):
    choices = iter(tools)
    controller = Mock(side_effect=lambda review: ControllerChoice(next(choices), 'Test decision'))
    solver = solver or Mock(side_effect=deterministic_solver)
    monitor = PlanMonitor(load_task_planning_config(CONFIG_PATH), solver=solver, controller=controller)
    return monitor, controller, solver


def test_llm_initialization_calls_solver_and_valid_continue_keeps_plan():
    monitor, controller, solver = monitor_with('solve_pddl', 'continue_plan')
    original = scene()
    first = monitor.observe_verified(*original)
    assert first.kind == 'INITIAL_PLAN'
    assert controller.call_args.args[0].initializing
    assert solver.call_count == 1
    monitor.request_evaluation()
    kept = monitor.observe_verified(*original)
    assert kept.kind == 'KEEP'
    assert kept.actions == first.actions
    assert solver.call_count == 1
    assert not controller.call_args.args[0].initializing


def test_llm_cannot_continue_a_plan_that_references_a_removed_object():
    monitor, controller, solver = monitor_with('solve_pddl', 'continue_plan')
    monitor.observe_verified(*scene())
    movables, structures, edges = scene()
    deleted = movables[0]['object_id']
    movables = [m for m in movables if m['object_id'] != deleted]
    edges = [e for e in edges if e['child'] != deleted]
    monitor.request_evaluation()
    with pytest.raises(PlanValidationError):
        monitor.observe_verified(movables, structures, edges)
    assert solver.call_count == 1
    review = controller.call_args.args[0]
    assert 'remaining_plan_invalid' in review.replan_reasons
    assert review.validation_report.failure is not None
    assert review.problem.suspended_goals


def test_llm_can_solve_again_and_solver_output_is_always_validated():
    monitor, controller, solver = monitor_with('solve_pddl', 'solve_pddl')
    monitor.observe_verified(*scene())
    monitor.request_evaluation()
    second = monitor.observe_verified(*scene())
    assert second.kind == 'REPLAN'
    assert second.generation == 2
    assert solver.call_count == 2
    rejected, _, _ = monitor_with('solve_pddl', solver=Mock(return_value=()))
    result = rejected.observe_verified(*scene())
    assert result.kind == 'INITIAL_STATE_INVALID'
    assert rejected.actions == ()


def test_initial_continue_is_invalid():
    invalid, _, solver = monitor_with('continue_plan')
    with pytest.raises(PlanValidationError):
        invalid.observe_verified(*scene())
    solver.assert_not_called()


@pytest.mark.parametrize('tool,reason', [('execute', 'x'), ('wait_for_observation', 'x'), ('solve_pddl', ''), ('continue_plan', 'x'*501)])
def test_unknown_tools_and_invalid_reasons_are_rejected(tool, reason):
    with pytest.raises(ValueError):
        ControllerChoice(tool, reason)


def door_config():
    from probabilistic_voxel_sg.task_planner import GoalSpec, TaskPlanningConfig
    return TaskPlanningConfig(
        scene_id='door-regression', action_mode='move',
        receptacle_capabilities=(('fridge', frozenset({'in'})), ('pot', frozenset({'in'}))),
        goals=(GoalSpec('onion', 'in', 'pot'),), openable_receptacles=('fridge',),
    )


def door_scene(state):
    from test_problem_builder import movable, structure
    fridge = structure('fridge_1', 'fridge')
    fridge['attributes'] = {'door_state': state}
    return ([movable('onion_1', 'onion'), movable('pot_1', 'pot')], [fridge],
            [{'child': 'onion_1', 'relation': 'in', 'parent': 'fridge_1'}])


def door_solver(problem):
    from probabilistic_voxel_sg.task_planner import PlanAction
    actions = []
    if dict(problem.door_states)['fridge_1'] == 'closed':
        actions.append(PlanAction('open', 'fridge_1'))
    actions.append(PlanAction('move-in', 'onion_1', 'pot_1'))
    return tuple(actions)


def test_unknown_door_waits_upstream_but_confirmed_closed_door_replans_to_open():
    controller = Mock(return_value=ControllerChoice('solve_pddl', 'Repair the plan'))
    solver = Mock(side_effect=door_solver)
    monitor = PlanMonitor(door_config(), solver=solver, controller=controller)
    assert monitor.observe_verified(*door_scene('open')).kind == 'INITIAL_PLAN'
    monitor.request_evaluation('action_completed')
    for _ in range(3):
        assert monitor.observe(*door_scene('unknown')) is None
    assert '문 상태' in monitor.waiting_reason
    assert controller.call_count == 1
    assert monitor.evaluation_pending
    for _ in range(2):
        assert monitor.observe(*door_scene('closed')) is None
    decision = monitor.observe(*door_scene('closed'))
    assert decision.kind == 'REPLAN'
    assert decision.actions[0].action == 'open'
    assert decision.actions[1].action == 'move-in'
    assert controller.call_args.args[0].validation_report.failure.kind == 'source_closed'
    assert controller.call_count == solver.call_count == 2
