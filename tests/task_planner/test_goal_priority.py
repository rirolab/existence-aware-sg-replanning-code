"""Goal order is a solver constraint, not a post-hoc action sort."""
from dataclasses import replace

import pytest

from probabilistic_voxel_sg.task_planner import (
    GoalSpec, StateGoalSpec, TaskPlanningConfig, PlanAction, PlanMonitor,
    build_pddl_problem, validate_plan, PlanValidationError,
)
from probabilistic_voxel_sg.task_planner.fast_downward import (
    find_fast_downward, run_fast_downward, FastDownwardError,
)
from test_problem_builder import movable, structure
from probabilistic_voxel_sg.task_planner.model import HiddenObjectSpec


def config():
    return TaskPlanningConfig(
        scene_id="priority", goal_order="listed", confirmation_frames=1,
        receptacle_capabilities=(("pot", frozenset({"in"})), ("fridge", frozenset({"in"}))),
        goals=(GoalSpec("apple", "in", "pot"), GoalSpec("banana", "in", "pot")),
        openable_receptacles=("fridge",), state_goals=(StateGoalSpec("fridge", "closed"),),
    )


def scene(*, satisfied=(), held=None, missing=()):
    objects=[movable(i, label) for i,label in [("a","apple"),("b","banana")] if i not in missing]
    structures=[structure("pot","pot"), structure("fridge","fridge") | {"attributes":{"door_state":"closed"}}]
    edges=[{"child":o["object_id"],"parent":"pot" if o["object_id"] in satisfied else "fridge","relation":"in"}
           for o in objects if o["object_id"] != held]
    if held:
        structures.append(structure("gripper","gripper"))
        edges.append({"child":held,"parent":"gripper","relation":"held_by"})
    return objects,structures,edges


@pytest.fixture
def solve():
    try:
        driver=find_fast_downward()
    except FastDownwardError as error:
        pytest.skip(str(error))
    return lambda problem: run_fast_downward(problem,fast_downward_path=driver,timeout_seconds=20).actions


@pytest.mark.parametrize("reverse", [False,True])
def test_real_solver_respects_priority_and_door_preconditions(solve,reverse):
    cfg=config()
    if reverse: cfg=replace(cfg,goals=cfg.goals[::-1])
    problem=build_pddl_problem(cfg,*scene())
    actions=solve(problem)
    assert [a.object_id for a in actions if a.is_pick] == (["b","a"] if reverse else ["a","b"])
    assert actions[0] == PlanAction("open","fridge")
    assert actions[-1] == PlanAction("close","fridge")
    validate_plan(problem,actions)


def test_ordered_initial_plan_accepts_hidden_inventory_and_opens_fridge(solve):
    cfg=replace(config(),initial_hidden_objects=(
        HiddenObjectSpec("assumed_hidden_1","apple","in","fridge"),
        HiddenObjectSpec("assumed_hidden_2","banana","in","fridge"),
    ))
    monitor=PlanMonitor(cfg,solver=solve)
    initial=monitor.observe_verified(*scene(missing=("a","b")))
    assert initial.kind == "INITIAL_PLAN"
    assert not initial.problem.suspended_goals
    assert initial.actions[0] == PlanAction("open","fridge")
    assert [a.object_id for a in initial.actions if a.is_pick] == ["assumed_hidden_1","assumed_hidden_2"]
    validate_plan(initial.problem,initial.actions)


def test_validator_rejects_wrong_priority_even_if_all_final_goals_satisfied():
    problem=build_pddl_problem(config(),*scene())
    actions=(PlanAction("open","fridge"),PlanAction("pick-up","b"),PlanAction("place-in","b","pot"),
             PlanAction("pick-up","a"),PlanAction("place-in","a","pot"),PlanAction("close","fridge"))
    with pytest.raises(PlanValidationError,match="goal priority"):
        validate_plan(problem,actions)
    validate_plan(replace(problem,goal_order="unordered"),actions)


def test_satisfied_and_suspended_goals_do_not_block_remaining_priority(solve):
    for observations in [scene(satisfied=("a",)),scene(missing=("a",))]:
        problem=build_pddl_problem(config(),*observations)
        actions=solve(problem)
        assert [a.object_id for a in actions if a.is_pick] == ["b"]


def test_existing_lower_priority_hold_is_placed_before_opening_door(solve):
    problem=build_pddl_problem(config(),*scene(held="b"))
    actions=solve(problem)
    assert actions[0] == PlanAction("place-in","b","pot")
    assert [a.object_id for a in actions if a.is_pick] == ["a"]


def test_initial_and_replanning_use_same_solver_priority(solve):
    monitor=PlanMonitor(config(),solver=solve)
    initial=monitor.observe_verified(*scene())
    assert initial.kind=="INITIAL_PLAN"
    monitor.request_evaluation()
    replan=monitor.observe_verified(*scene(satisfied=("b",)))
    assert replan.kind=="REPLAN"
    assert [a.object_id for a in replan.actions if a.is_pick] == ["a"]
    monitor.request_evaluation()
    restored=monitor.observe_verified(*scene())
    assert restored.kind=="REPLAN"
    assert [a.object_id for a in restored.actions if a.is_pick] == ["a","b"]


def test_ordered_initialization_skips_already_satisfied_goals(solve):
    monitor=PlanMonitor(config(),solver=solve)
    decision=monitor.observe_verified(*scene(satisfied=("a",)))
    assert decision.kind=="INITIAL_PLAN"
    assert [a.object_id for a in decision.actions if a.is_pick] == ["b"]


def test_broken_higher_goal_invalidates_lower_priority_remaining_plan(solve):
    monitor=PlanMonitor(config(),solver=solve)
    monitor.observe_verified(*scene(satisfied=("a",)))
    monitor.request_evaluation()
    decision=monitor.observe_verified(*scene())
    assert decision.kind=="REPLAN"
    assert any("goal priority" in detail for detail in decision.details)
    assert [a.object_id for a in decision.actions if a.is_pick] == ["a","b"]


def test_priority_config_rejects_invalid_and_duplicate_goal_order():
    with pytest.raises(ValueError,match="goal_order"):
        replace(config(),goal_order="random")
    with pytest.raises(ValueError,match="물체당"):
        replace(config(),goals=(config().goals[0],config().goals[0]))
