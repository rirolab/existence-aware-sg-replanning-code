"""Run Fast Downward and strictly validate the returned PVSG action sequence."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, Sequence

from .problem_builder import (
    PlanningProblem,
    load_action_domain,
    pddl_symbol_to_object_id,
)


ActionName = Literal["pick-up", "place-on", "place-in", "move-on", "move-in", "open", "close"]
DEFAULT_SEARCH = "astar(blind())"
DEFAULT_TIMEOUT_SECONDS = 60.0


class FastDownwardError(RuntimeError):
    """Fast Downward could not produce a readable plan."""


@dataclass(frozen=True)
class PlanAction:
    action: ActionName
    object_id: str
    reference_id: str | None = None

    @property
    def relation(self) -> Literal["on", "in"] | None:
        if not (self.is_place or self.is_move):
            return None
        return "on" if self.action.endswith("-on") else "in"

    @property
    def is_pick(self) -> bool:
        return self.action == "pick-up"

    @property
    def is_place(self) -> bool:
        return self.action in {"place-on", "place-in"}

    @property
    def is_move(self) -> bool:
        return self.action in {"move-on", "move-in"}

    @property
    def is_door_action(self) -> bool:
        return self.action in {"open", "close"}


@dataclass(frozen=True)
class ValidationFailure:
    """First symbolic condition that blocks the remaining action sequence."""

    kind: str
    step: int | None
    action: PlanAction | None
    expected: str
    observed: str


@dataclass(frozen=True)
class ValidationReport:
    """Presentation-safe trace of symbolic execution from one checkpoint."""

    simulated_action_count: int
    goal_count: int
    failure: ValidationFailure | None = None


class PlanValidationError(ValueError):
    """A solver action sequence violates the supplied symbolic state."""

    def __init__(self, message: str, *, report: ValidationReport | None = None):
        super().__init__(message)
        self.report = report


@dataclass(frozen=True)
class PlannerRun:
    """Validated solver result and retained diagnostic text."""

    actions: tuple[PlanAction, ...]
    plan_text: str
    stdout: str
    stderr: str


def find_fast_downward(explicit_path: str | Path | None = None) -> Path:
    """Resolve the Fast Downward driver without invoking a shell."""

    if explicit_path is not None:
        candidate = Path(explicit_path).expanduser()
        if candidate.is_file():
            return candidate.resolve()
        raise FastDownwardError(f"Fast Downward driver not found: {candidate}")
    candidates: list[Path] = []
    if environment_path := os.environ.get("FAST_DOWNWARD_PATH"):
        candidates.append(Path(environment_path).expanduser())
    candidates.append(Path(__file__).resolve().parents[3] / "vendor/fast-downward/fast-downward.py")
    if executable := shutil.which("fast-downward.py"):
        candidates.append(Path(executable))
    candidates.append(Path.home() / "tools/fast-downward/fast-downward.py")
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    raise FastDownwardError(
        "Fast Downward driver not found; set FAST_DOWNWARD_PATH"
    )


def parse_plan(plan_text: str) -> tuple[PlanAction, ...]:
    """Parse the supported schemas; validation enforces the selected domain."""

    if not isinstance(plan_text, str):
        raise FastDownwardError("plan must be text")
    actions: list[PlanAction] = []
    supported_arities = {
        "pick-up": 1,
        "place-on": 2,
        "place-in": 2,
        "move-on": 2,
        "move-in": 2,
        "open": 1,
        "close": 1,
    }
    for line_number, line in enumerate(plan_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith(";"):
            continue
        if not (stripped.startswith("(") and stripped.endswith(")")):
            raise FastDownwardError(f"malformed plan line {line_number}: {line!r}")
        tokens = stripped[1:-1].split()
        action_name = tokens[0].lower() if tokens else ""
        expected_arity = supported_arities.get(action_name)
        if expected_arity is None or len(tokens) - 1 != expected_arity:
            raise FastDownwardError(
                f"unsupported action on plan line {line_number}: {line!r}"
            )
        try:
            object_id = pddl_symbol_to_object_id(tokens[1])
            reference_id = None if expected_arity == 1 else pddl_symbol_to_object_id(
                tokens[2]
            )
        except ValueError as error:
            raise FastDownwardError(
                f"invalid object symbol on plan line {line_number}: {error}"
            ) from error
        actions.append(PlanAction(
            action=action_name,  # type: ignore[arg-type]
            object_id=object_id,
            reference_id=reference_id,
        ))
    return tuple(actions)


def validate_plan(
    problem: PlanningProblem,
    actions: Sequence[PlanAction],
) -> ValidationReport:
    """Symbolically execute every action and require all active goals."""

    object_ids = {object_id for object_id, _label in problem.objects}
    locations = {
        child: (relation, parent)
        for child, relation, parent in problem.spatial_facts
    }
    capabilities = dict(problem.capabilities)
    holding = problem.held_object_id
    door_states = dict(problem.door_states)
    goal_count = len(problem.active_goals) + len(problem.state_goals)

    def blocked(
        message: str,
        *,
        kind: str,
        expected: str,
        observed: str,
        step: int | None = None,
        action: PlanAction | None = None,
    ) -> PlanValidationError:
        return PlanValidationError(
            message,
            report=ValidationReport(
                simulated_action_count=len(actions) if step is None else step - 1,
                goal_count=goal_count,
                failure=ValidationFailure(kind, step, action, expected, observed),
            ),
        )

    for step, action in enumerate(actions, start=1):
        allowed = ({"move-on", "move-in", "open", "close"} if problem.action_mode == "move"
                   else {"pick-up", "place-on", "place-in", "open", "close"})
        if action.action not in allowed:
            raise blocked(f"step {step}: action does not match {problem.action_mode}",
                          kind="action_mode", expected=f"{problem.action_mode} action",
                          observed=action.action, step=step, action=action)
        if action.object_id not in object_ids:
            raise blocked(
                f"step {step}: unknown object {action.object_id!r}",
                kind="object_missing", expected=f"{action.object_id} exists",
                observed=f"{action.object_id} is missing", step=step, action=action,
            )
        if action.is_door_action:
            if action.object_id not in problem.openable_object_ids:
                raise blocked(
                    f"step {step}: object {action.object_id!r} is not openable",
                    kind="not_openable", expected=f"{action.object_id} is openable",
                    observed=f"{action.object_id} is not openable", step=step, action=action,
                )
            if problem.action_mode == "pick_place" and holding is not None:
                raise blocked(
                    f"step {step}: hand is not empty", kind="hand_not_empty",
                    expected="right gripper is empty", observed=f"right gripper holds {holding}",
                    step=step, action=action,
                )
            expected = "closed" if action.action == "open" else "open"
            if door_states.get(action.object_id) != expected:
                raise blocked(
                    f"step {step}: {action.object_id!r} is not {expected}",
                    kind="door_state", expected=f"{action.object_id} is {expected}",
                    observed=f"{action.object_id} is {door_states.get(action.object_id, 'unknown')}",
                    step=step, action=action,
                )
            door_states[action.object_id] = (
                "open" if action.action == "open" else "closed"
            )
            continue
        if action.object_id not in problem.movable_object_ids:
            raise blocked(
                f"step {step}: object {action.object_id!r} is not movable",
                kind="not_movable", expected=f"{action.object_id} is movable",
                observed=f"{action.object_id} is structural", step=step, action=action,
            )
        if action.is_pick or action.is_move:
            if action.is_pick and holding is not None:
                raise blocked(
                    f"step {step}: hand is not empty", kind="hand_not_empty",
                    expected="right gripper is empty", observed=f"right gripper holds {holding}",
                    step=step, action=action,
                )
            if problem.goal_order == "listed" and any(
                goal.object_id == action.object_id for goal in problem.active_goals
            ):
                for earlier in problem.active_goals:
                    if earlier.object_id == action.object_id:
                        break
                    if locations.get(earlier.object_id) != (earlier.relation, earlier.target_id):
                        raise blocked(
                            f"step {step}: goal priority requires {earlier.object_id!r} before {action.object_id!r}",
                            kind="goal_priority",
                            expected=f"goal for {earlier.object_id} is satisfied before {action.object_id}",
                            observed=f"goal for {earlier.object_id} is not satisfied",
                            step=step, action=action,
                        )
            location = locations.get(action.object_id)
            if (
                location is not None
                and location[0] == "in"
                and location[1] in problem.openable_object_ids
                and door_states.get(location[1]) != "open"
            ):
                raise blocked(
                    f"step {step}: source {location[1]!r} is not open",
                    kind="source_closed", expected=f"{location[1]} is open",
                    observed=f"{location[1]} is {door_states.get(location[1], 'unknown')}",
                    step=step, action=action,
                )
            if action.is_pick:
                locations.pop(action.object_id, None)
                holding = action.object_id
        if action.is_place or action.is_move:
            if action.reference_id not in object_ids:
                raise blocked(
                    f"step {step}: unknown target {action.reference_id!r}",
                    kind="target_missing", expected=f"{action.reference_id} exists",
                    observed=f"{action.reference_id} is missing", step=step, action=action,
                )
            if action.is_move and action.object_id == action.reference_id:
                raise blocked(f"step {step}: object cannot move onto itself", kind="self_target",
                              expected="different object and target", observed=action.object_id,
                              step=step, action=action)
            if action.is_place and holding != action.object_id:
                observed = "right gripper is empty" if holding is None else f"right gripper holds {holding}"
                raise blocked(
                    f"step {step}: placed object is not held", kind="object_not_held",
                    expected=f"{action.object_id} held_by right gripper", observed=observed,
                    step=step, action=action,
                )
            relation = action.relation
            if relation not in capabilities.get(action.reference_id, ()):
                raise blocked(
                    f"step {step}: target {action.reference_id!r} does not "
                    f"allow {relation.upper()}", kind="unsupported_relation",
                    expected=f"{action.reference_id} allows {relation}",
                    observed=f"{action.reference_id} allows {', '.join(capabilities.get(action.reference_id, ())) or 'no placement'}",
                    step=step, action=action,
                )
            if (
                relation == "in"
                and action.reference_id in problem.openable_object_ids
                and door_states.get(action.reference_id) != "open"
            ):
                raise blocked(
                    f"step {step}: target {action.reference_id!r} is not open",
                    kind="target_closed", expected=f"{action.reference_id} is open",
                    observed=f"{action.reference_id} is {door_states.get(action.reference_id, 'unknown')}",
                    step=step, action=action,
                )
            locations[action.object_id] = (relation, action.reference_id)
            holding = None
    if problem.action_mode == "pick_place" and holding is not None:
        raise blocked(
            "final state does not leave the hand empty", kind="hand_not_empty_final",
            expected="right gripper is empty", observed=f"right gripper holds {holding}",
        )
    for goal in problem.active_goals:
        if locations.get(goal.object_id) != (goal.relation, goal.target_id):
            current = locations.get(goal.object_id)
            observed = (
                f"{goal.object_id} has no spatial relation"
                if current is None else f"{goal.object_id} {current[0]} {current[1]}"
            )
            raise blocked(
                f"goal not satisfied: {goal.object_id!r} {goal.relation} "
                f"{goal.target_id!r}", kind="goal_unsatisfied",
                expected=f"{goal.object_id} {goal.relation} {goal.target_id}", observed=observed,
            )
    for goal in problem.state_goals:
        if door_states.get(goal.object_id) != goal.state:
            raise blocked(
                f"state goal not satisfied: {goal.object_id!r} is not "
                f"{goal.state}", kind="state_goal_unsatisfied",
                expected=f"{goal.object_id} is {goal.state}",
                observed=f"{goal.object_id} is {door_states.get(goal.object_id, 'unknown')}",
            )
    return ValidationReport(len(actions), goal_count)


def render_action_sequence(
    problem: PlanningProblem,
    actions: Sequence[PlanAction],
) -> str:
    """Render validated IDs with their current PVSG labels for the operator."""

    labels = dict(problem.objects)
    lines = []
    for step, action in enumerate(actions, start=1):
        verb = action.action.replace("-", "_")
        object_text = f"{labels[action.object_id]} #{action.object_id}"
        if action.is_pick:
            lines.append(f"{step}. {verb}({object_text})")
        elif action.is_door_action:
            lines.append(f"{step}. {verb}({object_text})")
        else:
            reference_text = f"{labels[action.reference_id]} #{action.reference_id}"
            lines.append(f"{step}. {verb}({object_text}, {reference_text})")
    return "\n".join(lines) + ("\n" if lines else "")


def run_fast_downward(
    problem: PlanningProblem,
    *,
    fast_downward_path: str | Path | None = None,
    output_directory: str | Path | None = None,
    search: str = DEFAULT_SEARCH,
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
) -> PlannerRun:
    """Solve one generated problem and reject any invalid returned plan."""

    driver = find_fast_downward(fast_downward_path)
    temporary = TemporaryDirectory(prefix="pvsg-planner-")
    try:
        directory = (
            Path(temporary.name)
            if output_directory is None
            else Path(output_directory).expanduser()
        )
        directory.mkdir(parents=True, exist_ok=True)
        domain_path = directory / "domain.pddl"
        problem_path = directory / "problem.pddl"
        plan_path = directory / "sas_plan"
        domain_path.write_text(load_action_domain(problem.action_mode), encoding="utf-8")
        problem_path.write_text(problem.pddl, encoding="utf-8")
        plan_path.unlink(missing_ok=True)
        command = [
            sys.executable,
            str(driver),
            "--plan-file", str(plan_path),
            str(domain_path),
            str(problem_path),
            "--search", search,
        ]
        try:
            completed = subprocess.run(
                command,
                cwd=directory,
                text=True,
                capture_output=True,
                timeout=float(timeout_seconds),
                check=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise FastDownwardError(f"Fast Downward execution failed: {error}") from error
        if completed.returncode != 0:
            raise FastDownwardError(
                f"Fast Downward returned {completed.returncode}: "
                f"{completed.stderr.strip() or completed.stdout.strip()}"
            )
        if not plan_path.is_file():
            raise FastDownwardError("Fast Downward produced no plan file")
        plan_text = plan_path.read_text(encoding="utf-8")
        actions = parse_plan(plan_text)
        validate_plan(problem, actions)
        if output_directory is not None:
            (directory / "plan.txt").write_text(
                render_action_sequence(problem, actions), encoding="utf-8"
            )
        return PlannerRun(
            actions=actions,
            plan_text=plan_text,
            stdout=completed.stdout,
            stderr=completed.stderr,
        )
    finally:
        temporary.cleanup()
