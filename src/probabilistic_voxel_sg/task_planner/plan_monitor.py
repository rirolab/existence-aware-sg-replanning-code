"""Action-boundary validation with deterministic or tool-selecting control."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

from .fast_downward import (
    PlanAction,
    PlanValidationError,
    ValidationReport,
    run_fast_downward,
    validate_plan,
)
from .model import TaskPlanningConfig
from .planning_controller import PlanningController, PlanningReview, ControllerChoice
from .problem_builder import ObservationUnavailable, PlanningProblem, _scene_objects, build_pddl_problem


DecisionKind = Literal[
    "INITIAL_PLAN", "INITIAL_STATE_INVALID", "KEEP", "REPLAN"
]
Solver = Callable[[PlanningProblem], Sequence[PlanAction]]


@dataclass(frozen=True)
class MonitorDecision:
    """One action-boundary decision suitable for logging and ROS output."""

    kind: DecisionKind
    reason: str
    generation: int
    actions: tuple[PlanAction, ...]
    problem: PlanningProblem
    details: tuple[str, ...] = ()
    completed_action_observed: bool | None = None
    completed_action_source: str = "observation"
    validation_report: ValidationReport | None = None


def check_initial_suspensions(
    problem: PlanningProblem, initially_absent: Iterable[str] = (),
) -> None:
    """Reject an initial state whose suspended goals were not declared absent.

    A goal may start suspended only because its object or target is one of the
    configured ``initially_absent_objects`` (it is out of view and is brought in
    later). Any other suspension (an unknown or misspelled label, an ambiguous
    match) still rejects the initial state.
    """

    allowed = set(initially_absent)
    unexpected = [
        item for item in problem.suspended_goals
        if not (
            (item.reason == "missing_object" and item.goal.object_label in allowed)
            or (item.reason == "missing_target" and item.goal.target_label in allowed)
        )
    ]
    if unexpected:
        raise PlanValidationError(
            "initial state has suspended master goals: "
            + ", ".join(
                f"{item.goal.object_label} {item.goal.relation} "
                f"{item.goal.target_label} ({item.reason})"
                for item in unexpected
            )
        )


def canonical_initial_plan(
    problem: PlanningProblem, initially_absent: Iterable[str] = (),
) -> tuple[PlanAction, ...]:
    """Create the configured goal-order baseline for an accepted initial state.

    Goals the initial state already satisfies are skipped, as during the task.
    """

    check_initial_suspensions(problem, initially_absent)
    satisfied = {
        (child, relation, parent)
        for child, relation, parent in problem.spatial_facts
    }
    actions: list[PlanAction] = []
    if problem.initial_plan:
        actions.extend(
            PlanAction(action.action, action.object_id, action.reference_id)
            for action in problem.initial_plan
        )
    else:
        for goal in problem.active_goals:
            if (goal.object_id, goal.relation, goal.target_id) in satisfied:
                continue
            if problem.action_mode == "move":
                actions.append(PlanAction(f"move-{goal.relation}", goal.object_id, goal.target_id))
                continue
            actions.extend((
                PlanAction("pick-up", goal.object_id),
                PlanAction(
                    f"place-{goal.relation}",  # type: ignore[arg-type]
                    goal.object_id,
                    goal.target_id,
                ),
            ))
    validate_plan(problem, actions)
    return tuple(actions)


def _default_solver(problem: PlanningProblem) -> Sequence[PlanAction]:
    return run_fast_downward(problem).actions


def _problem_signature(problem: PlanningProblem) -> tuple[object, ...]:
    return (
        problem.objects,
        tuple(sorted(problem.movable_object_ids)),
        tuple(sorted(problem.placeholder_object_ids)),
        problem.capabilities,
        problem.spatial_facts,
        problem.held_object_id,
        problem.door_states,
        tuple(problem.state_goals),
        tuple(problem.active_goals),
        problem.goal_order,
        problem.action_mode,
        tuple((item.goal, item.reason) for item in problem.suspended_goals),
    )


def _goal_keys(problem: PlanningProblem) -> tuple[tuple[str, str, str], ...]:
    return tuple(
        (goal.object_id, goal.relation, goal.target_id)
        for goal in problem.active_goals
    )


def _has_redundant_satisfied_action(
    problem: PlanningProblem,
    actions: Sequence[PlanAction],
) -> bool:
    planned_object_ids = {action.object_id for action in actions}
    current_facts = set(problem.spatial_facts)
    return any(
        goal.object_id in planned_object_ids
        and (goal.object_id, goal.relation, goal.target_id) in current_facts
        for goal in problem.active_goals
    )


class PlanMonitor:
    """Cache a plan and inspect stable state only at explicit checkpoints."""

    def __init__(
        self,
        config: TaskPlanningConfig,
        *,
        solver: Solver | None = None,
        controller: PlanningController | None = None,
        active_probability_threshold: float = 0.7,
    ) -> None:
        self.config = config
        self._solver = solver or _default_solver
        self._controller = controller
        self.last_controller_choice: ControllerChoice | None = None
        self._active_probability_threshold = active_probability_threshold
        self._generation = 0
        self._actions: tuple[PlanAction, ...] = ()
        self._problem: PlanningProblem | None = None
        self._completed_action: PlanAction | None = None
        self._gt_held_by = False
        self.waiting_reason: str | None = None
        self._pending_reason: str | None = "initialization"
        self._candidate_signature: tuple[object, ...] | None = None
        self._candidate_count = 0
        self._resolved_placeholders: dict[str, str] = {}
        self._instance_goal_bindings: dict[str, str] = {}
        self._confirmed_removed_ids: set[str] = set()

    @property
    def generation(self) -> int:
        return self._generation

    @property
    def actions(self) -> tuple[PlanAction, ...]:
        return self._actions

    @property
    def next_action(self) -> PlanAction | None:
        return self._actions[0] if self._actions else None

    @property
    def evaluation_pending(self) -> bool:
        return self._pending_reason is not None

    def _bind_placeholders(self, real, bindings) -> None:
        for hidden in self.config.initial_hidden_objects:
            if hidden.object_id in bindings:
                continue
            candidates = [item.object_id for item in real
                          if item.movable and item.label == hidden.label]
            if len(candidates) == 1:
                bindings[hidden.object_id] = candidates[0]

    def note_observation(
        self,
        movable_objects: Iterable[Mapping[str, object]],
        structures: Iterable[Mapping[str, object]] = (),
    ) -> None:
        """Remember hidden inventory seen in a verified frame, without a checkpoint."""

        real = _scene_objects(movable_objects, structures, self._active_probability_threshold)
        self._bind_placeholders(real, self._resolved_placeholders)

    def request_evaluation(self, reason: str = "bag_checkpoint") -> None:
        """Request one evaluation after a fresh stable observation window."""

        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("evaluation reason must be non-empty text")
        self._pending_reason = reason.strip()
        self._candidate_signature = None
        self._candidate_count = 0

    def mark_action_succeeded(self, action: PlanAction | None = None, *, gt_held_by: bool = False) -> None:
        """Retire a report; optional operator GT applies only to this pick checkpoint."""

        expected = self.next_action
        if expected is None:
            raise ValueError("there is no remaining action to complete")
        completed = expected if action is None else action
        if completed != expected:
            raise ValueError(
                f"completed action {completed!r} does not match {expected!r}"
            )
        if type(gt_held_by) is not bool or (gt_held_by and not completed.is_pick):
            raise ValueError("GT held_by는 집기 성공에만 적용할 수 있습니다.")
        self._actions = self._actions[1:]
        self._completed_action = completed
        self._gt_held_by = gt_held_by
        self.request_evaluation("action_completed")

    def _build_observed_problem(
        self,
        movable_objects: Iterable[Mapping[str, object]],
        structures: Iterable[Mapping[str, object]],
        edges: Iterable[Mapping[str, object]],
        *, snapshot: bool = False,
    ) -> tuple[PlanningProblem, dict[str, str]]:
        """Ground a checkpoint with unambiguous, persistent inventory bindings."""

        movables = tuple(dict(item) for item in movable_objects)
        self._confirmed_removed_ids = {
            str(item.get("object_id", item.get("id", ""))) for item in movables
            if item.get("geometry_lifecycle") == "retired" or item.get("retired") is True
        }
        structures = tuple(dict(item) for item in structures)
        real = _scene_objects(movables, structures, self._active_probability_threshold)
        bindings = dict(self._resolved_placeholders)
        # Class matching is planner-local, never an identity/registry mutation.
        # Require one active real instance; duplicate classes remain ambiguous.
        if self.config.goal_matching == "class" and self._problem is not None:
            for old_id, label in self._problem.objects:
                if old_id not in self._problem.movable_object_ids:
                    continue
                candidates = [item.object_id for item in real
                              if item.movable and item.label == label]
                if len(candidates) == 1 and candidates[0] != old_id:
                    bindings[old_id] = candidates[0]
        # Only explicitly configured placeholders may be rebound. Never match
        # two real identities by class, or guess among multiple active objects.
        self._bind_placeholders(real, bindings)
        config = replace(
            self.config,
            initial_hidden_objects=tuple(
                item for item in self.config.initial_hidden_objects
                if item.object_id not in bindings
            ),
            # Baseline grounding is only for initialization, not checkpoints
            # where deletion/ambiguity must be handled as suspended goals.
            initial_plan=self.config.initial_plan if self._problem is None else (),
        )
        effective = tuple(dict(edge) for edge in edges)
        if self._gt_held_by and self._completed_action is not None:
            child = bindings.get(self._completed_action.object_id, self._completed_action.object_id)
            if not any(item.object_id == child and item.movable for item in real):
                raise ObservationUnavailable(f"GT held_by 대상의 활성 관측 필요: {child}")
            # Planner-local test graph only. Never alter runtime/observed graph.
            # Other held objects are retained so contradictory single-hand input still waits.
            effective = tuple(e for e in effective if str(e.get('child', '')) != child) + ({
                'child': child, 'relation': 'held_by', 'parent': 'operator_gt_gripper',
                'source': 'operator_gt', 'ambiguous': False,
            },)
        problem = build_pddl_problem(
            config, movables, structures, effective,
            active_probability_threshold=self._active_probability_threshold,
            goal_object_bindings=(
                {label: bindings.get(object_id, object_id)
                 for label, object_id in self._instance_goal_bindings.items()
                 if object_id not in {item.object_id for item in self.config.initial_hidden_objects}
                 or object_id in bindings}
                if self.config.goal_matching == "instance" and self._problem is not None
                else None
            ),
        )
        missing_doors = problem.openable_object_ids - dict(problem.door_states).keys()
        if missing_doors:
            raise ObservationUnavailable("문 상태 확인 대기: " + ", ".join(sorted(missing_doors)))
        completed = self._completed_action
        if not snapshot and completed is not None and not completed.is_door_action:
            child = bindings.get(completed.object_id, completed.object_id)
            # An active but unlocated object may be occluded or release-pending.
            # Missing relation is not evidence of an empty hand or a successful place.
            if child in problem.movable_object_ids and (
                child in problem.placeholder_object_ids or
                (problem.held_object_id != child and
                 not any(fact[0] == child for fact in problem.spatial_facts))
            ):
                raise ObservationUnavailable(f"액션 후 관계 확인 대기: {child} (held_by 또는 in/on 필요)")
        return problem, bindings

    def _observed_problem_or_wait(self, movables, structures, edges, *, snapshot=False):
        try:
            result = self._build_observed_problem(movables, structures, edges, snapshot=snapshot)
        except ObservationUnavailable as error:
            self.waiting_reason = str(error)
            self._candidate_signature = None
            self._candidate_count = 0
            return None
        self.waiting_reason = None
        return result

    def observe(
        self,
        movable_objects: Iterable[Mapping[str, object]],
        structures: Iterable[Mapping[str, object]],
        edges: Iterable[Mapping[str, object]],
    ) -> MonitorDecision | None:
        """Store an observation and evaluate only when a checkpoint is pending."""

        if self._pending_reason is None:
            return None
        observed = self._observed_problem_or_wait(movable_objects, structures, edges)
        if observed is None:
            return None
        problem, bindings = observed
        signature = _problem_signature(problem)
        if signature == self._candidate_signature:
            self._candidate_count += 1
        else:
            self._candidate_signature = signature
            self._candidate_count = 1
        if self._candidate_count < self.config.confirmation_frames:
            return None
        decision = self._evaluate(problem, self._pending_reason, bindings)
        decision = self._with_observed_result(decision, bindings)
        self._pending_reason = None
        self._candidate_signature = None
        self._candidate_count = 0
        self._completed_action = None
        self._gt_held_by = False
        return decision

    def observe_verified(
        self,
        movable_objects: Iterable[Mapping[str, object]],
        structures: Iterable[Mapping[str, object]],
        edges: Iterable[Mapping[str, object]],
        *, snapshot: bool = False,
    ) -> MonitorDecision | None:
        """Immediately evaluate one observation verified by an operator."""

        if self._pending_reason is None:
            return None
        observed = self._observed_problem_or_wait(movable_objects, structures, edges, snapshot=snapshot)
        if observed is None:
            return None
        problem, bindings = observed
        decision = self._evaluate(problem, self._pending_reason, bindings)
        decision = self._with_observed_result(decision, bindings)
        self._pending_reason = None
        self._candidate_signature = None
        self._candidate_count = 0
        self._completed_action = None
        self._gt_held_by = False
        return decision

    def _with_observed_result(self, decision, bindings):
        """Audit the reported action separately from validity of the remaining plan."""
        action = self._completed_action
        if action is None:
            return decision
        if self._gt_held_by:
            return replace(decision, completed_action_source='operator_gt', completed_action_observed=None)
        problem = decision.problem
        child = bindings.get(action.object_id, action.object_id)
        if self.config.goal_matching == "class" and not action.is_door_action:
            label = dict(problem.objects).get(child)
            matches = [object_id for object_id, object_label in problem.objects
                       if object_label == label and object_id in problem.movable_object_ids]
            if len(matches) > 1:
                return replace(decision, completed_action_observed=None,
                               completed_action_source="ambiguous_class")
        if child not in dict(problem.objects) or child in problem.placeholder_object_ids:
            if child in self._confirmed_removed_ids:
                return replace(decision, completed_action_observed=False,
                               completed_action_source="object_removed")
            return decision  # Missing/deleted target is not verified success.
        if action.is_door_action:
            observed = dict(problem.door_states).get(child) == ('open' if action.action == 'open' else 'closed')
        elif action.is_pick:
            if child != action.object_id:
                return decision  # Class rebinding cannot prove an instance pick.
            observed = problem.held_object_id == child
        else:
            parent = bindings.get(action.reference_id, action.reference_id)
            observed = (child, action.relation, parent) in problem.spatial_facts
            if (observed and child != action.object_id
                    and self.config.goal_matching == "class"
                    and action.object_id not in {
                        item.object_id for item in self.config.initial_hidden_objects
                    }):
                return replace(
                    decision, completed_action_observed=None,
                    completed_action_source="class_goal",
                    details=decision.details + (
                        f"Goal satisfied by class: {action.object_id} → {child}; identity unverified",
                    ),
                )
        return replace(decision, completed_action_observed=observed)

    def _evaluate(
        self, problem: PlanningProblem, checkpoint_reason: str,
        bindings: dict[str, str] | None = None,
    ) -> MonitorDecision:
        bindings = bindings or {}
        if self._problem is None:
            initial_choice = self._choose_tool(problem, checkpoint_reason, initializing=True)
            if initial_choice is not None and initial_choice.tool != "solve_pddl":
                raise PlanValidationError("LLM cannot continue before an initial plan exists")
            try:
                if self._controller is not None or problem.goal_order == "listed" or (problem.action_mode == "move" and not problem.initial_plan):
                    # Goals already satisfied are left to the solver (no actions),
                    # the same rule as during the task.
                    check_initial_suspensions(problem, self.config.initially_absent_objects)
                    actions = tuple(self._solver(problem))
                else:
                    actions = canonical_initial_plan(problem, self.config.initially_absent_objects)
                report = validate_plan(problem, actions)
            except PlanValidationError as error:
                return MonitorDecision(
                    "INITIAL_STATE_INVALID", str(error), 0, (), problem,
                    validation_report=error.report,
                )
            self._generation = 1
            self._actions = actions
            self._problem = problem
            self._instance_goal_bindings = {
                goal.object_label: goal.object_id for goal in problem.active_goals
            }
            self._resolved_placeholders.update(bindings)
            return MonitorDecision(
                "INITIAL_PLAN", "stable_initial_state", self._generation,
                self._actions, problem, validation_report=report,
            )

        reasons = []
        details = [
            f"관측 ID 대응: {old} → {new}"
            for old, new in sorted(bindings.items())
            if old not in self._resolved_placeholders
        ]
        self._actions = tuple(
            replace(
                action, object_id=bindings.get(action.object_id, action.object_id),
                reference_id=bindings.get(action.reference_id, action.reference_id),
            ) for action in self._actions
        )
        self._resolved_placeholders.update(bindings)
        previous_goals = tuple(
            (bindings.get(child, child), relation, bindings.get(parent, parent))
            for child, relation, parent in _goal_keys(self._problem)
        )
        if _goal_keys(problem) != previous_goals:
            reasons.append("active_goals_changed")
            labels = dict(self._problem.objects) | dict(problem.objects)
            for title, goals in (
                ("활성 목표에서 제외", set(previous_goals) - set(_goal_keys(problem))),
                ("활성 목표에 추가", set(_goal_keys(problem)) - set(previous_goals)),
            ):
                for child, relation, parent in sorted(goals):
                    details.append(
                        f"{title}: {labels.get(child, child)} [{child}] "
                        f"{relation} {labels.get(parent, parent)} [{parent}]"
                    )
        old_suspended = tuple(
            (item.goal, item.reason) for item in self._problem.suspended_goals
        )
        new_suspended = tuple(
            (item.goal, item.reason) for item in problem.suspended_goals
        )
        if old_suspended != new_suspended:
            reasons.append("suspended_goals_changed")
            details.append(f"보류 목표 변경: {old_suspended} → {new_suspended}")
        if _has_redundant_satisfied_action(problem, self._actions):
            reasons.append("goal_satisfied_before_execution")
            details.append("이미 달성된 목표를 위한 배치 액션이 남아 있습니다.")
        validation_report = None
        try:
            validation_report = validate_plan(problem, self._actions)
        except PlanValidationError as error:
            reasons.append("remaining_plan_invalid")
            details.append(f"남은 계획 검증 실패: {error}")
            validation_report = error.report

        choice = self._choose_tool(
            problem, checkpoint_reason, initializing=False,
            reasons=tuple(reasons), details=tuple(details), report=validation_report,
        )
        keep = (not reasons) if choice is None else choice.tool == "continue_plan"
        if keep:
            # The LLM can avoid unnecessary replanning, but a plan that fails
            # symbolic validation can never authorize the next action.
            if choice is not None:
                validate_plan(problem, self._actions)
            self._problem = problem
            return MonitorDecision(
                "KEEP", checkpoint_reason if choice is None else choice.reason, self._generation,
                self._actions, problem, tuple(details), validation_report=validation_report,
            )
        actions = tuple(self._solver(problem))
        validate_plan(problem, actions)
        self._generation += 1
        self._actions = actions
        self._problem = problem
        return MonitorDecision(
            "REPLAN", "+".join(dict.fromkeys(reasons)) if choice is None else choice.reason, self._generation,
            self._actions, problem, tuple(details), validation_report=validation_report,
        )

    def _choose_tool(self, problem, checkpoint_reason, *, initializing, reasons=(), details=(), report=None):
        if self._controller is None:
            return None
        self.last_controller_choice = None
        choice = self._controller(PlanningReview(
            problem=problem, remaining_actions=self._actions,
            checkpoint_reason=checkpoint_reason, initializing=initializing,
            replan_reasons=reasons, details=details, validation_report=report,
        ))
        if not isinstance(choice, ControllerChoice):
            raise ValueError("Planner controller must return a ControllerChoice")
        self.last_controller_choice = choice
        return choice
