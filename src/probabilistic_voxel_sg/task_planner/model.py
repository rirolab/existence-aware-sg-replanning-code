"""Validated static affordances and master goals for deterministic planning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


RelationName = Literal["on", "in"]
VALID_RELATIONS = frozenset({"on", "in"})
DoorState = Literal["open", "closed"]
VALID_DOOR_STATES = frozenset({"open", "closed"})
InitialActionName = Literal["pick-up", "place-on", "place-in", "move-on", "move-in", "open", "close"]
VALID_INITIAL_ACTIONS = frozenset({
    "pick-up", "place-on", "place-in", "move-on", "move-in", "open", "close",
})


def _normalise_label(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be non-empty text")
    return " ".join(value.strip().lower().split())


def _normalise_relation(value: object, field_name: str) -> RelationName:
    if not isinstance(value, str) or value.strip().lower() not in VALID_RELATIONS:
        raise ValueError(f"{field_name} must be 'on' or 'in'")
    return value.strip().lower()  # type: ignore[return-value]


def _normalise_door_state(value: object, field_name: str) -> DoorState:
    if not isinstance(value, str) or value.strip().lower() not in VALID_DOOR_STATES:
        raise ValueError(f"{field_name} must be 'open' or 'closed'")
    return value.strip().lower()  # type: ignore[return-value]


@dataclass(frozen=True)
class GoalSpec:
    """One predefined object-relation-target goal expressed by labels."""

    object_label: str
    relation: RelationName
    target_label: str

    def __post_init__(self) -> None:
        object_label = _normalise_label(self.object_label, "goal object")
        target_label = _normalise_label(self.target_label, "goal target")
        relation = _normalise_relation(self.relation, "goal relation")
        if object_label == target_label:
            raise ValueError("goal object and target must be different")
        object.__setattr__(self, "object_label", object_label)
        object.__setattr__(self, "target_label", target_label)
        object.__setattr__(self, "relation", relation)


@dataclass(frozen=True)
class StateGoalSpec:
    """One predefined OPEN/CLOSED goal for an openable structure."""

    object_label: str
    state: DoorState

    def __post_init__(self) -> None:
        object.__setattr__(
            self, "object_label", _normalise_label(self.object_label, "state goal object")
        )
        object.__setattr__(
            self, "state", _normalise_door_state(self.state, "state goal")
        )


@dataclass(frozen=True)
class InitialActionSpec:
    """One label-level action in the operator-defined initial sequence."""

    action: InitialActionName
    object_label: str
    target_label: str | None = None

    def __post_init__(self) -> None:
        action = str(self.action).strip().lower()
        if action not in VALID_INITIAL_ACTIONS:
            raise ValueError(f"unsupported initial action: {self.action!r}")
        object_label = _normalise_label(self.object_label, "initial action object")
        target_label = self.target_label
        is_place = action in {"place-on", "place-in", "move-on", "move-in"}
        if is_place:
            target_label = _normalise_label(target_label, "initial action target")
        elif target_label is not None:
            raise ValueError(f"{action} initial action cannot have a target")
        object.__setattr__(self, "action", action)
        object.__setattr__(self, "object_label", object_label)
        object.__setattr__(self, "target_label", target_label)


@dataclass(frozen=True)
class HiddenObjectSpec:
    """One predefined movable assumed inside an initially closed receptacle."""

    object_id: str
    label: str
    relation: RelationName
    target_label: str

    def __post_init__(self) -> None:
        if not isinstance(self.object_id, str) or not self.object_id.strip():
            raise ValueError("hidden object_id must be non-empty text")
        object_id = self.object_id.strip()
        label = _normalise_label(self.label, "hidden object label")
        target = _normalise_label(self.target_label, "hidden object target")
        relation = _normalise_relation(self.relation, "hidden object relation")
        if label == target:
            raise ValueError("hidden object and target must be different")
        object.__setattr__(self, "object_id", object_id)
        object.__setattr__(self, "label", label)
        object.__setattr__(self, "target_label", target)
        object.__setattr__(self, "relation", relation)


@dataclass(frozen=True)
class TaskPlanningConfig:
    """Task-level immutable receptacle capabilities and master goals."""

    scene_id: str
    receptacle_capabilities: tuple[tuple[str, frozenset[RelationName]], ...]
    goals: tuple[GoalSpec, ...]
    confirmation_frames: int = 3
    initial_state_requirement: str = "all_goals_unsatisfied"
    openable_receptacles: tuple[str, ...] = ()
    state_goals: tuple[StateGoalSpec, ...] = ()
    initial_plan: tuple[InitialActionSpec, ...] = ()
    initial_hidden_objects: tuple[HiddenObjectSpec, ...] = ()
    # Goal objects/targets that may be out of view when the first plan is made
    # (object-addition recordings): their goals start suspended instead of
    # rejecting the initial state. Any other suspension is still an error.
    initially_absent_objects: tuple[str, ...] = ()
    goal_order: str = "unordered"
    action_mode: str = "pick_place"
    goal_matching: str = "instance"

    def __post_init__(self) -> None:
        scene_id = _normalise_label(self.scene_id, "scene_id")
        if self.goal_matching not in {"instance", "class"}:
            raise ValueError("goal_matching must be 'instance' or 'class'")
        if self.action_mode not in {"pick_place", "move"}:
            raise ValueError("action_mode must be 'pick_place' or 'move'")
        allowed_actions = ({"move-on", "move-in", "open", "close"} if self.action_mode == "move"
                           else {"pick-up", "place-on", "place-in", "open", "close"})
        if any(action.action not in allowed_actions for action in self.initial_plan):
            raise ValueError("initial_plan actions must match action_mode; clear the old initial_plan")
        if self.goal_order not in {"unordered", "listed"}:
            raise ValueError("goal_order must be 'unordered' or 'listed'")
        if self.goal_order == "listed" and self.initial_plan:
            raise ValueError("목표 우선순위를 사용하려면 고급 설정의 initial_plan을 비워주세요.")
        if self.goal_order == "listed" and len({g.object_label for g in self.goals}) != len(self.goals):
            raise ValueError("우선순위 목표는 물체당 하나만 지정할 수 있습니다.")
        capabilities: list[tuple[str, frozenset[RelationName]]] = []
        seen_labels: set[str] = set()
        for raw_label, raw_relations in self.receptacle_capabilities:
            label = _normalise_label(raw_label, "receptacle label")
            if label in seen_labels:
                raise ValueError(f"duplicate receptacle label: {label!r}")
            relations = frozenset(
                _normalise_relation(value, f"capability for {label!r}")
                for value in raw_relations
            )
            if not relations:
                raise ValueError(
                    f"receptacle {label!r} must allow at least one relation"
                )
            capabilities.append((label, relations))
            seen_labels.add(label)
        capability_map = dict(capabilities)
        openable_receptacles = tuple(
            _normalise_label(label, "openable receptacle")
            for label in self.openable_receptacles
        )
        if len(set(openable_receptacles)) != len(openable_receptacles):
            raise ValueError("openable_receptacles must not contain duplicates")
        if (
            isinstance(self.confirmation_frames, bool)
            or not isinstance(self.confirmation_frames, int)
            or self.confirmation_frames < 1
        ):
            raise ValueError("confirmation_frames must be a positive integer")
        if self.initial_state_requirement != "all_goals_unsatisfied":
            raise ValueError(
                "initial_state_requirement must be 'all_goals_unsatisfied'"
            )
        if not self.goals:
            raise ValueError("task planner must define at least one master goal")
        absent = tuple(
            _normalise_label(label, "initially absent object")
            for label in self.initially_absent_objects
        )
        if len(set(absent)) != len(absent):
            raise ValueError("initially_absent_objects must not contain duplicates")
        goal_labels = {goal.object_label for goal in self.goals} | {
            goal.target_label for goal in self.goals
        }
        unknown_absent = sorted(set(absent) - goal_labels)
        if unknown_absent:
            raise ValueError(
                f"initially absent objects are not in any goal: {unknown_absent!r}"
            )
        object.__setattr__(self, "initially_absent_objects", absent)
        seen_goals: set[tuple[str, str, str]] = set()
        for goal in self.goals:
            key = (goal.object_label, goal.relation, goal.target_label)
            if key in seen_goals:
                raise ValueError(f"duplicate goal: {key!r}")
            seen_goals.add(key)
            allowed = capability_map.get(goal.target_label)
            if allowed is None:
                raise ValueError(
                    f"goal target {goal.target_label!r} has no capabilities"
                )
            if goal.relation not in allowed:
                raise ValueError(
                    f"goal relation {goal.relation!r} is not allowed for "
                    f"{goal.target_label!r}"
                )
        seen_state_goals: set[str] = set()
        for goal in self.state_goals:
            if goal.object_label not in openable_receptacles:
                raise ValueError(
                    f"state goal object {goal.object_label!r} is not openable"
                )
            if goal.object_label in seen_state_goals:
                raise ValueError(
                    f"duplicate state goal object: {goal.object_label!r}"
                )
            seen_state_goals.add(goal.object_label)
        hidden_ids: set[str] = set()
        hidden_labels: set[str] = set()
        for hidden in self.initial_hidden_objects:
            if hidden.object_id in hidden_ids:
                raise ValueError(
                    f"duplicate hidden object_id: {hidden.object_id!r}"
                )
            if hidden.label in hidden_labels:
                raise ValueError(
                    f"duplicate hidden object label: {hidden.label!r}"
                )
            allowed = capability_map.get(hidden.target_label)
            if allowed is None or hidden.relation not in allowed:
                raise ValueError(
                    f"hidden object target {hidden.target_label!r} does not "
                    f"allow {hidden.relation.upper()}"
                )
            hidden_ids.add(hidden.object_id)
            hidden_labels.add(hidden.label)
        object.__setattr__(self, "scene_id", scene_id)
        object.__setattr__(self, "receptacle_capabilities", tuple(capabilities))
        object.__setattr__(self, "openable_receptacles", openable_receptacles)

    def allowed_relations(self, label: str) -> frozenset[RelationName]:
        """Return the predefined placement relations for one canonical label."""

        canonical = _normalise_label(label, "receptacle label")
        return dict(self.receptacle_capabilities).get(canonical, frozenset())
