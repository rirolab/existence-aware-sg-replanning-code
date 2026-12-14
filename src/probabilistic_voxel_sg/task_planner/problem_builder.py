"""Project a live PVSG scene graph into one deterministic PDDL problem."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping
from probabilistic_voxel_sg.scene_graph.lifecycle import (
    ACTIVE_EXISTENCE_PROBABILITY, scene_graph_active,
)

from .model import (
    DoorState,
    GoalSpec,
    InitialActionName,
    RelationName,
    TaskPlanningConfig,
    _normalise_door_state,
    _normalise_label,
)


PICK_PLACE_DOMAIN_PATH = Path(__file__).resolve().parent / "domains/pick_place.pddl"
MOVE_DOMAIN_PATH = Path(__file__).resolve().parent / "domains/move.pddl"


class ObservationUnavailable(ValueError):
    """Incomplete or contradictory observation; wait instead of inventing facts."""


@dataclass(frozen=True)
class GroundedGoal:
    """A master goal resolved to the unique active scene instances."""

    object_id: str
    object_label: str
    relation: RelationName
    target_id: str
    target_label: str


@dataclass(frozen=True)
class SuspendedGoal:
    """A master goal that cannot currently be grounded without guessing."""

    goal: GoalSpec
    reason: str


@dataclass(frozen=True)
class GroundedStateGoal:
    """One OPEN/CLOSED goal grounded to a unique structure instance."""

    object_id: str
    object_label: str
    state: DoorState


@dataclass(frozen=True)
class GroundedInitialAction:
    """One operator-defined initial action grounded to runtime IDs."""

    action: InitialActionName
    object_id: str
    reference_id: str | None = None


@dataclass(frozen=True)
class PlanningProblem:
    """Generated problem plus an auditable active/suspended goal split."""

    pddl: str
    active_goals: tuple[GroundedGoal, ...]
    suspended_goals: tuple[SuspendedGoal, ...]
    objects: tuple[tuple[str, str], ...]
    movable_object_ids: frozenset[str]
    placeholder_object_ids: frozenset[str]
    capabilities: tuple[tuple[str, frozenset[RelationName]], ...]
    spatial_facts: tuple[tuple[str, RelationName, str], ...]
    held_object_id: str | None
    openable_object_ids: frozenset[str]
    door_states: tuple[tuple[str, DoorState], ...]
    state_goals: tuple[GroundedStateGoal, ...]
    initial_plan: tuple[GroundedInitialAction, ...]
    goal_order: str = "unordered"
    action_mode: str = "pick_place"


@dataclass(frozen=True)
class _SceneObject:
    object_id: str
    label: str
    movable: bool


def object_id_to_pddl_symbol(object_id: str) -> str:
    """Encode a PVSG string ID as a valid, reversible PDDL symbol."""

    if not isinstance(object_id, str) or not object_id:
        raise ValueError("scene object ID must be non-empty text")
    return f"obj-{object_id.encode('utf-8').hex()}"


def pddl_symbol_to_object_id(symbol: str) -> str:
    """Decode a symbol emitted by :func:`object_id_to_pddl_symbol`."""

    if not isinstance(symbol, str) or not symbol.startswith("obj-"):
        raise ValueError(f"invalid PVSG PDDL object symbol: {symbol!r}")
    encoded = symbol.removeprefix("obj-")
    if not encoded or len(encoded) % 2:
        raise ValueError(f"invalid PVSG PDDL object symbol: {symbol!r}")
    try:
        object_id = bytes.fromhex(encoded).decode("utf-8")
    except (ValueError, UnicodeDecodeError) as error:
        raise ValueError(f"invalid PVSG PDDL object symbol: {symbol!r}") from error
    if object_id_to_pddl_symbol(object_id) != symbol:
        raise ValueError(f"non-canonical PVSG PDDL object symbol: {symbol!r}")
    return object_id


def load_pick_place_domain() -> str:
    """Read the fixed model-free ON/IN pick-place domain."""

    return PICK_PLACE_DOMAIN_PATH.read_text(encoding="utf-8")


def load_action_domain(action_mode: str) -> str:
    if action_mode == "pick_place":
        return load_pick_place_domain()
    if action_mode == "move":
        return MOVE_DOMAIN_PATH.read_text(encoding="utf-8")
    raise ValueError(f"unknown action mode: {action_mode!r}")


def _record_value(record: Mapping[str, object], *names: str) -> object:
    for name in names:
        if name in record:
            return record[name]
    return None


def _is_active(record: Mapping[str, object], threshold: float) -> bool:
    return scene_graph_active(record, threshold)


def _scene_objects(
    movable_objects: Iterable[Mapping[str, object]],
    structures: Iterable[Mapping[str, object]],
    threshold: float,
) -> tuple[_SceneObject, ...]:
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("active probability threshold must be within [0, 1]")
    result: list[_SceneObject] = []
    seen_ids: set[str] = set()
    for movable, records in ((True, movable_objects), (False, structures)):
        for record in records:
            if not isinstance(record, Mapping):
                raise ValueError("each scene object must be a mapping")
            if not _is_active(record, threshold):
                continue
            raw_id = _record_value(record, "object_id", "id")
            raw_label = _record_value(record, "label", "category")
            if not isinstance(raw_id, str) or not raw_id:
                raise ValueError("scene object ID must be non-empty text")
            if raw_id in seen_ids:
                raise ValueError(f"duplicate active scene object ID: {raw_id!r}")
            result.append(_SceneObject(
                object_id=raw_id,
                label=_normalise_label(raw_label, f"label for {raw_id!r}"),
                movable=movable,
            ))
            seen_ids.add(raw_id)
    return tuple(sorted(result, key=lambda item: item.object_id))


def _ground_goals(
    config: TaskPlanningConfig,
    objects: tuple[_SceneObject, ...],
    goal_object_bindings: Mapping[str, str] | None = None,
) -> tuple[tuple[GroundedGoal, ...], tuple[SuspendedGoal, ...]]:
    by_label: dict[str, list[_SceneObject]] = {}
    for item in objects:
        by_label.setdefault(item.label, []).append(item)
    active: list[GroundedGoal] = []
    suspended: list[SuspendedGoal] = []
    for goal in config.goals:
        goal_objects = [item for item in by_label.get(goal.object_label, ()) if item.movable]
        if goal_object_bindings and goal.object_label in goal_object_bindings:
            goal_objects = [item for item in goal_objects
                            if item.object_id == goal_object_bindings[goal.object_label]]
        targets = by_label.get(goal.target_label, ())
        if not goal_objects:
            suspended.append(SuspendedGoal(goal, "missing_object"))
        elif len(goal_objects) > 1:
            suspended.append(SuspendedGoal(goal, "ambiguous_object"))
        elif not targets:
            suspended.append(SuspendedGoal(goal, "missing_target"))
        elif len(targets) > 1:
            suspended.append(SuspendedGoal(goal, "ambiguous_target"))
        else:
            active.append(GroundedGoal(
                object_id=goal_objects[0].object_id,
                object_label=goal.object_label,
                relation=goal.relation,
                target_id=targets[0].object_id,
                target_label=goal.target_label,
            ))
    return tuple(active), tuple(suspended)


def _spatial_facts(
    edges: Iterable[Mapping[str, object]],
    active_ids: set[str],
    held_object_id: str | None,
) -> tuple[tuple[str, RelationName, str], ...]:
    relations: dict[str, tuple[str, RelationName, str]] = {}
    for edge in edges:
        if not isinstance(edge, Mapping):
            raise ValueError("each scene-graph edge must be a mapping")
        relation = str(edge.get("relation", "")).strip().lower()
        if relation not in {"on", "in"}:
            continue
        child = str(edge.get("child", ""))
        parent = str(edge.get("parent", ""))
        if child not in active_ids or parent not in active_ids:
            continue
        # ON/IN ambiguity records a close runner-up, not a missing observation.
        # Use the selected winner; monitor frame confirmation still applies.
        if child == held_object_id:
            continue
        fact = (child, relation, parent)
        previous = relations.get(child)
        if previous is not None and previous != fact:
            raise ObservationUnavailable(
                f"active object {child!r} has multiple ON/IN direct parents"
            )
        relations[child] = fact
    return tuple(sorted(relations.values()))  # type: ignore[return-value]


def _unique_id_for_label(
    objects: tuple[_SceneObject, ...], label: str, field_name: str
) -> str:
    matches = [item.object_id for item in objects if item.label == label]
    if len(matches) != 1:
        raise ValueError(
            f"{field_name} {label!r} must resolve to exactly one active object"
        )
    return matches[0]


def _door_state_from_record(record: Mapping[str, object]) -> object:
    attributes = record.get("attributes")
    if isinstance(attributes, Mapping) and "door_state" in attributes:
        return attributes["door_state"]
    return record.get("door_state")


def build_pddl_problem(
    config: TaskPlanningConfig,
    movable_objects: Iterable[Mapping[str, object]],
    structures: Iterable[Mapping[str, object]],
    edges: Iterable[Mapping[str, object]],
    *,
    held_object_id: str | None = None,
    door_state_overrides: Mapping[str, str] | None = None,
    active_probability_threshold: float = ACTIVE_EXISTENCE_PROBABILITY,
    goal_object_bindings: Mapping[str, str] | None = None,
) -> PlanningProblem:
    """Build PDDL from active PVSG nodes while suspending ungroundable goals."""

    movable_records = tuple(movable_objects)
    structure_records = tuple(structures)
    edge_records = tuple(edges)
    real_objects = _scene_objects(
        movable_records, structure_records, active_probability_threshold
    )
    active_real_movable_labels = {
        item.label for item in real_objects if item.movable
    }
    real_ids = {
        raw_id
        for record in (*movable_records, *structure_records)
        if isinstance(record, Mapping)
        for raw_id in (_record_value(record, "object_id", "id"),)
        if isinstance(raw_id, str)
    }
    hidden_records: list[Mapping[str, object]] = []
    active_hidden = []
    for hidden in config.initial_hidden_objects:
        if hidden.label in active_real_movable_labels:
            continue
        if hidden.object_id in real_ids:
            raise ValueError(
                f"hidden object ID collides with scene object: {hidden.object_id!r}"
            )
        hidden_records.append({
            "object_id": hidden.object_id,
            "label": hidden.label,
            "existence_probability": 1.0,
            "planning_placeholder": True,
        })
        active_hidden.append(hidden)
    all_movable_records = (*movable_records, *hidden_records)
    objects = _scene_objects(
        all_movable_records, structure_records, active_probability_threshold
    )
    augmented_edges = list(edge_records)
    for hidden in active_hidden:
        target_id = _unique_id_for_label(
            objects, hidden.target_label, "hidden object target"
        )
        augmented_edges.append({
            "child": hidden.object_id,
            "relation": hidden.relation,
            "parent": target_id,
            "source": "predefined_hidden_inventory",
        })
    active_ids = {item.object_id for item in objects}
    observed_holds = set()
    for edge in edge_records:
        if str(edge.get("relation", "")).lower() != "held_by":
            continue
        child, parent = str(edge.get("child", "")), str(edge.get("parent", ""))
        if child not in active_ids or not parent or edge.get("ambiguous"):
            raise ObservationUnavailable("held_by 관측이 유효하지 않습니다.")
        observed_holds.add((child, parent))
    if len(observed_holds) > 1:
        raise ObservationUnavailable("단일 그리퍼 모델에서 held_by 관측이 여러 개입니다.")
    if observed_holds:
        observed_held = next(iter(observed_holds))[0]
        if held_object_id is not None and held_object_id != observed_held:
            raise ObservationUnavailable("held_by와 별도 holding 입력이 모순됩니다.")
        if any(str(e.get("child", "")) == observed_held and
               str(e.get("relation", "")).lower() in {"on", "in"} for e in edge_records):
            raise ObservationUnavailable("동일 물체에 held_by와 in/on이 함께 관측됩니다.")
        held_object_id = observed_held
    if held_object_id is not None and held_object_id not in active_ids:
        raise ValueError("held object must be an active scene object")
    if held_object_id is not None:
        held = next(item for item in objects if item.object_id == held_object_id)
        if not held.movable:
            raise ValueError("held object must be movable")
    active_goals, suspended_goals = _ground_goals(config, objects, goal_object_bindings)
    spatial_facts = _spatial_facts(augmented_edges, active_ids, held_object_id)
    openable_ids = frozenset(
        _unique_id_for_label(objects, label, "openable receptacle")
        for label in config.openable_receptacles
    )
    records_by_id: dict[str, Mapping[str, object]] = {}
    for record in (*all_movable_records, *structure_records):
        raw_id = _record_value(record, "object_id", "id")
        if isinstance(raw_id, str) and raw_id in active_ids:
            records_by_id[raw_id] = record
    door_states: dict[str, DoorState] = {}
    overrides = dict(door_state_overrides or {})
    for object_id in openable_ids:
        observed_state = _door_state_from_record(records_by_id.get(object_id, {}))
        raw_state = (
            overrides.get(object_id) if observed_state is None else observed_state
        )
        if raw_state is None or str(raw_state).strip().lower() == "unknown":
            continue
        door_states[object_id] = _normalise_door_state(
            raw_state, f"door state for {object_id!r}"
        )
    state_goals = tuple(
        GroundedStateGoal(
            object_id=_unique_id_for_label(
                objects, goal.object_label, "state goal"
            ),
            object_label=goal.object_label,
            state=goal.state,
        )
        for goal in config.state_goals
    )

    initial_plan = []
    for action in config.initial_plan:
        object_id = _unique_id_for_label(
            objects, action.object_label, "initial action object"
        )
        target_id = (
            None
            if action.target_label is None
            else _unique_id_for_label(
                objects, action.target_label, "initial action target"
            )
        )
        initial_plan.append(GroundedInitialAction(
            action.action, object_id, target_id
        ))

    symbols = {
        item.object_id: object_id_to_pddl_symbol(item.object_id)
        for item in objects
    }
    lines = [
        f"(define (problem pvsg-{config.scene_id})",
        f"  (:domain {'pvsg-move' if config.action_mode == 'move' else 'pvsg-pick-place'})",
        "",
        "  (:objects",
    ]
    lines.extend(f"    {symbols[item.object_id]}" for item in objects)
    lines.extend(["  )", "", "  (:init"])
    if config.action_mode == "move":
        pass  # Manual movement has no robot hand predicates.
    elif held_object_id is None:
        lines.append("    (hand-empty)")
    else:
        lines.append(f"    (holding {symbols[held_object_id]})")
    lines.extend(
        f"    (movable {symbols[item.object_id]})"
        for item in objects if item.movable
    )
    lines.extend(
        f"    (available {symbols[item.object_id]})"
        for item in objects if item.movable
    )
    lines.extend(
        f"    (openable {symbols[object_id]})"
        for object_id in sorted(openable_ids)
    )
    lines.extend(
        f"    ({state} {symbols[object_id]})"
        for object_id, state in sorted(door_states.items())
    )
    capability_map = dict(config.receptacle_capabilities)
    for item in objects:
        for relation in sorted(capability_map.get(item.label, ())):
            lines.append(
                f"    (can-place-{relation} {symbols[item.object_id]})"
            )
    lines.extend(
        f"    ({relation} {symbols[child]} {symbols[parent]})"
        for child, relation, parent in spatial_facts
    )
    if config.goal_order == "listed":
        for index, goal in enumerate(active_goals):
            child, target = symbols[goal.object_id], symbols[goal.target_id]
            lines.append(f"    (goal-{goal.relation} {child} {target})")
            if (goal.object_id, goal.relation, goal.target_id) in spatial_facts:
                lines.append(f"    (goal-satisfied {child})")
            for earlier in active_goals[:index]:
                lines.append(f"    (priority-before {symbols[earlier.object_id]} {child})")
    lines.extend(["  )", "", "  (:goal", "    (and"])
    lines.extend(
        f"      ({goal.relation} {symbols[goal.object_id]} "
        f"{symbols[goal.target_id]})"
        for goal in active_goals
    )
    lines.extend(
        f"      ({goal.state} {symbols[goal.object_id]})"
        for goal in state_goals
    )
    if config.action_mode == "pick_place":
        lines.append("      (hand-empty)")
    lines.extend(["    )", "  )", ")", ""])
    capabilities = tuple(
        (item.object_id, capability_map[item.label])
        for item in objects if item.label in capability_map
    )
    return PlanningProblem(
        pddl="\n".join(lines),
        active_goals=active_goals,
        suspended_goals=suspended_goals,
        objects=tuple((item.object_id, item.label) for item in objects),
        movable_object_ids=frozenset(
            item.object_id for item in objects if item.movable
        ),
        placeholder_object_ids=frozenset(
            hidden.object_id for hidden in active_hidden
        ),
        capabilities=capabilities,
        spatial_facts=spatial_facts,
        held_object_id=held_object_id,
        openable_object_ids=openable_ids,
        door_states=tuple(sorted(door_states.items())),
        state_goals=state_goals,
        initial_plan=tuple(initial_plan),
        goal_order=config.goal_order,
        action_mode=config.action_mode,
    )
