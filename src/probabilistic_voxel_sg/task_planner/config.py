"""Load deterministic task-planner configuration without model inference."""

from __future__ import annotations

from pathlib import Path

from .model import (
    GoalSpec,
    HiddenObjectSpec,
    InitialActionSpec,
    StateGoalSpec,
    TaskPlanningConfig,
)


def load_task_planning_config(path: str | Path) -> TaskPlanningConfig:
    """Load and validate receptacle capabilities and predefined master goals."""

    try:
        import yaml
    except ImportError as error:  # pragma: no cover - deployment dependency
        raise ImportError("PyYAML is required for task planner config") from error

    class PlannerConfigLoader(yaml.SafeLoader):
        """Keep YAML 1.1 words such as ``on`` as planner relation strings."""

    PlannerConfigLoader.yaml_implicit_resolvers = {
        key: [
            resolver
            for resolver in resolvers
            if resolver[0] != "tag:yaml.org,2002:bool"
        ]
        for key, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
    }
    payload = yaml.load(
        Path(path).read_text(encoding="utf-8"), Loader=PlannerConfigLoader
    )
    if not isinstance(payload, dict) or not isinstance(
        payload.get("task_planner"), dict
    ):
        raise ValueError("planner config must contain task_planner")
    values = payload["task_planner"]
    capabilities = values.get("receptacle_capabilities")
    goals = values.get("goals")
    openable_receptacles = values.get("openable_receptacles", [])
    state_goals = values.get("state_goals", [])
    initial_plan = values.get("initial_plan", [])
    initial_hidden_objects = values.get("initial_hidden_objects", [])
    initially_absent_objects = values.get("initially_absent_objects", [])
    monitor = values.get("monitor", {})
    if not isinstance(capabilities, dict):
        raise ValueError("receptacle_capabilities must be a mapping")
    if not isinstance(goals, list):
        raise ValueError("goals must be a list")
    if not isinstance(monitor, dict):
        raise ValueError("monitor must be a mapping")
    if not isinstance(openable_receptacles, list):
        raise ValueError("openable_receptacles must be a list")
    if not isinstance(state_goals, list):
        raise ValueError("state_goals must be a list")
    if not isinstance(initial_plan, list):
        raise ValueError("initial_plan must be a list")
    if not isinstance(initial_hidden_objects, list):
        raise ValueError("initial_hidden_objects must be a list")
    if not isinstance(initially_absent_objects, list):
        raise ValueError("initially_absent_objects must be a list")
    unknown_monitor_keys = set(monitor) - {
        "confirmation_frames", "initial_state_requirement"
    }
    if unknown_monitor_keys:
        raise ValueError(
            f"unknown monitor settings: {sorted(unknown_monitor_keys)!r}"
        )

    capability_records = []
    for label, relations in capabilities.items():
        if not isinstance(relations, list):
            raise ValueError(f"capabilities for {label!r} must be a list")
        capability_records.append((label, frozenset(relations)))

    goal_records = []
    for index, goal in enumerate(goals):
        if not isinstance(goal, dict) or set(goal) != {
            "object", "relation", "target"
        }:
            raise ValueError(
                f"goal {index} must contain only object, relation, and target"
            )
        goal_records.append(GoalSpec(
            object_label=goal["object"],
            relation=goal["relation"],
            target_label=goal["target"],
        ))

    state_goal_records = []
    for index, goal in enumerate(state_goals):
        if not isinstance(goal, dict) or set(goal) != {"object", "state"}:
            raise ValueError(
                f"state goal {index} must contain only object and state"
            )
        state_goal_records.append(StateGoalSpec(
            object_label=goal["object"], state=goal["state"]
        ))

    initial_action_records = []
    for index, action in enumerate(initial_plan):
        if not isinstance(action, dict):
            raise ValueError(f"initial action {index} must be a mapping")
        unknown = set(action) - {"action", "object", "target"}
        if unknown or not {"action", "object"}.issubset(action):
            raise ValueError(
                f"initial action {index} has invalid fields: {sorted(unknown)!r}"
            )
        initial_action_records.append(InitialActionSpec(
            action=action["action"],
            object_label=action["object"],
            target_label=action.get("target"),
        ))

    hidden_object_records = []
    for index, hidden in enumerate(initial_hidden_objects):
        if not isinstance(hidden, dict) or set(hidden) != {
            "object_id", "label", "relation", "target"
        }:
            raise ValueError(
                f"hidden object {index} must contain only object_id, label, "
                "relation, and target"
            )
        hidden_object_records.append(HiddenObjectSpec(
            object_id=hidden["object_id"],
            label=hidden["label"],
            relation=hidden["relation"],
            target_label=hidden["target"],
        ))

    return TaskPlanningConfig(
        scene_id=values.get("scene_id"),
        receptacle_capabilities=tuple(capability_records),
        goals=tuple(goal_records),
        openable_receptacles=tuple(openable_receptacles),
        state_goals=tuple(state_goal_records),
        initial_plan=tuple(initial_action_records),
        initial_hidden_objects=tuple(hidden_object_records),
        initially_absent_objects=tuple(initially_absent_objects),
        goal_order=values.get("goal_order", "unordered"),
        action_mode=values.get("action_mode", "pick_place"),
        goal_matching=values.get("goal_matching", "instance"),
        confirmation_frames=monitor.get("confirmation_frames", 3),
        initial_state_requirement=monitor.get(
            "initial_state_requirement", "all_goals_unsatisfied"
        ),
    )
