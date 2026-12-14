"""Check one LLM answer: assumption rules, then symbolic PDDL execution.

Assumptions become the same HiddenObjectSpec placeholders the configured hidden
inventory used, so build_pddl_problem and validate_plan are reused unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import re

from ..fast_downward import PlanAction, PlanValidationError, validate_plan
from ..model import HiddenObjectSpec, TaskPlanningConfig
from ..problem_builder import ObservationUnavailable, build_pddl_problem
from .scene import Scene

SKILLS = ("pick-up", "place-on", "place-in", "open", "close")


def norm(name):
    return " ".join(str(name or "").strip().lower().split())


@dataclass
class CheckResult:
    valid: bool
    feedback: list = field(default_factory=list)  # sentences for the LLM when invalid
    actions: tuple = ()
    assumptions: tuple = ()  # ((object, container), ...)
    unreachable: tuple = ()
    problem: object = None
    failure_kind: str | None = None


STEP = re.compile(r"^\s*(pick-up|place-on|place-in|open|close)\s*\(\s*([^,()]+?)\s*(?:,\s*([^,()]+?)\s*)?\)\s*$")


def parse_step(text):
    """ "place-in(pink plate, silver sink)" -> PlanAction, or ValueError."""
    match = STEP.match(str(text).lower())
    if not match:
        raise ValueError("%r is not written as skill(object) or skill(object, target)" % text)
    skill, obj, target = match.group(1), norm(match.group(2)), norm(match.group(3)) or None
    if skill.startswith("place") and target is None:
        raise ValueError("%s needs a target" % text)
    if not skill.startswith("place") and target is not None:
        raise ValueError("%s takes one object" % text)
    return PlanAction(skill, obj, target)


def parse_assumption(text):
    """ "orange carrot in compact refrigerator" -> ("orange carrot", "compact refrigerator")."""
    text = norm(text)
    if " in " not in text:
        raise ValueError("assumption %r is not written as \"object in container\"" % text)
    obj, container = text.rsplit(" in ", 1)
    return obj, container


def parse_answer(data):
    """LLM JSON -> (assumptions, unreachable, actions) or raise ValueError."""
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    assumptions = tuple(parse_assumption(a) for a in data.get("assumptions") or ())
    unreachable = tuple(norm(u) for u in data.get("unreachable") or ())
    actions = tuple(parse_step(step) for step in data.get("plan") or ())
    return assumptions, unreachable, actions


def action_text(action):
    return "%s(%s)" % (action.action, ", ".join(x for x in (action.object_id, action.reference_id) if x))


def hand_text(text):
    if text.endswith(" held_by right gripper"):
        return "the hand holds " + text[:-len(" held_by right gripper")]
    return text.replace("right gripper is empty", "the hand is empty").replace("right gripper holds", "the hand holds")


def failure_sentence(error, problem=None):
    failure = error.report.failure if error.report else None
    if failure is None:
        return str(error)
    if failure.kind == "goal_unsatisfied":
        return "After the plan, this goal is not reached: %s (now: %s)." % (failure.expected, failure.observed)
    if failure.kind == "state_goal_unsatisfied":
        target, state = failure.expected.rsplit(" is ", 1)
        return "After the plan, %s must be %s, but it is %s." % (target, state, failure.observed.rsplit(" is ", 1)[-1])
    if failure.kind == "hand_not_empty_final":
        return "The plan ends with an object still in the hand. The hand must be empty at the end."
    if failure.kind == "goal_priority":
        earlier = failure.expected.split("goal for ", 1)[-1].split(" is satisfied before ", 1)[0]
        goal = next((g for g in (problem.active_goals if problem else ()) if g.object_id == earlier), None)
        part = "%s %s %s" % (goal.object_label, goal.relation, goal.target_label) if goal else earlier
        return "Step %d %s: the goal order requires this goal first: %s." % (failure.step, action_text(failure.action), part)
    if failure.kind in ("object_missing", "target_missing"):
        return ("Step %d %s: %s is not in the scene or in your assumptions. Use the exact names from the scene, "
                "or assume the object inside a container the robot cannot see into." % (
                    failure.step, action_text(failure.action), failure.expected.replace(" exists", "")))
    return "Step %d %s: requires that %s, but %s." % (
        failure.step, action_text(failure.action), hand_text(failure.expected), hand_text(failure.observed))


def check_assumptions(assumptions, scene: Scene, config: TaskPlanningConfig, inspected, gone=frozenset()):
    problems = []
    visible = set(scene.objects) | set(scene.structures)
    containers = set(scene.assumable_containers(inspected, config))
    seen = set()
    for obj, container in assumptions:
        if not obj or not container:
            problems.append("Each assumption needs both an object and a container.")
        elif obj in visible:
            problems.append("Assumption rejected: %s is in the scene, so use its observed location." % obj)
        elif obj in gone:
            problems.append("Assumption rejected: %s was removed, so it cannot be assumed anywhere." % obj)
        elif obj in seen:
            problems.append("Assumption rejected: %s is assumed more than once." % obj)
        elif container in inspected and container not in containers:
            problems.append("Assumption rejected: the robot has already looked into %s and did not find %s "
                            "there." % (container, obj))
        elif container not in set(scene.structures) | set(scene.objects):
            problems.append("Assumption rejected: %s is not in the scene." % container)
        elif container not in containers:
            problems.append("Assumption rejected: %s has no closed door, so the robot sees everything there." % container)
        seen.add(obj)
    return problems


def unaddressed_goals(problem, assumptions, unreachable, scene, config, inspected, gone=frozenset()):
    """Goal objects that are neither visible, assumed nor declared unreachable while a container may hide them."""
    if not scene.assumable_containers(inspected, config):
        return []
    assumed = {o for o, _ in assumptions}
    missing = []
    for item in problem.suspended_goals:
        label = item.goal.object_label
        if (item.reason == "missing_object" and label not in assumed and label not in unreachable
                and label not in gone and label not in missing):
            missing.append(label)
    return missing


def active_assumptions(assumptions, scene: Scene, config: TaskPlanningConfig, inspected, gone=frozenset()):
    """Assumptions still in effect: the object is not seen or removed and its container is still closed and
    never looked into. Once the container is opened the scene graph decides."""
    possible = set(scene.assumable_containers(inspected, config))
    return tuple((o, c) for o, c in assumptions if o not in scene.objects and o not in gone and c in possible)


def check_answer(data, scene: Scene, config: TaskPlanningConfig, inspected=frozenset(), gone=frozenset(),
                 carried=()):
    """Validate one answer against the scene the LLM was shown.

    gone: objects seen earlier that are no longer in the scene graph (removed); never assumable.
    carried: assumptions still in effect from earlier plans; they are shown in the scene as assumed objects,
    so the answer lists only new ones (a repeated one is ignored).
    """
    try:
        new, unreachable, actions = parse_answer(data)
    except (ValueError, AttributeError, TypeError) as error:
        return CheckResult(False, ["Output format error: %s." % error], failure_kind="format")
    carried_objects = {o for o, _ in carried}
    new = tuple(a for a in new if a[0] not in carried_objects)
    assumptions = tuple(carried) + new
    result = CheckResult(False, [], actions, assumptions, unreachable)
    problems = check_assumptions(new, scene, config, inspected, gone)
    if problems:
        result.feedback, result.failure_kind = problems, "assumption"
        return result
    hidden = tuple(HiddenObjectSpec(obj, obj, "in", container) for obj, container in assumptions)
    try:
        problem = build_pddl_problem(replace(config, initial_hidden_objects=hidden), *scene.records())
    except (ValueError, ObservationUnavailable) as error:
        result.feedback, result.failure_kind = ["The scene and assumptions cannot be planned: %s." % error], "problem"
        return result
    result.problem = problem
    missing = unaddressed_goals(problem, assumptions, unreachable, scene, config, inspected, gone)
    if missing:
        result.feedback = ["The goals need %s, which is not in the scene. Assume it inside a container the robot "
                           "cannot see into and open that container before picking it up, or list it as "
                           "unreachable." % name for name in missing]
        result.failure_kind = "unaddressed_object"
        return result
    try:
        validate_plan(problem, actions)
    except PlanValidationError as error:
        failure = error.report.failure if error.report else None
        result.feedback = [failure_sentence(error, problem)]
        result.failure_kind = failure.kind if failure else "invalid"
        return result
    result.valid = True
    return result


def assumed_problem(scene: Scene, config: TaskPlanningConfig, assumptions, inspected, gone=frozenset()):
    """Planning problem of the held plan at a checkpoint: still-plausible assumptions only."""
    keep = tuple(HiddenObjectSpec(o, o, "in", c) for o, c in active_assumptions(assumptions, scene, config, inspected, gone))
    return build_pddl_problem(replace(config, initial_hidden_objects=keep), *scene.records())
