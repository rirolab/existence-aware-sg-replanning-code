"""Prompts, messages and answer schemas of the LLM replanner (overview: README.md, LLM replanner).

The prompt texts live in configs/llm_replanner/prompts.yaml so they can be reviewed and edited as plain
text; LLM_REPLANNER_PROMPTS points to another file. The user message is one JSON object whose fields
the system prompts name in plain words (scene, removed, assumptions, ...). The JSON schemas below fix the
answer format; their property order is the generation order.
"""
import json
import os
from pathlib import Path

import yaml

PROMPTS_PATH = Path(os.environ.get("LLM_REPLANNER_PROMPTS")
                    or Path(__file__).resolve().parents[4] / "configs/llm_replanner/prompts.yaml")
_TEXT = yaml.safe_load(PROMPTS_PATH.read_text(encoding="utf-8"))
PLAN_SYSTEM = _TEXT["plan_system"].replace("{skills}", _TEXT["skills"])
MONITOR_SYSTEM = _TEXT["monitor_system"].replace("{skills}", _TEXT["skills"])
SETTLING_NOTE = " " + _TEXT["settling_note"]
INITIAL_REQUEST = _TEXT["initial_request"]
REPLAN_REQUEST = _TEXT["replan_request"]
RETRY_REQUEST = _TEXT["retry_request"]
MONITOR_REQUEST = _TEXT["monitor_request"]
MONITOR_REPEAT = _TEXT["monitor_repeat"]

SKILLS = ["pick-up", "place-on", "place-in", "open", "close"]

# Compact answers: every item is one short string, constrained by a pattern (names: lowercase words).
NAME = r"[a-z0-9][a-z0-9 -]*[a-z0-9]"
STEP_PATTERN = r"^(?:(?:pick-up|open|close)\(%s\)|(?:place-on|place-in)\(%s, %s\))$" % (NAME, NAME, NAME)
GOAL_PATTERN = r"^(?:%s (?:on|in) %s|%s (?:open|closed))$" % (NAME, NAME, NAME)
ASSUMPTION_PATTERN = r"^%s in %s$" % (NAME, NAME)
NAME_PATTERN = r"^%s$" % NAME


def _strings(pattern, most=40):
    return {"type": "array", "items": {"type": "string", "pattern": pattern}, "maxItems": most}


# Initial plan: the LLM defines the goals first, then plans.
INITIAL_SCHEMA = {
    "type": "object",
    "properties": {"goals": _strings(GOAL_PATTERN), "assumptions": _strings(ASSUMPTION_PATTERN),
                   "unreachable": _strings(NAME_PATTERN), "plan": _strings(STEP_PATTERN)},
    "required": ["goals", "assumptions", "unreachable", "plan"],
    "additionalProperties": False,
}

# Replanning and retries once the goals are fixed: the plan only.
PLAN_SCHEMA = {
    "type": "object",
    "properties": {"assumptions": _strings(ASSUMPTION_PATTERN), "unreachable": _strings(NAME_PATTERN),
                   "plan": _strings(STEP_PATTERN)},
    "required": ["assumptions", "unreachable", "plan"],
    "additionalProperties": False,
}

MONITOR_SCHEMA = {
    "type": "object",
    "properties": {
        # Goals whose object or target is not in the scene: no plan can reach them, so they never count as missing.
        "unreachable": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "unfinished": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        # Every remaining step with "ok" or the failing condition: the plan is executed before goals are judged.
        "trace": {"type": "array", "items": {"type": "string", "maxLength": 160}, "maxItems": 40},
        "missing": {"type": "array", "items": {"type": "string"}, "maxItems": 20},
        "decision": {"type": "string", "enum": ["KEEP", "REPLAN"]},
        "reason": {"type": "string", "maxLength": 150},  # one short sentence, not a place to keep thinking
    },
    "required": ["unreachable", "unfinished", "trace", "missing", "decision", "reason"],
    "additionalProperties": False,
}


def _with_note(text, anchor, name):
    if anchor not in text:
        raise ValueError("--settling-grace needs the sentence %r in %s of %s" % (anchor, name, PROMPTS_PATH))
    return text.replace(anchor, anchor + SETTLING_NOTE)


def plan_system(settling=False):
    """System prompt for planning; settling adds the just-opened container note (option, default off)."""
    return _with_note(PLAN_SYSTEM, "but it sees everything inside an open one.", "plan_system") if settling else PLAN_SYSTEM


def monitor_system(settling=False):
    return (_with_note(MONITOR_SYSTEM, "but it sees everything inside an open one.", "monitor_system")
            if settling else MONITOR_SYSTEM)


def step_text(action):
    """PlanAction -> "pick-up(pink plate)", "place-in(pink plate, silver sink)"."""
    return "%s(%s)" % (action.action, ", ".join(x for x in (action.object_id, action.reference_id) if x))


def plan_steps(actions):
    return [step_text(a) for a in actions]


def assumption_rows(assumptions):
    return ["%s in %s" % (o, c) for o, c in assumptions]


def dumps(data):
    return json.dumps(data, ensure_ascii=False)


def plan_message(mode, instruction, scene_json, inspected, uninspected, opened=(), gone=(), *, executed=(),
                 previous_plan=(), replan_reason=None, previous_answer=None, feedback=None, goals=None):
    """User message for an initial plan, a replan, or a retry (feedback given).

    goals: the fixed goal texts once they are decided (replanning, and retries after the goal vote).
    Which containers were looked into is not stated: the checker rejects assumptions inside them and its
    feedback says why.
    """
    message = {"instruction": instruction}
    if goals:
        message["goals"] = list(goals)
    message["scene"] = scene_json
    if gone:
        message["removed"] = sorted(gone)
    if mode == "replan":
        message.update(executed=plan_steps(executed), previous_plan=plan_steps(previous_plan))
        if replan_reason:
            message["issue"] = replan_reason
    if feedback:
        message.update(previous_answer=previous_answer, feedback=list(feedback), request=RETRY_REQUEST)
    else:
        message["request"] = INITIAL_REQUEST if mode == "initial_plan" else REPLAN_REQUEST
    return dumps(message)


def names_not_in_scene(goal_rows, scene_json, gone):
    """Objects and targets named by the goals (object, relation, target) that are neither in the scene
    (assumed objects included) nor listed as removed, in goal order."""
    present = ({o["name"] for o in scene_json["objects"]} | {p["name"] for p in scene_json["places"]} | set(gone)
               | ({scene_json["holding"]} if scene_json.get("holding") else set()))
    names = []
    for obj, _, target in goal_rows:
        for name in (obj, target):
            if name not in present and name not in names:
                names.append(name)
    return names


def monitor_message(instruction, goal_rows, door_goals, scene_json, gone, executed, remaining):
    """Monitoring user message, given twice (prompt repetition).

    goal_rows: the LLM goals (object, relation, target); door_goals: (container, state). A goal whose object or
    target is removed or not in the scene is shown apart under suspended_goals (no plan can reach it; the PDDL
    problem suspends it the same way), and the missing names are listed under not_in_scene."""
    absent = names_not_in_scene(goal_rows, scene_json, gone)
    unavailable = set(absent) | set(gone)
    suspended = [g for g in goal_rows if g[0] in unavailable or g[2] in unavailable]
    message = {"instruction": instruction,
               "goals": ["%s %s %s" % g for g in goal_rows if g not in suspended] + ["%s %s" % d for d in door_goals]}
    if suspended:
        message["suspended_goals"] = ["%s %s %s" % g for g in suspended]
    message["scene"] = scene_json
    if gone:
        message["removed"] = sorted(gone)
    if absent:
        message["not_in_scene"] = absent
    message.update(executed=plan_steps(executed), remaining_plan=plan_steps(remaining), request=MONITOR_REQUEST)
    text = dumps(message)
    return "%s\n\n%s\n%s" % (text, MONITOR_REPEAT, text)
