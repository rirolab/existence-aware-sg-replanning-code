"""Goals the LLM defines from the instruction (v3): parsing, checking and voting.

Only the LLM's goals drive planning, checking and feedback. The predefined goals of the task
configuration are used for nothing but scoring on ground truth.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
import re

from ..model import GoalSpec, StateGoalSpec, TaskPlanningConfig
from .scene import Scene


def norm(name):
    return " ".join(str(name or "").strip().lower().split())


@dataclass(frozen=True)
class GoalSet:
    """Ordered object goals (object, relation, target) and door goals (container, state)."""

    goals: tuple
    door_goals: tuple

    def key(self):
        return self.goals, tuple(sorted(self.door_goals))

    def text(self):
        """Goals as shown to the LLM: "pink plate in silver sink", "compact refrigerator closed"."""
        return ["%s %s %s" % g for g in self.goals] + ["%s %s" % d for d in self.door_goals]

    def config(self, base: TaskPlanningConfig) -> TaskPlanningConfig:
        """The task configuration with these goals in place of the predefined ones (ordered)."""
        return replace(base, goals=tuple(GoalSpec(o, r, t) for o, r, t in self.goals),
                       state_goals=tuple(StateGoalSpec(c, s) for c, s in self.door_goals),
                       goal_order="listed", initially_absent_objects=(), initial_hidden_objects=(),
                       initial_plan=())

    def rows(self):
        return self.text()


def split_relation(text, relations, places):
    """ "pink plate in silver sink" -> ("pink plate", "in", "silver sink"); the target must be one of places.

    Names may contain " on " or " in " only in principle; the split whose right side is a known place wins.
    """
    pattern = r" (%s) " % "|".join(relations)
    splits = [(text[:m.start()], m.group(1), text[m.end():]) for m in re.finditer(pattern, text)]
    for obj, relation, target in splits:
        if obj and target in places:
            return obj, relation, target
    return splits[-1] if splits else None


def parse_goals(data, scene: Scene, base: TaskPlanningConfig, instruction: str):
    """(GoalSet, []) or (None, problems) for the goals of one initial-plan answer.

    A goal object must be in the scene or named in the instruction; a target must be in the scene or
    named in the instruction and allow the relation; a door goal needs a container with a door.
    """
    words = " %s " % " ".join(re.sub(r"[^a-z0-9 ]", " ", norm(instruction)).split())
    known = set(scene.objects) | set(scene.structures)
    named = lambda name: name in known or " %s " % name in words
    problems, goals, doors = [], [], []
    openable = set(base.openable_receptacles)
    for raw in data.get("goals") or ():
        text = norm(raw)
        door = re.match(r"^(.+) (open|closed)$", text)
        if door and door.group(1) in openable:
            doors.append((door.group(1), door.group(2)))
            continue
        parts = split_relation(text, ("on", "in"), {n for n in known | set(base.openable_receptacles)} | {
            label for label, _ in base.receptacle_capabilities})
        if parts is None:
            problems.append("Goal %r is not written as \"object on target\", \"object in target\" or "
                            "\"container open/closed\"." % raw)
            continue
        for name in (parts[0], parts[2]):
            if not named(name):
                problems.append("Goal %s: %s is neither in the scene nor named in the instruction." % (text, name))
        goals.append(parts)
    if not goals:
        problems.append("Write at least one goal.")
    if problems:
        return None, problems
    goal_set = GoalSet(tuple(goals), tuple(doors))
    try:
        goal_set.config(base)
    except ValueError as error:  # duplicate object, target without that relation, door goal on a doorless place
        return None, ["The goals cannot be used: %s." % error]
    return goal_set, []


def vote_goals(candidates):
    """candidates: [(sample_index, temperature, GoalSet)] -> (GoalSet, table). Ties: lower temperature."""
    counts = Counter(c[2].key() for c in candidates)
    ranked = sorted(candidates, key=lambda c: (-counts[c[2].key()], c[1], c[0]))
    chosen = ranked[0][2]
    return chosen, {"groups": sorted(counts.values(), reverse=True), "chosen_votes": counts[chosen.key()],
                    "valid": len(candidates)}
