"""Bounded planner tool choices; goals and PDDL remain owned by the system."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .fast_downward import PlanAction, ValidationReport
from .problem_builder import PlanningProblem


@dataclass(frozen=True)
class PlanningReview:
    problem: PlanningProblem
    remaining_actions: tuple[PlanAction, ...]
    checkpoint_reason: str
    initializing: bool
    replan_reasons: tuple[str, ...] = ()
    details: tuple[str, ...] = ()
    validation_report: ValidationReport | None = None


@dataclass(frozen=True)
class ControllerChoice:
    tool: str
    reason: str

    def __post_init__(self):
        if self.tool not in {'continue_plan', 'solve_pddl'}:
            raise ValueError('Unknown planner controller tool')
        if not isinstance(self.reason, str) or not self.reason.strip() or len(self.reason) > 500:
            raise ValueError('Planner controller reason must be 1–500 characters')


PlanningController = Callable[[PlanningReview], ControllerChoice]
