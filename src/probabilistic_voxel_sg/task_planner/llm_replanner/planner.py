"""LLMReplanner (v3): the LLM defines the goals, plans, monitors and replans; PDDL only checks.

Initial plan: K answers each define goals and a plan. The goal sets vote first (fixed for the episode);
every plan is then checked against the winning goals (preconditions, effects, goal order, end states),
and the valid plans vote. Checkpoints: K monitor answers vote KEEP/REPLAN; a KEEP is checked against the
goals as well and turns into REPLAN when the remaining plan fails. Replanning keeps the goals.
The predefined goals of the task configuration are never used here (only for scoring on GT).
"""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from ..fast_downward import PlanValidationError, validate_plan
from ..model import TaskPlanningConfig
from . import prompts
from .check import active_assumptions, assumed_problem, check_answer, failure_sentence
from .client import ChatClient
from .goals import parse_goals, vote_goals
from .scene import Scene
from .vote import vote_decisions, vote_plans


def spread_temperatures(samples, low=0.2, high=1.0):
    """K temperatures evenly spread over [low, high]."""
    if samples == 1:
        return (low,)
    return tuple(round(low + (high - low) * i / (samples - 1), 4) for i in range(samples))


@dataclass(frozen=True)
class ReplannerSettings:
    temperatures: tuple = (0.2, 0.5, 0.7, 0.9, 1.0)
    max_rounds: int = 3
    seed: int = 0
    # Just-opened containers may still hide unregistered objects (option; 11-17 default off).
    settling_grace: bool = False
    monitor_max_tokens: int = 640  # the answer carries a trace line per remaining step


@dataclass
class PlanState:
    actions: tuple = ()
    assumptions: tuple = ()
    has_plan: bool = False


def _format_feedback(row):
    if "max_tokens" in (row["error"] or ""):
        return ["The answer was too long and was cut off. Write a shorter answer."]
    return ["The answer was not valid JSON."]


class LLMReplanner:
    """Holds the goals and the current plan of one episode. IDs are labels (evaluation-2 snapshots).

    config: the task configuration, used only for the scene's affordances (which places support on/in,
    which have doors). Its predefined goals are ignored; the goals come from the LLM.
    """

    def __init__(self, client: ChatClient, instruction: str, config: TaskPlanningConfig,
                 settings: ReplannerSettings = ReplannerSettings()):
        self.client, self.instruction, self.config, self.settings = client, instruction, config, settings
        self.goal_set = None      # GoalSet decided by the goal vote of the initial plan
        self.goal_config = None   # config with the LLM's goals in place of the predefined ones
        self.state = PlanState()
        self.calls = 0
        self.seen = set()  # every movable label observed so far (checkpoints and frames in between)

    def gone(self, scene: Scene):
        """Objects seen earlier that are no longer in the scene graph: removed."""
        return frozenset(self.seen - set(scene.objects))

    # -- helpers ---------------------------------------------------------------------------------------
    def _seed(self):
        self.calls += 1
        return self.settings.seed * 100003 + self.calls * 101

    def _sample(self, system, users, schema, name, max_tokens=None):
        """users: one user message per temperature (the same text, or per-sample retry text)."""
        base = self._seed()
        jobs = [(system, user, schema, name, t, base + i) + ((max_tokens,) if max_tokens else ())
                for i, (t, user) in enumerate(zip(self.settings.temperatures, users))]
        return self.client.many(jobs)

    def _sample_row(self, row, result, feedback):
        return {"temperature": row["temperature"], "seed": row["seed"], "seconds": row["seconds"],
                "error": row["error"], "answer": row["data"], "reasoning_chars": len(row["reasoning"] or ""),
                "usage": row.get("usage"), "valid": bool(result and result.valid),
                "content": (row["content"] or "")[:3000] if row["data"] is None else None,
                "failure_kind": None if result is None else result.failure_kind, "feedback": feedback}

    # -- planning --------------------------------------------------------------------------------------
    def make_plan(self, mode, scene: Scene, inspected, *, executed=(), replan_reason=None):
        """Sample, (decide goals,) check, retry with feedback, vote. Updates the held plan when valid."""
        started = perf_counter()
        gone = self.gone(scene)
        carried = active_assumptions(self.state.assumptions, scene, self.config, inspected, gone)
        scene_json = scene.prompt_json(self.config, assumed=carried)
        context = dict(executed=executed, previous_plan=self.state.actions, replan_reason=replan_reason)

        def message(**retry):
            goals = self.goal_set.text() if self.goal_set is not None else None
            return prompts.plan_message(mode, self.instruction, scene_json, inspected, (), (), gone,
                                        goals=goals, **context, **retry)

        users = [message()] * len(self.settings.temperatures)
        record = {"stage": mode, "rounds": []}
        for round_index in range(self.settings.max_rounds):
            schema = prompts.PLAN_SCHEMA if self.goal_set is not None else prompts.INITIAL_SCHEMA
            rows = self._sample(prompts.plan_system(self.settings.settling_grace), users, schema, "robot_plan")
            round_record = {}
            goal_problems = {}
            if self.goal_set is None:  # the goal vote: once per episode, over every answer with usable goals
                candidates = []
                for index, row in enumerate(rows):
                    if row["data"] is None:
                        continue
                    goal_set, problems = parse_goals(row["data"], scene, self.config, self.instruction)
                    if goal_set is None:
                        goal_problems[index] = problems
                    else:
                        candidates.append((index, row["temperature"], goal_set))
                if candidates:
                    self.goal_set, table = vote_goals(candidates)
                    self.goal_config = self.goal_set.config(self.config)
                    round_record["goal_vote"] = table
                    record["goals"] = self.goal_set.text()
            samples, valid, next_users = [], [], []
            for index, row in enumerate(rows):
                result = None
                if row["error"] or row["data"] is None:
                    feedback = _format_feedback(row)
                elif self.goal_set is None:
                    feedback = goal_problems.get(index, ["No answer had usable goals."])
                else:
                    result = check_answer(row["data"], scene, self.goal_config, inspected, gone, carried)
                    feedback = result.feedback
                    if result.valid:
                        valid.append((index, row["temperature"], result))
                samples.append(self._sample_row(row, result, feedback))
                next_users.append(users[index] if result is not None and result.valid else None)
            round_record.update(samples=samples, valid=len(valid))
            record["rounds"].append(round_record)
            if valid:
                (index, temperature, chosen), table = vote_plans(valid)
                self.state = PlanState(chosen.actions, chosen.assumptions, True)
                record.update(ok=True, vote=table, chosen_sample=index, chosen_round=round_index,
                              plan=prompts.plan_steps(chosen.actions), assumptions=prompts.assumption_rows(chosen.assumptions),
                              unreachable=list(chosen.unreachable), seconds=round(perf_counter() - started, 2))
                return record
            # Retry: every sample gets its own previous answer and feedback (and the goals once fixed).
            users = [user or message(previous_answer=row["data"] if row["data"] is not None else row["content"],
                                     feedback=sample["feedback"])
                     for user, row, sample in zip(next_users, rows, samples)]
        self.state = PlanState((), self.state.assumptions, False)
        record.update(ok=False, plan=[], assumptions=[], seconds=round(perf_counter() - started, 2))
        return record

    def monitor(self, scene: Scene, inspected, executed=()):
        """K monitor answers vote; a KEEP is then checked against the goals (PDDL) before it is kept."""
        started = perf_counter()
        gone = self.gone(scene)
        carried = active_assumptions(self.state.assumptions, scene, self.config, inspected, gone)
        scene_json = scene.prompt_json(self.config, assumed=carried)
        user = prompts.monitor_message(self.instruction, self.goal_set.goals, self.goal_set.door_goals, scene_json,
                                       gone, executed, self.state.actions)
        # A monitor answer is a few hundred tokens; a sample that starts repeating its lists must not hold up the vote.
        rows = self._sample(prompts.monitor_system(self.settings.settling_grace), [user] * len(self.settings.temperatures),
                            prompts.MONITOR_SCHEMA, "monitor_decision", max_tokens=self.settings.monitor_max_tokens)
        decisions = [None if r["data"] is None else r["data"].get("decision") for r in rows]
        decision, counts = vote_decisions(decisions)
        reasons = [r["data"].get("reason", "") for r in rows
                   if r["data"] is not None and r["data"].get("decision") == decision]
        record = {"stage": "monitor", "decision": decision, "votes": counts, "reason": reasons[0] if reasons else "",
                  "samples": [{"temperature": r["temperature"], "seed": r["seed"], "seconds": r["seconds"],
                               "error": r["error"], "answer": r["data"], "reasoning_chars": len(r["reasoning"] or ""),
                               "usage": r.get("usage"),
                               "content": (r["content"] or "")[:3000] if r["data"] is None else None} for r in rows]}
        # The held plan is checked against the LLM goals after every vote: a KEEP is kept only when it passes;
        # on a REPLAN vote the result is only recorded (a REPLAN while the plan is still valid is unnecessary).
        problem = None
        try:
            problem = assumed_problem(scene, self.goal_config, self.state.assumptions, inspected, gone)
            validate_plan(problem, self.state.actions)
            valid, why, feedback = True, "", ""
        except PlanValidationError as error:
            feedback = failure_sentence(error, problem)
            valid, why = False, "The plan checker rejected the remaining plan. " + feedback
        except ValueError as error:
            valid, why, feedback = False, "The remaining plan cannot be checked: %s." % error, str(error)
        if decision == "KEEP":
            if valid:
                record["keep_check"] = {"valid": True}
            else:
                record.update(decision="REPLAN", reason=why, keep_check={"valid": False, "feedback": feedback})
        else:
            record["held_check"] = {"valid": valid}
        record["seconds"] = round(perf_counter() - started, 2)
        return record

    def checkpoint(self, scene: Scene, inspected, executed=(), observed=()):
        """One checkpoint: initial plan, or monitor then (if REPLAN) replan. Returns step records.

        observed: movable labels perceived between the previous checkpoint and this one.
        """
        self.seen |= set(observed) | set(scene.objects)
        if self.goal_set is None:  # no goals yet (first checkpoint, or no usable goals so far)
            return "INITIAL_PLAN", [self.make_plan("initial_plan", scene, inspected)]
        if not self.state.has_plan:  # the last attempt produced no plan: plan again directly
            return "REPLAN", [self.make_plan("replan", scene, inspected, executed=executed,
                                             replan_reason="no executable plan is held")]
        monitor = self.monitor(scene, inspected, executed)
        if monitor["decision"] == "KEEP":
            return "KEEP", [monitor]
        return "REPLAN", [monitor, self.make_plan("replan", scene, inspected, executed=executed,
                                                  replan_reason=monitor["reason"])]
