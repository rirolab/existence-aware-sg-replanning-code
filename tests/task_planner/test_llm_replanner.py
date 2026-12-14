"""LLM replanner (v3): goal vote, assumption rules, PDDL check feedback, voting, retries, KEEP check."""
from dataclasses import replace
import json
from pathlib import Path

from probabilistic_voxel_sg.task_planner.config import load_task_planning_config
from probabilistic_voxel_sg.task_planner.llm_replanner import LLMReplanner, ReplannerSettings, check_answer
from probabilistic_voxel_sg.task_planner.llm_replanner import prompts
from probabilistic_voxel_sg.task_planner.llm_replanner.goals import parse_goals
from probabilistic_voxel_sg.task_planner.llm_replanner.scene import Scene
from probabilistic_voxel_sg.task_planner.llm_replanner.vote import vote_decisions, vote_plans

ROOT = Path(__file__).resolve().parents[2]
CONFIG = replace(load_task_planning_config(ROOT / "configs/planning/eval2_t08.yaml"), initial_hidden_objects=())
FRIDGE = "compact refrigerator"
INSTRUCTION = ("Put the pink plate and the blue bowl in the silver sink. Then store the whole purple onion and the "
               "tomato with stem in the compact refrigerator. Then put the other vegetables (orange carrot, yellow "
               "potato, etc.) on the red cutting board. The compact refrigerator must be closed at the end.")

# T08 at query 0 (ground truth): carrot and potato are inside the closed fridge.
FULL = Scene(
    objects=("red cutting board", "pink plate", "whole purple onion", "tomato with stem", "blue bowl",
             "orange carrot", "yellow potato"),
    structures=("countertop", "black shelf", FRIDGE, "silver sink"),
    relations=(("red cutting board", "on", "countertop"), ("pink plate", "on", "countertop"),
               ("whole purple onion", "on", "black shelf"), ("tomato with stem", "on", "black shelf"),
               ("blue bowl", "on", "black shelf"), ("orange carrot", "in", FRIDGE), ("yellow potato", "in", FRIDGE)),
    door_states={FRIDGE: "closed"})
SCENE = FULL.visible(set(), CONFIG)

GOALS = ["pink plate in silver sink", "blue bowl in silver sink", "whole purple onion in " + FRIDGE,
         "tomato with stem in " + FRIDGE, "orange carrot on red cutting board", "yellow potato on red cutting board"]
DOORS = [FRIDGE + " closed"]


def step(skill, obj, target=""):
    return "%s(%s)" % (skill, obj + (", " + target if target else ""))


GOOD_PLAN = [
    step("pick-up", "pink plate"), step("place-in", "pink plate", "silver sink"),
    step("pick-up", "blue bowl"), step("place-in", "blue bowl", "silver sink"),
    step("open", FRIDGE),
    step("pick-up", "whole purple onion"), step("place-in", "whole purple onion", FRIDGE),
    step("pick-up", "tomato with stem"), step("place-in", "tomato with stem", FRIDGE),
    step("pick-up", "orange carrot"), step("place-on", "orange carrot", "red cutting board"),
    step("pick-up", "yellow potato"), step("place-on", "yellow potato", "red cutting board"),
    step("close", FRIDGE),
]
ASSUME = ["orange carrot in " + FRIDGE, "yellow potato in " + FRIDGE]


def answer(plan=GOOD_PLAN, assumptions=ASSUME, unreachable=(), goals=GOALS, doors=DOORS):
    return {"goals": list(goals) + list(doors), "assumptions": list(assumptions),
            "unreachable": list(unreachable), "plan": list(plan)}


def goal_config(goals=GOALS, doors=DOORS):
    goal_set, problems = parse_goals({"goals": list(goals) + list(doors)}, SCENE, CONFIG, INSTRUCTION)
    assert goal_set is not None, problems
    return goal_set.config(CONFIG)


GOAL_CONFIG = goal_config()


def test_visible_scene_hides_uninspected_fridge_contents():
    assert "orange carrot" not in SCENE.objects and "yellow potato" not in SCENE.objects
    assert FULL.visible({FRIDGE}, CONFIG) is FULL
    assert SCENE.uninspected_containers(set(), CONFIG) == [FRIDGE]


def test_goals_from_the_instruction_are_accepted_and_invented_ones_rejected():
    assert GOAL_CONFIG.goal_order == "listed" and len(GOAL_CONFIG.goals) == 6 and len(GOAL_CONFIG.state_goals) == 1
    invented = GOALS + ["red apple on red cutting board"] + DOORS
    goal_set, problems = parse_goals({"goals": invented}, SCENE, CONFIG, INSTRUCTION)
    assert goal_set is None and "red apple is neither in the scene nor named in the instruction" in problems[0]
    wrong_relation = ["pink plate on silver sink"]
    goal_set, problems = parse_goals({"goals": wrong_relation}, SCENE, CONFIG, INSTRUCTION)
    assert goal_set is None and "cannot be used" in problems[0]


def test_plan_with_assumptions_is_valid():
    result = check_answer(answer(), SCENE, GOAL_CONFIG)
    assert result.valid, result.feedback
    assert result.assumptions == (("orange carrot", FRIDGE), ("yellow potato", FRIDGE))


def test_missing_assumption_is_reported_as_unaddressed_object():
    result = check_answer(answer(assumptions=ASSUME[:1]), SCENE, GOAL_CONFIG)
    assert not result.valid and result.failure_kind == "unaddressed_object"
    assert "yellow potato" in result.feedback[0]


def test_declared_unreachable_object_is_accepted():
    plan = GOOD_PLAN[:11] + [GOOD_PLAN[-1]]
    assert check_answer(answer(plan, ASSUME[:1], ["yellow potato"]), SCENE, GOAL_CONFIG).valid


def test_assumptions_in_inspected_container_or_visible_object_are_rejected():
    inspected = check_answer(answer(), SCENE, GOAL_CONFIG, inspected={FRIDGE})
    assert not inspected.valid and inspected.failure_kind == "assumption"
    visible = check_answer(answer(assumptions=ASSUME + ["pink plate in " + FRIDGE]), SCENE, GOAL_CONFIG)
    assert not visible.valid and "pink plate is in the scene" in visible.feedback[0]
    elsewhere = check_answer(answer(assumptions=["orange carrot in pantry"]), SCENE, GOAL_CONFIG)
    assert not elsewhere.valid and "pantry is not in the scene" in elsewhere.feedback[0]


def test_pick_before_open_gets_feedback():
    result = check_answer(answer([s for s in GOOD_PLAN if not s.startswith("open(")]), SCENE, GOAL_CONFIG)
    assert not result.valid and "compact refrigerator is open" in result.feedback[0]


def test_order_of_the_llm_goals_and_unclosed_fridge():
    swapped = GOOD_PLAN[2:4] + GOOD_PLAN[:2] + GOOD_PLAN[4:]
    result = check_answer(answer(swapped), SCENE, GOAL_CONFIG)
    assert not result.valid and result.failure_kind == "goal_priority"
    reordered = goal_config(GOALS[1:2] + GOALS[:1] + GOALS[2:])  # the LLM listed the bowl first: now it is fine
    assert check_answer(answer(swapped), SCENE, reordered).valid
    unclosed = check_answer(answer(GOOD_PLAN[:-1]), SCENE, GOAL_CONFIG)
    assert not unclosed.valid and "compact refrigerator must be closed" in unclosed.feedback[0]


def test_monitor_vote_tie_replans():
    assert vote_decisions(["KEEP", "KEEP", "REPLAN", None, "REPLAN"])[0] == "REPLAN"
    assert vote_decisions(["KEEP", "KEEP", "KEEP", "REPLAN", "REPLAN"])[0] == "KEEP"


def test_vote_prefers_plans_that_give_up_fewer_objects():
    give_up = check_answer(answer(GOOD_PLAN[:9] + [GOOD_PLAN[-1]], [], ["orange carrot", "yellow potato"]), SCENE, GOAL_CONFIG)
    full = check_answer(answer(), SCENE, GOAL_CONFIG)
    assert give_up.valid and full.valid
    chosen, table = vote_plans([(0, 0.2, give_up), (1, 0.3, give_up), (2, 0.4, give_up), (3, 0.5, full)])
    assert chosen[2] is full and table["set_aside_for_more_unreachable"] == 3


def test_monitor_prompt_has_the_skill_conditions():
    assert "close(container): close an open container" in prompts.MONITOR_SYSTEM
    assert "{skills}" not in prompts.PLAN_SYSTEM + prompts.MONITOR_SYSTEM


class FakeClient:
    """Returns scripted answers per call round; records the user messages and schemas."""

    def __init__(self, rounds):
        self.rounds, self.users, self.schemas = list(rounds), [], []

    def many(self, jobs):
        answers = self.rounds.pop(0)
        self.users.append([job[1] for job in jobs])
        self.schemas.append(jobs[0][2])
        return [{"temperature": job[4], "seed": job[5], "seconds": 0.0, "error": None, "content": None,
                 "reasoning": None, "data": data} for job, data in zip(jobs, answers)]


def planner(rounds):
    client = FakeClient(rounds)
    return client, LLMReplanner(client, INSTRUCTION, CONFIG, ReplannerSettings())


def test_goal_vote_then_plan_vote():
    other_goals = answer(goals=GOALS[:4])  # a minority interpretation without the vegetables
    bad = answer(GOOD_PLAN[:-1])
    client, p = planner([[other_goals, answer(), answer(), bad, answer(GOOD_PLAN[:-1])]])
    decision, records = p.checkpoint(SCENE, set())
    assert decision == "INITIAL_PLAN" and records[0]["ok"]
    assert records[0]["rounds"][0]["goal_vote"]["chosen_votes"] == 4 and len(p.goal_set.goals) == 6
    # The minority answer's plan also reaches the voted goals, so it is a valid vote for the same plan.
    assert records[0]["vote"]["chosen_votes"] == 3
    assert client.schemas[0] is prompts.INITIAL_SCHEMA


def test_retry_rounds_send_the_fixed_goals_and_feedback():
    bad = answer(GOOD_PLAN[:-1])
    client, p = planner([[bad] * 5, [bad] * 5, [bad] * 5])
    decision, records = p.checkpoint(SCENE, set())
    assert not records[0]["ok"] and len(records[0]["rounds"]) == 3 and not p.state.has_plan
    retry = json.loads(client.users[1][0])
    assert retry["goals"][0] == "pink plate in silver sink" and "must be closed" in retry["feedback"][0]
    assert client.schemas[1] is prompts.PLAN_SCHEMA


def test_keep_is_kept_only_when_the_remaining_plan_passes_the_check():
    keep = {"unreachable": [], "unfinished": ["x"], "trace": [], "missing": [], "decision": "KEEP", "reason": "fine"}
    client, p = planner([[answer()] * 5, [keep] * 5])
    p.checkpoint(SCENE, set())
    decision, records = p.checkpoint(SCENE, set())
    assert decision == "KEEP" and records[0]["keep_check"]["valid"]
    # The plate step was dropped although the plate is still on the countertop: the check overrides KEEP.
    client, p = planner([[answer()] * 5, [keep] * 5, [answer()] * 5])
    p.checkpoint(SCENE, set())
    p.state.actions = p.state.actions[2:]
    decision, records = p.checkpoint(SCENE, set())
    assert decision == "REPLAN" and not records[0]["keep_check"]["valid"]
    assert "goal order requires this goal first: pink plate in silver sink" in records[0]["reason"]
    assert json.loads(client.users[2][0])["issue"].startswith("The plan checker rejected the remaining plan.")


def test_replan_vote_records_whether_the_held_plan_was_still_valid():
    replan = {"unreachable": [], "unfinished": ["x"], "trace": [], "missing": ["x"], "decision": "REPLAN",
              "reason": "no"}
    client, p = planner([[answer()] * 5, [replan] * 5, [answer()] * 5])
    p.checkpoint(SCENE, set())
    decision, records = p.checkpoint(SCENE, set())
    assert decision == "REPLAN" and records[0]["held_check"] == {"valid": True}
    assert "keep_check" not in records[0]


def test_assumptions_are_carried_while_the_container_stays_closed():
    from probabilistic_voxel_sg.task_planner.llm_replanner.check import active_assumptions
    carried = (("orange carrot", FRIDGE), ("yellow potato", FRIDGE))
    assert active_assumptions(carried, SCENE, CONFIG, set()) == carried
    opened = Scene(SCENE.objects, SCENE.structures, SCENE.relations, {FRIDGE: "open"})
    assert active_assumptions(carried, opened, CONFIG, {FRIDGE}) == ()
    # A replan that lists only new assumptions (none here) still plans with the carried ones.
    result = check_answer(answer(assumptions=[]), SCENE, GOAL_CONFIG, carried=carried)
    assert result.valid and result.assumptions == carried
    rows = SCENE.prompt_json(CONFIG, assumed=carried)["objects"]
    assert {"name": "orange carrot", "in": FRIDGE, "door": "closed", "assumed": True} in rows
    opened = Scene(SCENE.objects + ("orange carrot",), SCENE.structures, SCENE.relations + (("orange carrot", "in", FRIDGE),),
                   {FRIDGE: "open"})
    assert {"name": "orange carrot", "in": FRIDGE, "door": "open"} in opened.prompt_json(CONFIG)["objects"]


def test_names_not_in_scene_lists_goal_objects_and_targets_missing_from_the_scene():
    scene_json = {"objects": [{"name": "pink cup", "on": "countertop"}, {"name": "carrot", "in": "fridge", "assumed": True}],
                  "places": [{"name": "countertop"}, {"name": "fridge"}], "holding": "fork"}
    goals = [("pink cup", "on", "white card"), ("light blue cup", "on", "white card"), ("carrot", "in", "fridge"),
             ("plate", "in", "fridge"), ("fork", "on", "countertop")]
    assert prompts.names_not_in_scene(goals, scene_json, {"plate"}) == ["white card", "light blue cup"]
    text = prompts.monitor_message("i", goals, (("fridge", "closed"),), scene_json, {"plate"}, (), ())
    first, second = text.split("\n\n%s\n" % prompts.MONITOR_REPEAT)
    assert first == second  # the message is given twice
    message = json.loads(first)
    assert message["goals"] == ["carrot in fridge", "fork on countertop", "fridge closed"]
    assert message["suspended_goals"] == ["pink cup on white card", "light blue cup on white card", "plate in fridge"]
    assert message["not_in_scene"] == ["white card", "light blue cup"] and message["removed"] == ["plate"]
    assert list(message) == ["instruction", "goals", "suspended_goals", "scene", "removed", "not_in_scene", "executed",
                             "remaining_plan", "request"]
