"""Write what the LLM actually receives, for review: system + user messages of one T08 episode.

  PYTHONPATH=.:src python3 scripts/llm_replanner/render_prompts.py [OUT.md]

Stages: initial plan (query 0, the LLM defines the goals), monitoring after the robot opened the fridge (a
person took the potato), replanning in the same state with the fixed goals, and a retry after the checker
rejected a plan. The user message is sent as
one line of JSON; here it is indented for reading. Prompt texts come from configs/llm_replanner/prompts.yaml.
"""
import json
from pathlib import Path
import sys

import yaml

from probabilistic_voxel_sg.task_planner.config import load_task_planning_config
from probabilistic_voxel_sg.task_planner.fast_downward import PlanAction as A
from probabilistic_voxel_sg.task_planner.llm_replanner import prompts
from probabilistic_voxel_sg.task_planner.llm_replanner.check import check_answer
from probabilistic_voxel_sg.task_planner.llm_replanner.goals import parse_goals
from probabilistic_voxel_sg.task_planner.llm_replanner.scene import Scene, scene_from_snapshot

ROOT = Path(__file__).resolve().parents[2]
FRIDGE = "compact refrigerator"


def compact(value, indent=0, width=110):
    """JSON with one short item per line: values that fit in `width` stay on one line."""
    flat = json.dumps(value, ensure_ascii=False)
    if len(flat) + indent <= width or not isinstance(value, (dict, list)) or not value:
        return flat
    pad = " " * (indent + 2)
    if isinstance(value, dict):
        items = ["%s%s: %s" % (pad, json.dumps(k, ensure_ascii=False), compact(v, indent + 2, width))
                 for k, v in value.items()]
        return "{\n" + ",\n".join(items) + "\n" + " " * indent + "}"
    items = [pad + compact(v, indent + 2, width) for v in value]
    return "[\n" + ",\n".join(items) + "\n" + " " * indent + "]"


def pretty(message):
    separator = "\n\n%s\n" % prompts.MONITOR_REPEAT
    if separator in message:  # monitoring messages are sent twice; show one copy
        first, second = message.split(separator)
        assert first == second
        return compact(json.loads(first)) + "\n\n(%s, then the same JSON again)" % prompts.MONITOR_REPEAT
    return compact(json.loads(message))


def section(title, note, system=None, user=None):
    out = ["## " + title, "", note, ""]
    if system is not None:
        out += ["### system", "", "```text", system, "```", ""]
    if user is not None:
        out += ["### user (%d characters as sent)" % len(user), "", "```json", pretty(user), "```", ""]
    return out


def main():
    out_path = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "outputs/llm_replanner/prompt_examples.md")
    ins = yaml.safe_load((ROOT / "configs/llm_replanner/task_instructions.yaml").read_text(encoding="utf-8"))
    config = load_task_planning_config(ROOT / ins["T08"]["planning_config"])
    instruction = " ".join(ins["T08"]["instruction"].split())
    # Start of a T08 recording: the carrot and the potato are inside the closed fridge.
    start_graph = {"nodes": ["red cutting board", "pink plate", "whole purple onion", "tomato with stem", "blue bowl", "orange carrot", "yellow potato", "countertop", "black shelf", "silver sink", "compact refrigerator"],
                   "relations": [["red cutting board", "on", "countertop"], ["pink plate", "on", "countertop"], ["whole purple onion", "on", "black shelf"], ["tomato with stem", "on", "black shelf"], ["blue bowl", "on", "black shelf"], ["orange carrot", "in", "compact refrigerator"], ["yellow potato", "in", "compact refrigerator"]],
                   "states": {FRIDGE: "closed"}}
    movable = ["red cutting board", "pink plate", "whole purple onion", "tomato with stem", "blue bowl", "orange carrot", "yellow potato"]
    start = scene_from_snapshot(start_graph, movable).visible(set(), config)

    initial = prompts.plan_message("initial_plan", instruction, start.prompt_json(config), set(), [], [], ())
    goals = ["pink plate in silver sink", "blue bowl in silver sink", "whole purple onion in compact refrigerator",
             "tomato with stem in compact refrigerator", "orange carrot on red cutting board",
             "yellow potato on red cutting board", "compact refrigerator closed"]
    goal_rows = (("pink plate", "in", "silver sink"), ("blue bowl", "in", "silver sink"), ("whole purple onion", "in", FRIDGE),
                 ("tomato with stem", "in", FRIDGE), ("orange carrot", "on", "red cutting board"),
                 ("yellow potato", "on", "red cutting board"))
    door_goals = ((FRIDGE, "closed"),)

    assumptions = (("orange carrot", FRIDGE), ("yellow potato", FRIDGE))
    # After the plate went to the sink; the fridge is still closed, so carrot and potato are assumed inside it.
    closed = Scene(("red cutting board", "pink plate", "whole purple onion", "tomato with stem", "blue bowl"),
                   start.structures,
                   (("red cutting board", "on", "countertop"), ("pink plate", "in", "silver sink"),
                    ("whole purple onion", "on", "black shelf"), ("tomato with stem", "on", "black shelf"),
                    ("blue bowl", "on", "black shelf")), {FRIDGE: "closed"})
    remaining_closed = (A("pick-up", "blue bowl"), A("place-in", "blue bowl", "silver sink"), A("open", FRIDGE),
                        A("pick-up", "whole purple onion"), A("place-in", "whole purple onion", FRIDGE),
                        A("pick-up", "tomato with stem"), A("place-in", "tomato with stem", FRIDGE),
                        A("pick-up", "orange carrot"), A("place-on", "orange carrot", "red cutting board"),
                        A("pick-up", "yellow potato"), A("place-on", "yellow potato", "red cutting board"),
                        A("close", FRIDGE))
    monitor_closed = prompts.monitor_message(instruction, goal_rows, door_goals, closed.prompt_json(config, assumed=assumptions), (),
                                             (A("pick-up", "pink plate"), A("place-in", "pink plate", "silver sink")),
                                             remaining_closed)
    # After the bowl went to the sink and the robot opened the fridge: the carrot is seen inside, a person
    # took the potato. The fridge is open, so the assumptions are no longer shown; the scene decides.
    opened = Scene(("red cutting board", "pink plate", "whole purple onion", "tomato with stem", "blue bowl",
                    "orange carrot"), start.structures,
                   (("red cutting board", "on", "countertop"), ("pink plate", "in", "silver sink"),
                    ("blue bowl", "in", "silver sink"), ("whole purple onion", "on", "black shelf"),
                    ("tomato with stem", "on", "black shelf"), ("orange carrot", "in", FRIDGE)), {FRIDGE: "open"})
    executed = (A("open", FRIDGE),)
    remaining = remaining_closed[3:]
    monitor = prompts.monitor_message(instruction, goal_rows, door_goals, opened.prompt_json(config), (), executed,
                                      remaining)
    replan = prompts.plan_message("replan", instruction, opened.prompt_json(config), {FRIDGE}, [], [FRIDGE], (),
                                  executed=executed, previous_plan=remaining,
                                  replan_reason="yellow potato is not in the open refrigerator", goals=goals)

    # A typical rejected first answer: the robot picks the onion, then opens the fridge with a full hand.
    goal_texts = goals
    bad = {"goals": goal_texts,
           "assumptions": ["orange carrot in " + FRIDGE, "yellow potato in " + FRIDGE],
           "unreachable": [],
           "plan": ["pick-up(pink plate)", "place-in(pink plate, silver sink)", "pick-up(blue bowl)",
                    "place-in(blue bowl, silver sink)", "pick-up(whole purple onion)", "open(%s)" % FRIDGE,
                    "place-in(whole purple onion, %s)" % FRIDGE, "pick-up(tomato with stem)",
                    "place-in(tomato with stem, %s)" % FRIDGE, "pick-up(orange carrot)",
                    "place-on(orange carrot, red cutting board)", "pick-up(yellow potato)",
                    "place-on(yellow potato, red cutting board)", "close(%s)" % FRIDGE]}
    goal_set, _ = parse_goals(bad, start, config, instruction)
    feedback = check_answer(bad, start, goal_set.config(config)).feedback
    retry = prompts.plan_message("initial_plan", instruction, start.prompt_json(config), set(), [], [], (),
                                 previous_answer=bad, feedback=feedback, goals=goal_set.text())

    initial_answer = {"goals": goal_texts, "assumptions": bad["assumptions"], "unreachable": [],
                      "plan": bad["plan"][:4] + ["open(%s)" % FRIDGE, "pick-up(whole purple onion)", "..."]}
    plan_answer = {k: v for k, v in initial_answer.items() if k != "goals"}
    monitor_answer = {"unreachable": [], "unfinished": ["whole purple onion in compact refrigerator", "yellow potato on red cutting board"],
                      "trace": ["pick-up(whole purple onion): ok", "...",
                                "pick-up(yellow potato): fails, the yellow potato is not in the scene"],
                      "missing": ["yellow potato on red cutting board"],
                      "decision": "REPLAN", "reason": "The yellow potato is not in the open refrigerator."}
    lines = ["# What the LLM receives (T08 example)", "",
             "Generated by scripts/llm_replanner/render_prompts.py from configs/llm_replanner/prompts.yaml "
             "(edit that file, then run this script again).", ""]
    lines += section("1. Initial plan (query 0)", "Fridge closed; the carrot and potato inside are not shown.",
                     prompts.plan_system(), initial)
    lines += section("2a. Monitoring while the fridge is still closed",
                     "The plate is in the sink; carrot and potato are assumed inside the closed fridge and shown as "
                     "assumed objects. Correct answer: KEEP.", prompts.monitor_system(), monitor_closed)
    lines += section("2b. Monitoring after the robot opened the fridge",
                     "The bowl is in the sink too, the fridge is open, the carrot is seen inside and a person took the "
                     "potato. Correct answer: REPLAN. System prompt: the same as 2a.", None, monitor)
    lines += section("3. Replanning in the same state", "System prompt: the same as 1.", None, replan)
    lines += section("4. Retry after the checker rejected a plan",
                     "The goals were fixed by the goal vote; this answer opened the fridge while holding the onion. "
                     "System prompt: the same as 1.", None, retry)
    lines += ["## 5. Answer formats (forced by JSON schema, fields written in this order)", "",
              "Initial plan (stage 1): the goals come first.", "", "```json", compact(initial_answer), "```", "",
              "Replanning and retries once the goals are fixed (stages 3, 4):", "", "```json", compact(plan_answer),
              "```", "", "Monitoring (stage 2):", "", "```json", compact(monitor_answer), "```", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")
    print(out_path)


if __name__ == "__main__":
    main()
