"""Run the LLM replanner on the scene graph of a recorded run.

  PYTHONPATH=src python3 scripts/llm_replanner/plan_on_run.py --task T02 --run-dir outputs/debug_runs/run_... \
      [--at-s 5 20 40] [--open "compact refrigerator"] [--llm-url URL] [--llm-model NAME] [--out plan.json]

At every time (seconds after the first mapped frame; default: the last frame) the planner reads the latest
scene graph: the first time it sets the goals from the task instruction and makes a plan, later it keeps the
plan or replans. The symbolic checker (validate_plan) runs every candidate plan through the PDDL action rules.
Actions the robot already finished are not given; door states come from --open. Serve the LLM with serve_vllm.sh.
"""
import argparse
import json
from pathlib import Path

import yaml

from probabilistic_voxel_sg.scene_graph.lifecycle import scene_graph_active
from probabilistic_voxel_sg.task_planner.config import load_task_planning_config
from probabilistic_voxel_sg.task_planner.llm_replanner import LLMReplanner, ReplannerSettings
from probabilistic_voxel_sg.task_planner.llm_replanner.client import ChatClient
from probabilistic_voxel_sg.task_planner.llm_replanner.planner import spread_temperatures
from probabilistic_voxel_sg.task_planner.llm_replanner.prompts import step_text
from probabilistic_voxel_sg.task_planner.llm_replanner.scene import Scene

ROOT = Path(__file__).resolve().parents[2]


def load_run(run_dir):
    """Mapped status rows and the run's scene config (structure id -> label, movable labels)."""
    metadata = json.loads((run_dir / "metadata.json").read_text(encoding="utf-8"))
    scene = json.loads((run_dir / metadata["scene_config"]).read_text(encoding="utf-8"))
    structures = {s["object_id"]: s["label"] for s in scene["structures"]}
    movable = {m["label"] for m in scene["movable_classes"]}
    with (run_dir / "status.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    rows = [r for r in rows if r.get("perception_phase") == "runtime_mapping"]
    if not rows:
        raise SystemExit("run has no runtime_mapping frames: %s" % run_dir)
    return rows, structures, movable


def scene_at(row, structures, movable, doors):
    """Scene graph of one status row with labels as IDs (one node per class)."""
    labels, objects = dict(structures), []
    for record in row["objects"]:
        if scene_graph_active(record) and record["label"] in movable:
            labels[record["object_id"]] = record["label"]
            if record["label"] not in objects:
                objects.append(record["label"])
    relations = []
    for edge in row.get("scene_graph", ()):
        child, parent = labels.get(edge["child"]), labels.get(edge["parent"])
        relation = (child, edge["relation"], parent)
        if child and parent and child != parent and edge["relation"] in ("on", "in") and relation not in relations:
            relations.append(relation)
    held = (row.get("holding_gate") or {}).get("held_object_label")
    return Scene(tuple(objects), tuple(structures.values()), tuple(relations), dict(doors),
                 held if held in objects else None)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--task", required=True, help="task id in configs/llm_replanner/task_instructions.yaml")
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--at-s", type=float, nargs="*", default=None,
                        help="checkpoint times in seconds after the first mapped frame (default: last frame)")
    parser.add_argument("--open", nargs="*", default=(), help="containers whose door is open")
    parser.add_argument("--instructions", type=Path, default=ROOT / "configs/llm_replanner/task_instructions.yaml")
    parser.add_argument("--llm-url", default="http://127.0.0.1:28101/v1/chat/completions")
    parser.add_argument("--llm-model", default="qwen3.5-27b")
    parser.add_argument("--samples", type=int, default=16)
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--timeout", type=float, default=900.)
    parser.add_argument("--out", type=Path, help="write every checkpoint record as JSON")
    args = parser.parse_args(argv)

    task = yaml.safe_load(args.instructions.read_text(encoding="utf-8"))[args.task]
    config = load_task_planning_config(ROOT / task["planning_config"])
    rows, structures, movable = load_run(args.run_dir)
    doors = {c: "open" if c in args.open else "closed" for c in config.openable_receptacles}
    inspected = {c for c in config.openable_receptacles if doors[c] == "open"}

    start = rows[0]["frame_stamp_ns"]
    times = args.at_s if args.at_s else [(rows[-1]["frame_stamp_ns"] - start) / 1e9]
    client = ChatClient(args.llm_url, args.llm_model, timeout_s=args.timeout)
    settings = ReplannerSettings(spread_temperatures(args.samples), args.max_rounds, args.seed)
    planner = LLMReplanner(client, " ".join(task["instruction"].split()), config, settings)

    results = []
    for t in sorted(times):
        before = [r for r in rows if r["frame_stamp_ns"] <= start + t * 1e9]
        if not before:
            raise SystemExit("no mapped frame before %.1f s" % t)
        scene = scene_at(before[-1], structures, movable, doors).visible(inspected, config)
        decision, records = planner.checkpoint(scene, inspected)
        plan = list(planner.state.actions) if planner.state.has_plan else []
        print("[%.1f s] %s" % (t, decision))
        for i, action in enumerate(plan, 1):
            print("  %d. %s" % (i, step_text(action)))
        if not plan:
            print("  no valid plan")
        results.append({"time_s": t, "decision": decision, "scene": {
            "objects": list(scene.objects), "relations": [list(r) for r in scene.relations]},
            "plan": [step_text(a) for a in plan], "records": records})
    if args.out:
        args.out.write_text(json.dumps(results, indent=1, ensure_ascii=False, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
