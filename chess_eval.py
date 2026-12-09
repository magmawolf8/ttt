"""Closed-loop evaluation of a policy on the chess-and-cards table, scored from simulator state.

By default each kind of task is run once per scene seed, as the first instruction in a fresh
scene, from the same mix of start poses as the training data. Scenes hold both pieces and
cards, so a policy that succeeds at different tasks in the same scene is following the
instruction.

Policies:
  remote   an OpenPI policy server (websocket); the policy sees only `policy_observation`.
  expert   the scripted expert, through the same scoring, as the reference.

Variants:
  --split squares|knight|green|reworded   instances held out of training (see chess_tasks.py)
  --chain N                               N instructions in a row with no reset, stopping at the first failure
  --control blank_images                  all three images zeroed: a policy that still succeeds is not using vision
  --episodes-file FILE                    exactly the scenes and tasks listed (a training set's own episodes)

Results are also broken down by how crowded the board is.
"""
import argparse
from collections import Counter
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from chess_tasks import CARD_TASKS, PIECE_TASKS, SPLITS, TASKS

SPLIT_TASKS = {"train": TASKS, "squares": ("move", "place", "capture"), "knight": ("remove",), "green": ("discard",), "reworded": TASKS}
CROWDING = ((2, 8), (9, 16), (17, 24), (25, 32))


def crowding(pieces):
    return next(f"{low}-{high}" for low, high in CROWDING if pieces <= high)


def video_frame(obs, text):
    from PIL import Image, ImageDraw
    from chess_env import CAMERAS
    frame = Image.fromarray(np.concatenate([obs[camera + "_image"][::-1] for camera in CAMERAS], axis=1))
    ImageDraw.Draw(frame).text((4, 4), text, fill="white")
    return np.asarray(frame)


def work(arguments):
    args, jobs, worker = arguments
    from chess_env import ChessEnv
    from chess_rollout import chain_plan, run_expert_chain, run_policy_chain, variation
    env = ChessEnv(0)
    client = None
    if args.policy == "remote":
        from eval_policy import connect
        client = connect(args.host, args.port)
    latencies, results = [], []
    scene = {} if args.pieces is None else {"pieces": args.pieces}

    def infer(observation):
        if args.control == "blank_images":
            observation = {key: np.zeros_like(value) if key.endswith("image") else value for key, value in observation.items()}
        tick = time.monotonic()
        actions = client.infer(observation)["actions"]
        latencies.append(time.monotonic() - tick)
        return actions

    try:
        for index, (task_name, seed) in enumerate(jobs):
            began = time.monotonic()
            frames = []
            record = index < args.videos and worker == 0

            def on_step(obs, step, task):
                if record:
                    frames.append(video_frame(obs, f"{task.prompt}  t={step / 20:.1f}s"))

            chain = task_name == "chain"
            names = chain_plan(seed, length=args.chain) if chain else [task_name]
            perturb = args.starts == "train" and variation(seed)["perturb"]
            if args.policy == "expert":
                parts = [result for result, _ in run_expert_chain(env, seed, names, perturb=perturb, split=args.split, fallback=chain, scene=scene)]
            else:
                parts = run_policy_chain(env, seed, names, infer, args.replan_steps, perturb=perturb, split=args.split,
                                         fallback=chain, scene=scene, on_step=on_step)
            if not parts:
                result = {"seed": seed, "task_name": task_name, "skipped": True}
            elif chain:
                completed = sum(part["success"] for part in parts)
                result = {"seed": seed, "task_name": "chain", "success": completed == len(names), "completed": completed,
                          "length": len(names), "pieces": parts[0]["pieces"], "parts": parts,
                          "failure": None if parts[-1]["success"] else f"{parts[-1]['task_name']}: {parts[-1]['failure']}"}
            else:
                result = parts[0]
            if frames:
                import imageio.v2 as imageio
                name = f"{task_name}_seed{seed}_{'success' if result['success'] else 'fail'}.mp4"
                imageio.mimwrite(args.output_dir / "videos" / name, frames, fps=20, macro_block_size=1)
            result["wall_seconds"] = time.monotonic() - began
            results.append(result)
            print(json.dumps({key: result.get(key) for key in ("task_name", "seed", "success", "failure", "completed", "steps", "skipped")}), flush=True)
    finally:
        env.close()
    return results, latencies


def summarize(results, tasks):
    from rollout import wilson
    summary = {}
    for task in tasks:
        rows = [r for r in results if r["task_name"] == task and not r.get("skipped")]
        successes = sum(r["success"] for r in rows)
        entry = {"trials": len(rows), "successes": successes, "success_rate": successes / max(1, len(rows)),
                 "wilson_95": wilson(successes, len(rows)), "failures": dict(Counter(r["failure"] for r in rows if not r["success"])),
                 "skipped": sum(r["task_name"] == task and bool(r.get("skipped")) for r in results)}
        if task == "chain":
            length = max([r["length"] for r in rows] or [0])
            parts = [part for r in rows for part in r["parts"]]
            entry.update(survived_instruction=[sum(r["completed"] >= step for r in rows) for step in range(1, length + 1)],
                         instructions={"attempted": len(parts), "succeeded": sum(part["success"] for part in parts)},
                         first_task_successes=sum(r["completed"] >= 1 for r in rows),
                         by_kind={name: [sum(part["success"] for part in parts if part["task_name"] == name),
                                         sum(part["task_name"] == name for part in parts)] for name in TASKS})
        else:
            stages = list(rows[0]["stages"]) if rows else []
            times = [r["success_time_s"] for r in rows if r["success"]]
            # Distance from where each moved object ended to the centre of its destination, when it was set down there.
            placed = [1000 * error for r in rows for key, error in zip([k for k in r["stages"] if k.startswith("placed")], r["final_error_m"])
                      if r["stages"][key] and error is not None]
            entry.update(stage_rates={stage: sum(r["stages"][stage] for r in rows) / max(1, len(rows)) for stage in stages},
                         median_success_time_s=float(np.median(times)) if times else None,
                         placement_error_mm={"median": float(np.median(placed)), "p90": float(np.percentile(placed, 90))} if placed else None)
        summary[task] = entry
    rows = [r for r in results if not r.get("skipped")]
    by_crowding = {}
    for label, group in (("piece_tasks", PIECE_TASKS), ("card_tasks", CARD_TASKS), ("chain", ("chain",))):
        selected = [r for r in rows if r["task_name"] in group]
        if selected:
            by_crowding[label] = {bucket: [sum(r["success"] for r in selected if crowding(r["pieces"]) == bucket),
                                           sum(crowding(r["pieces"]) == bucket for r in selected)]
                                  for bucket in (f"{low}-{high}" for low, high in CROWDING)}
    trials, successes = len(rows), sum(r["success"] for r in rows)
    return summary, by_crowding, {"trials": trials, "successes": successes, "success_rate": successes / max(1, trials),
                                  "wilson_95": wilson(successes, trials)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["remote", "expert"], default="remote")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, help="kinds of task (default: all the split has)")
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--chain", type=int, default=0, help="run this many instructions in a row per scene instead of single tasks")
    parser.add_argument("--seed-start", type=int, default=30000)
    parser.add_argument("--episodes-per-task", type=int, default=25, help="scene seeds (each is used once per kind of task)")
    parser.add_argument("--episodes-file", type=Path,
                        help="JSON with an `episodes_list` of {seed, task_name}: evaluate exactly those scenes with those tasks")
    parser.add_argument("--starts", choices=["train", "reset"], default="train",
                        help="start poses: the training mix (random pose in 85%% of scenes), or always the reset pose")
    parser.add_argument("--pieces", type=int, help="pin the number of pieces in every scene (default: 2-32 by seed)")
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--videos", type=int, default=0, help="record this many episodes (first worker)")
    parser.add_argument("--control", choices=["none", "blank_images"], default="none")
    parser.add_argument("--reference-frames", type=Path,
                        help="reference_frames.npz of the training dataset; evaluation refuses to run if this "
                             "machine renders the scene differently")
    parser.add_argument("--label", default="", help="free text stored with the results, e.g. the checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "videos").mkdir(exist_ok=True)
    seeds = list(range(args.seed_start, args.seed_start + args.episodes_per_task))
    render = {}
    if args.policy == "remote":
        from chess_env import ChessEnv
        from chess_rollout import begin, compare_reference
        from eval_policy import connect
        from policy_io import policy_observation
        from rollout import renderer_name
        env = ChessEnv(0)
        render["renderer"] = renderer_name(env)
        if args.reference_frames:
            render["mean_pixel_difference_from_training_renders"] = compare_reference(env, args.reference_frames)
        # One inference before the workers start, so the server has compiled its model.
        tick = time.monotonic()
        connect(args.host, args.port).infer(policy_observation(begin(env, seeds[0]), "deal a card to slot 1"))
        render["first_inference_s"] = time.monotonic() - tick
        env.close()
        if max(render.get("mean_pixel_difference_from_training_renders", {"": 0.}).values()) > 2.:
            raise SystemExit(f"This machine renders the scene differently from the training data: {render}")
    if args.chain:
        tasks = ["chain"]
        jobs = [("chain", seed) for seed in seeds]
    elif args.episodes_file:
        listed = json.loads(args.episodes_file.read_text())["episodes_list"]
        jobs = [(entry["task_name"], entry["seed"]) for entry in listed]
        seeds, tasks = sorted({seed for _, seed in jobs}), [task for task in TASKS if any(name == task for name, _ in jobs)]
    else:
        tasks = [task for task in (args.tasks or TASKS) if task in SPLIT_TASKS[args.split]]
        jobs = [(task, seed) for seed in seeds for task in tasks]
    began = time.monotonic()
    chunks = [(args, jobs[i::args.workers], i) for i in range(args.workers)]
    if args.workers == 1:
        outputs = [work(chunks[0])]
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            outputs = pool.map(work, chunks)
    results = sorted((r for output in outputs for r in output[0]), key=lambda r: (r["task_name"], r["seed"]))
    latencies = [value for output in outputs for value in output[1]]
    by_task, by_crowding, overall = summarize(results, tasks)
    report = {"policy": args.policy, "label": args.label, "scene": "chess", "split": args.split, "chain": args.chain, "control": args.control,
              "starts": args.starts, "pieces": args.pieces, "seeds": seeds, "replan_steps": args.replan_steps, "control_hz": 20,
              "episodes_file": str(args.episodes_file or ""), **render, "simulation_pauses_during_inference": True,
              "interval": "95% Wilson score", "wall_seconds": time.monotonic() - began,
              "median_inference_s": float(np.median(latencies)) if latencies else None,
              "by_task": by_task, "by_crowding": by_crowding, "overall": overall, "episodes": results}
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
