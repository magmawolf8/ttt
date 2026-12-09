"""Collect scripted demonstrations of the four board tasks.

One episode per scene seed, tasks cycling through --tasks; or, with --chains, one to three
tasks per scene run back to back, each saved as its own episode. Each episode is saved whole with its
outcome; only successes are meant for training. Saved policy inputs are exactly what
`policy_io.policy_observation` returns at inference: three images, the 8-value state and the
instruction. Simulator state stays in the metadata.

Exits with status 3 if any task's expert success rate is below --min-success.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np

from tasks import TASKS

ROOT = Path(__file__).resolve().parent
SOURCES = ["board_env.py", "hybrid_env.py", "end_effector.py", "tasks.py", "experts.py", "rollout.py",
           "policy_io.py", "collect_demos.py", "assets/scene.xml", "assets/suction.json",
           "assets/end_effector/end_effector.json"]


def variation(seed, clean_fraction, start_fraction=None, starts="pad"):
    """Whether this seed's episode gets execution noise and a random start pose.

    By default only noisy episodes get a random start, 60% of them. With `start_fraction` the
    start pose is drawn independently of the noise.
    """
    rng = np.random.default_rng([seed, 31337])
    clean = rng.random() < clean_fraction
    perturb = (not clean) and rng.random() < .6 if start_fraction is None else rng.random() < start_fraction
    return {"noise": not clean, "perturb": bool(perturb), "starts": starts}


def chain_for(seed, tasks):
    """One to three tasks for a scene. Only the last may be a pick, since a pick ends holding the object."""
    rng = np.random.default_rng([seed, 2718])
    length = int(rng.choice([1, 2, 3], p=[.25, .45, .30]))
    placing = [task for task in tasks if task in ("place_card", "move_piece")] or list(tasks)
    chain = []
    for index in range(length):
        options = list(tasks) if index == length - 1 else placing
        options = [task for task in options if task != "place_card" or "place_card" not in chain] or options
        chain.append(str(rng.choice(options)))
    return chain


def work(arguments):
    output, jobs, clean_fraction, start_fraction, starts = arguments
    from board_env import BoardEnv  # after fork: one GL context per worker
    from rollout import run_expert_chain
    env = BoardEnv(0)
    entries = []
    try:
        for seed, chain in jobs:
            outcomes = run_expert_chain(env, seed, chain, record=True, **variation(seed, clean_fraction, start_fraction, starts))
            if not outcomes:
                entries.append({"seed": seed, "task_name": chain[0], "skipped": "no valid task instance in this scene"})
                continue
            for result, episode in outcomes:
                name = f"episode_{seed:07d}.npz" if len(chain) == 1 else f"episode_{seed:07d}_{result['segment']}.npz"
                np.savez_compressed(output / name, **episode)
                entries.append({"file": name, "task_name": result["task"]["name"], **result,
                                "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest()})
                print(json.dumps({key: entries[-1][key] for key in ("seed", "segment", "task_name", "success", "failure", "frames")}), flush=True)
    finally:
        env.close()
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--episodes-per-task", type=int, required=True)
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--clean-fraction", type=float, default=.3,
                        help="share of episodes with no execution noise and the standard start pose")
    parser.add_argument("--starts", choices=["pad", "any"], default="pad",
                        help="random start poses: pad down only, or also jaws down and poses in between")
    parser.add_argument("--start-fraction", type=float,
                        help="share of episodes with a random start pose (default: 60%% of the noisy ones)")
    parser.add_argument("--chains", action="store_true",
                        help="one to three tasks per scene with no reset between them, each saved as its own "
                             "episode; --episodes-per-task then sets the approximate total (x number of tasks)")
    parser.add_argument("--min-success", type=float, default=.95)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    if args.chains:
        # About two tasks per scene on average, so half as many scenes give the same number of episodes.
        jobs = [(seed, chain_for(seed, args.tasks))
                for seed in range(args.seed_start, args.seed_start + args.episodes_per_task * len(args.tasks) // 2)]
    else:
        jobs = [(args.seed_start + index, [args.tasks[index % len(args.tasks)]])
                for index in range(args.episodes_per_task * len(args.tasks))]
    began = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        chunks = pool.map(work, [(args.output_dir, jobs[i::args.workers], args.clean_fraction, args.start_fraction, args.starts)
                                 for i in range(args.workers)])
    episodes = sorted((entry for chunk in chunks for entry in chunk), key=lambda entry: (entry["seed"], entry.get("segment", 0)))
    summary = {}
    for task in args.tasks:
        attempted = [e for e in episodes if e["task_name"] == task and "skipped" not in e]
        successes = sum(e["success"] for e in attempted)
        failures = {}
        for e in attempted:
            if not e["success"]:
                failures[e["failure"]] = failures.get(e["failure"], 0) + 1
        summary[task] = {"attempted": len(attempted), "successes": successes,
                         "success_rate": successes / max(1, len(attempted)), "failures": failures,
                         "frames_in_successes": sum(e["frames"] for e in attempted if e["success"]),
                         "skipped": sum(e["task_name"] == task and "skipped" in e for e in episodes)}
    from board_env import BoardEnv
    from rollout import reference_frames, renderer_name
    env = BoardEnv(0)
    np.savez_compressed(args.output_dir / "reference_frames.npz", **reference_frames(env))
    renderer = renderer_name(env)
    env.close()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"format": "ttt-board-demos-v1", "control_hz": 20, "tasks": args.tasks,
                "policy_inputs": ["image", "wrist_image", "pad_image", "state", "prompt"],
                "actions": "robosuite OSC_POSE deltas [dx, dy, dz, rx, ry, rz] and the tool command; `actions` are "
                           "the expert's labels, `executed` what was run (labels plus noise)",
                "source": "scripted experts using simulator state; labels only", "seed_start": args.seed_start,
                "clean_fraction": args.clean_fraction, "chains": args.chains, "starts": args.starts, "start_fraction": args.start_fraction, "git_commit": commit or None, "renderer": renderer,
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
                "wall_seconds": time.monotonic() - began, "summary": summary, "episodes": episodes}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    print(json.dumps(summary, indent=1))
    if any(task["success_rate"] < args.min_success for task in summary.values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
