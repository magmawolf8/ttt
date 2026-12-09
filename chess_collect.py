"""Collect scripted demonstrations on the chess-and-cards table.

One chain of one to eight instructions per scene seed, with no reset inside a chain; each
instruction is saved as its own episode with its outcome. Only successes are meant for
training. Saved policy inputs are exactly what `policy_io.policy_observation` returns at
inference: three images, the 8-value state and the instruction. Simulator state stays in
the metadata.

Exits with status 3 if the expert's success rate on any kind of task is below --min-success.
"""
import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
import subprocess
import time

import numpy as np

from chess_tasks import TASKS

ROOT = Path(__file__).resolve().parent
SOURCES = ["chess_env.py", "chess_tasks.py", "chess_experts.py", "chess_rollout.py", "chess_collect.py", "experts.py", "hybrid_env.py",
           "end_effector.py", "policy_io.py", "assets/scene.xml", "assets/suction.json", "assets/end_effector/end_effector.json"]
CROWDING = ((2, 8), (9, 16), (17, 24), (25, 32))


def crowding(pieces):
    return next(f"{low}-{high} pieces" for low, high in CROWDING if pieces <= high)


def work(arguments):
    output, seeds, options = arguments
    from chess_env import ChessEnv  # after spawn: one GL context per worker
    from chess_rollout import chain_plan, iter_expert_chain, variation
    env = ChessEnv(0)
    entries = []
    try:
        for seed in seeds:
            names = chain_plan(seed, options["max_chain"])
            count = len(entries)
            # Saved one at a time: a whole chain's images would be about a gigabyte in memory.
            for result, episode in iter_expert_chain(env, seed, names, record=True, mishaps=options["mishap_fraction"],
                                                     **variation(seed, options["clean_fraction"], options["start_fraction"])):
                name = f"episode_{seed:07d}_{result['segment']}.npz"
                np.savez_compressed(output / name, **episode)
                del episode
                entries.append({"file": name, **result, "sha256": hashlib.sha256((output / name).read_bytes()).hexdigest()})
                print(json.dumps({key: entries[-1][key] for key in ("seed", "segment", "task_name", "success", "failure", "frames")}), flush=True)
            if len(entries) == count:
                entries.append({"seed": seed, "task_name": names[0], "skipped": "no valid task in this scene"})
    finally:
        env.close()
    return entries


def summarize(episodes):
    summary = {}
    for task in TASKS:
        attempted = [e for e in episodes if e["task_name"] == task and "skipped" not in e]
        failures = {}
        for e in attempted:
            if not e["success"]:
                failures[e["failure"]] = failures.get(e["failure"], 0) + 1
        errors = [1000 * error for e in attempted if e["success"] for error in e["final_error_m"]]
        summary[task] = {"attempted": len(attempted), "successes": sum(e["success"] for e in attempted),
                         "success_rate": sum(e["success"] for e in attempted) / max(1, len(attempted)), "failures": failures,
                         "frames_in_successes": sum(e["frames"] for e in attempted if e["success"]),
                         "mean_frames": float(np.mean([e["frames"] for e in attempted if e["success"]] or [0])),
                         "placement_error_mm": {"median": float(np.median(errors or [0])), "max": float(np.max(errors or [0]))}}
    attempted = [e for e in episodes if "skipped" not in e]
    by_crowding = {}
    for e in attempted:
        entry = by_crowding.setdefault(crowding(e["pieces"]), [0, 0])
        entry[0] += e["success"]
        entry[1] += 1
    return summary, by_crowding


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scenes", type=int, required=True, help="scene seeds; each gives a chain of about 4.5 episodes")
    parser.add_argument("--seed-start", type=int, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-chain", type=int, default=8, help="longest chain of instructions per scene")
    parser.add_argument("--clean-fraction", type=float, default=.3, help="share of chains with no execution noise")
    parser.add_argument("--start-fraction", type=float, default=.85, help="share of chains that begin from a random tool pose")
    parser.add_argument("--mishap-fraction", type=float, default=0.,
                        help="share of piece tasks that start from an unrecorded missed grasp (jaws closed on nothing beside the piece)")
    parser.add_argument("--min-success", type=float, default=.95)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    seeds = list(range(args.seed_start, args.seed_start + args.scenes))
    options = {"max_chain": args.max_chain, "clean_fraction": args.clean_fraction, "start_fraction": args.start_fraction,
               "mishap_fraction": args.mishap_fraction}
    began = time.monotonic()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        chunks = pool.map(work, [(args.output_dir, seeds[i::args.workers], options) for i in range(args.workers)])
    episodes = sorted((entry for chunk in chunks for entry in chunk), key=lambda entry: (entry["seed"], entry.get("segment", 0)))
    summary, by_crowding = summarize(episodes)
    from chess_env import ChessEnv
    from chess_rollout import reference_frames
    from rollout import renderer_name
    env = ChessEnv(0)
    np.savez_compressed(args.output_dir / "reference_frames.npz", **reference_frames(env))
    renderer = renderer_name(env)
    env.close()
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    manifest = {"format": "ttt-board-demos-v1", "scene": "chess", "control_hz": 20, "tasks": list(TASKS),
                "policy_inputs": ["image", "wrist_image", "pad_image", "state", "prompt"],
                "actions": "robosuite OSC_POSE deltas [dx, dy, dz, rx, ry, rz] and the tool command; `actions` are "
                           "the expert's labels, `executed` what was run (labels plus noise)",
                "source": "scripted experts using simulator state; labels only", "seed_start": args.seed_start, "scenes": args.scenes,
                **options, "git_commit": commit or None, "renderer": renderer,
                "source_sha256": {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in SOURCES},
                "wall_seconds": time.monotonic() - began, "summary": summary, "by_crowding": by_crowding, "episodes": episodes}
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=1))
    for task, row in summary.items():
        print(f"{task:12s} {row['successes']:5d}/{row['attempted']:5d}  mean frames {row['mean_frames']:4.0f}  placement error median "
              f"{row['placement_error_mm']['median']:.1f} max {row['placement_error_mm']['max']:.1f} mm  failures {row['failures']}")
    print("by crowding:", {key: f"{value[0]}/{value[1]}" for key, value in sorted(by_crowding.items(), key=lambda item: int(item[0].split("-")[0]))})
    if any(row["attempted"] and row["success_rate"] < args.min_success for row in summary.values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
