"""Record policy rollouts for the demo video.

Runs a fixed list of episodes against a policy server and saves, for each, the simulator state
after every control step plus what was instructed and how it was scored. No images are saved:
demo_render.py replays the states on any machine and renders them at video resolution, so
framing can be changed without running the policy again.

Several seeds are recorded per item so that the edit can choose; failures are kept and labelled.
"""
import argparse
import json
import multiprocessing
from pathlib import Path

import numpy as np

SINGLE = ("pick_card", "place_card", "pick_piece", "move_piece")


def specs():
    """(group, probe, tasks, seed, color): held-out test seeds (40000+) and control seeds (50000+)."""
    out = []
    for task in SINGLE:
        out += [("single", "none", (task,), 40000 + i, None) for i in range(4)]
    for pair in (("place_card", "move_piece"), ("move_piece", "place_card"), ("move_piece", "move_piece")):
        out += [("pair", "none", pair, 40000 + i, None) for i in range(5)]
    for triple in (("place_card", "move_piece", "move_piece"), ("move_piece", "place_card", "move_piece")):
        out += [("triple", "none", triple, 40000 + i, None) for i in range(6)]
    for task in ("pick_card", "place_card", "move_piece"):
        out += [("random_start", "random_start", (task,), 40000 + i, None) for i in range(5)]
    for seed in (50000, 50001):
        out += [("language", "none", ("pick_piece",), seed, color) for color in ("red", "blue", "green")]
    out += [("distractor", "distractor", ("move_piece",), 40000 + i, None) for i in range(3)]
    out += [("novel_color", "novel_color", (task,), 40000 + i, None) for task in ("pick_piece", "move_piece") for i in range(2)]
    out += [("dim_light", "dim_light", ("move_piece",), 40000 + i, None) for i in range(2)]
    out += [("paraphrase", "paraphrase", ("move_piece",), 40000 + i, None) for i in range(3)]
    return out


def blooper_specs(attempts=3):
    """Probe-suite failures of lora_v2 step 5000 worth showing, each run `attempts` times because the
    policy's sampling is not seeded per episode and a rerun need not fail the same way:
    the pawn ending up off the table (1-2 m from its square), and "grab the red piece", which
    closed on the pawn and never lifted it in all three of its scenes."""
    off_table = [("pawn_outside", 60016), ("camera_shift", 60016), ("random_start", 60005), ("dim_light", 60017)]
    grab = [("paraphrase", 60003), ("paraphrase", 60009), ("paraphrase", 60014)]
    out = [("off_table", probe, ("move_piece",), seed, None) for probe, seed in off_table]
    out += [("grab", probe, ("pick_piece",), seed, None) for probe, seed in grab]
    return [(f"{group}_{probe}_try{attempt}", probe, *rest) for group, probe, *rest in out for attempt in range(1, attempts + 1)]


SETS = {"demo": specs, "bloopers": blooper_specs,
        "off_table": lambda: [spec for spec in blooper_specs(8) if spec[0].startswith("off_table")]}


def record(env, spec, infer):
    """Run one spec; returns (states, entry). `segments` gives each instruction's frame range."""
    from probes import PROBES
    from rollout import run_policy, run_sequence
    from tasks import make_task
    group, probe_name, tasks, seed, color = spec
    states = []

    def on_step(obs, step):
        states.append(env.sim.get_state().flatten())

    if len(tasks) > 1:
        result = run_sequence(env, seed, list(tasks), infer, on_step=on_step)
        if result is None:
            return None, None
        segments, start = [], 0
        for part in result["parts"]:
            segments.append({"instruction": part["task"]["prompt"], "task": part["task"]["name"], "start": start,
                             "end": start + part["steps"], "success": bool(part["success"]), "failure": part["failure"]})
            start += part["steps"]
        success = bool(result["success"])
    else:
        prompt = make_task("pick_piece", color).prompt if color else None
        result = run_policy(env, seed, tasks[0], infer, prompt=prompt, on_step=on_step,
                            score_tasks=[make_task("pick_piece", color)] if color else (), probe=PROBES[probe_name])
        if result is None:
            return None, None
        scored = result["other_tasks"][prompt] if color else result
        success = bool(scored["success"])
        segments = [{"instruction": result["instructed_prompt"], "task": tasks[0], "start": 0, "end": len(states),
                     "success": success, "failure": scored["failure"]}]
    name = f"{group}_{'+'.join(tasks)}_{seed}" + (f"_{color}" if color else "")
    entry = {"name": name, "group": group, "probe": probe_name, "tasks": list(tasks), "seed": seed, "color": color,
             "segments": segments, "success": success, "frames": len(states)}
    return np.asarray(states), entry


def work(arguments):
    args, jobs = arguments
    from board_env import BoardEnv
    from eval_policy import connect
    from probes import PROBES
    client = connect(args.host, args.port)
    envs, entries = {}, []
    try:
        for spec in jobs:
            kwargs = PROBES[spec[1]].env_kwargs
            key = json.dumps(kwargs, sort_keys=True)
            if key not in envs:
                envs[key] = BoardEnv(0, **kwargs)
            states, entry = record(envs[key], spec, lambda observation: client.infer(observation)["actions"])
            if entry is None:
                print(json.dumps({"skipped": spec}), flush=True)
                continue
            np.savez_compressed(args.output / f"{entry['name']}.npz", states=states)
            entries.append(entry)
            print(json.dumps({key: entry[key] for key in ("name", "success", "frames")}), flush=True)
    finally:
        for env in envs.values():
            env.close()
    return entries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--label", default="", help="which checkpoint this is, stored in the manifest")
    parser.add_argument("--set", choices=sorted(SETS), default="demo", help="which list of episodes to record")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    jobs = SETS[args.set]()
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        entries = sum(pool.map(work, [(args, jobs[worker::args.workers]) for worker in range(args.workers)]), [])
    entries.sort(key=lambda entry: entry["name"])
    (args.output / "manifest.json").write_text(json.dumps({"label": args.label, "episodes": entries}, indent=1))
    print(f"Recorded {len(entries)} episodes, {sum(entry['success'] for entry in entries)} successful")


if __name__ == "__main__":
    main()
