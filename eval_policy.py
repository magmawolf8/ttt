"""Closed-loop evaluation of a policy on the board tasks, scored from simulator state.

Every task is evaluated on the same scene seeds. All scenes contain every object, so a policy
that succeeds at different tasks in the same scene must be following the instruction.

Policies:
  remote   an OpenPI policy server (websocket); the policy sees only `policy_observation`.
  expert   the scripted expert, through the same scoring, as the reference.

Controls (remote only):
  blank_images   all three images zeroed. A policy that still succeeds is not using vision.
  color_sweep    pick_piece once per pawn colour in each scene; reports wrong-pawn pickups.

Probes (--probe NAME, see probes.py) change one thing about the scene, its appearance or the
instruction, to measure generalization beyond the training distribution. --sequences runs
pairs of tasks back to back in one episode, with no reset between them.

Open-loop mode (--open-loop DATASET) compares predicted action chunks with held-out expert
labels instead of running the simulator.
"""
import argparse
import json
import multiprocessing
from pathlib import Path
import time

import numpy as np

from tasks import STAGES, TASKS


class Client:
    """OpenPI's websocket policy protocol, with patient connection handling.

    The server runs inference inside its event loop, so while it compiles or serves another
    client it answers neither handshakes nor keepalive pings. OpenPI's own client gives up
    after 10 s in that case; this one waits and retries.
    """

    def __init__(self, host, port, attempts=40):
        import websockets.sync.client
        from openpi_client import msgpack_numpy
        self.codec, self.packer = msgpack_numpy, msgpack_numpy.Packer()
        for attempt in range(attempts):
            try:
                self.socket = websockets.sync.client.connect(f"ws://{host}:{port}", compression=None, max_size=None,
                                                             open_timeout=300, ping_interval=None, close_timeout=10)
                self.metadata = msgpack_numpy.unpackb(self.socket.recv())
                return
            except (OSError, TimeoutError) as error:
                if attempt == attempts - 1:
                    raise
                print(f"Policy server not ready ({type(error).__name__}); retrying", flush=True)
                time.sleep(5)

    def infer(self, observation):
        self.socket.send(self.packer.pack(observation))
        response = self.socket.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Error in policy server:\n{response}")
        return self.codec.unpackb(response)


def connect(host, port):
    return Client(host, port)


def video_frame(obs, text):
    from PIL import Image, ImageDraw
    from board_env import CAMERAS
    frame = Image.fromarray(np.concatenate([obs[camera + "_image"][::-1] for camera in CAMERAS], axis=1))
    ImageDraw.Draw(frame).text((4, 4), text, fill="white")
    return np.asarray(frame)


def work(arguments):
    args, jobs, worker = arguments
    from board_env import BoardEnv
    from rollout import run_expert, run_policy
    from probes import PROBES
    from rollout import run_sequence
    from tasks import make_task
    probe = PROBES[args.probe]
    env = BoardEnv(0, **probe.env_kwargs)
    client = connect(args.host, args.port) if args.policy == "remote" else None
    latencies, results = [], []

    def infer(observation):
        if args.control == "blank_images":
            observation = {key: np.zeros_like(value) if key.endswith("image") else value for key, value in observation.items()}
        tick = time.monotonic()
        actions = client.infer(observation)["actions"]
        latencies.append(time.monotonic() - tick)
        return actions

    try:
        for index, (task_name, seed, color) in enumerate(jobs):
            began = time.monotonic()
            frames = []
            record = index < args.videos and worker == 0

            def on_step(obs, step):
                if record:
                    frames.append(video_frame(obs, f"{task_name} seed {seed} t={step / 20:.2f}s"))

            if "+" in task_name:
                result = run_sequence(env, seed, task_name.split("+"), infer if args.policy == "remote" else None,
                                      args.replan_steps, on_step=on_step)
            elif args.policy == "expert":
                outcome = run_expert(env, seed, task_name, probe=probe)
                result = None if outcome is None else outcome[0]
            else:
                prompt = make_task("pick_piece", color).prompt if color else None
                result = run_policy(env, seed, task_name, infer, args.replan_steps, prompt=prompt, on_step=on_step,
                                    score_tasks=[make_task("pick_piece", color)] if color else (), probe=probe)
                if result is not None and color:
                    instructed = result["other_tasks"][prompt]
                    result.update(instructed_color=color, instructed_success=instructed["success"],
                                  instructed_stages=instructed["stages"], instructed_wrong_object=instructed["wrong_object_moved"])
            if result is not None and frames:
                import imageio.v2 as imageio
                name = f"{task_name}_seed{seed}{'_' + color if color else ''}_{'success' if result['success'] else 'fail'}.mp4"
                imageio.mimwrite(args.output_dir / "videos" / name, frames, fps=20, macro_block_size=1)
            if result is None:
                result = {"seed": seed, "skipped": True}
            result.update(task_name=task_name, wall_seconds=time.monotonic() - began)
            results.append(result)
            print(json.dumps({key: result.get(key) for key in ("task_name", "seed", "success", "failure", "instructed_color",
                                                                 "instructed_success", "steps")}), flush=True)
    finally:
        env.close()
    return results, latencies


def summarize(results, tasks):
    from rollout import wilson
    summary = {}
    for task in tasks:
        rows = [r for r in results if r["task_name"] == task and not r.get("skipped")]
        successes = sum(r["success"] for r in rows)
        failures = {}
        for r in rows:
            if not r["success"]:
                failures[r["failure"]] = failures.get(r["failure"], 0) + 1
        if "+" in task:  # a sequence: how many got through the first task, and through all of them
            first = sum(r["completed"] >= 1 for r in rows)
            summary[task] = {"trials": len(rows), "successes": successes, "success_rate": successes / max(1, len(rows)),
                             "wilson_95": wilson(successes, len(rows)), "first_task_successes": first,
                             "later_tasks_given_first": [successes, first], "failures": failures,
                             "skipped": sum(r["task_name"] == task and bool(r.get("skipped")) for r in results)}
            continue
        times = [r["success_time_s"] for r in rows if r["success"]]
        summary[task] = {"trials": len(rows), "successes": successes, "success_rate": successes / max(1, len(rows)),
                         "wilson_95": wilson(successes, len(rows)),
                         "stage_rates": {stage: sum(r["stages"][stage] for r in rows) / max(1, len(rows)) for stage in STAGES[task]},
                         "failures": failures, "median_success_time_s": float(np.median(times)) if times else None,
                         # move_piece only: carried the pawn but left it in a square other than the instructed one
                         "left_in_another_square": sum(not r["success"] and r["stages"].get("lifted", False)
                                                       and r.get("final_square") not in (None, r["task"].get("square")) for r in rows),
                         "skipped": sum(r["task_name"] == task and bool(r.get("skipped")) for r in results)}
    trials = sum(s["trials"] for s in summary.values())
    successes = sum(s["successes"] for s in summary.values())
    return summary, {"trials": trials, "successes": successes, "success_rate": successes / max(1, trials),
                     "wilson_95": wilson(successes, trials)}


def open_loop(args):
    """Predicted chunk against the expert's labels on recorded observations, every `replan_steps` frames."""
    client = connect(args.host, args.port)
    manifest = json.loads((args.open_loop / "manifest.json").read_text())
    rows = []
    entries = [e for e in manifest["episodes"] if e.get("success")]
    for task in manifest["tasks"]:
        for entry in [e for e in entries if e["task_name"] == task][:args.episodes_per_task]:
            with np.load(args.open_loop / entry["file"]) as data:
                episode = {key: data[key] for key in data.files}
            count = len(episode["actions"])
            for start in range(0, count, args.replan_steps):
                observation = {f"observation/{key}": episode[key][start] for key in ("image", "wrist_image", "pad_image", "state")}
                observation["prompt"] = str(episode["prompt"])
                predicted = np.asarray(client.infer(observation)["actions"])[:args.replan_steps]
                label = episode["actions"][np.minimum(np.arange(start, start + len(predicted)), count - 1)]
                moving = np.linalg.norm(label[:, :3], axis=1) > .05
                cosine = np.sum(predicted[:, :3] * label[:, :3], axis=1) / (
                    np.linalg.norm(predicted[:, :3], axis=1) * np.linalg.norm(label[:, :3], axis=1) + 1e-9)
                rows.append({"task": task, "phase": str(episode["phases"][start]),
                             "translation_mae": float(np.abs(predicted[:, :3] - label[:, :3]).mean()),
                             "rotation_mae": float(np.abs(predicted[:, 3:6] - label[:, 3:6]).mean()),
                             "tool_agreement": float(np.mean((predicted[:, 6] > 0) == (label[:, 6] > 0))),
                             "direction_cosine": float(cosine[moving].mean()) if moving.any() else None})

    def aggregate(selection):
        cosines = [r["direction_cosine"] for r in selection if r["direction_cosine"] is not None]
        return {"anchors": len(selection), **{key: float(np.mean([r[key] for r in selection]))
                                             for key in ("translation_mae", "rotation_mae", "tool_agreement")},
                "direction_cosine": float(np.mean(cosines)) if cosines else None}

    report = {"dataset": str(args.open_loop), "overall": aggregate(rows),
              "by_task": {task: aggregate([r for r in rows if r["task"] == task]) for task in manifest["tasks"]},
              "by_phase": {phase: aggregate([r for r in rows if r["phase"] == phase]) for phase in sorted({r["phase"] for r in rows})}}
    (args.output_dir / "open_loop.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({"overall": report["overall"], "by_task": report["by_task"]}, indent=1))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["remote", "expert"], default="remote")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--tasks", nargs="+", default=list(TASKS), choices=TASKS)
    parser.add_argument("--seed-start", type=int, default=30000)
    parser.add_argument("--episodes-per-task", type=int, default=25)
    parser.add_argument("--seeds", type=int, nargs="+", help="explicit scene seeds instead of a range")
    parser.add_argument("--episodes-file", type=Path,
                        help="JSON with an `episodes_list` of {seed, task_name}: evaluate exactly those scenes with "
                             "those tasks (e.g. a training set's own episodes, written by openpi_ext/convert.py)")
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--videos", type=int, default=0, help="record this many episodes (first worker)")
    parser.add_argument("--control", choices=["none", "blank_images", "color_sweep"], default="none")
    parser.add_argument("--probe", default="none", help="generalization probe from probes.py (default: none)")
    parser.add_argument("--sequences", action="store_true",
                        help="run the task pairs in probes.SEQUENCES back to back instead of single tasks")
    parser.add_argument("--open-loop", type=Path, help="demonstration dataset to compare action predictions with")
    parser.add_argument("--reference-frames", type=Path,
                        help="reference_frames.npz of the training dataset; evaluation refuses to run if this "
                             "machine renders the scene differently")
    parser.add_argument("--label", default="", help="free text stored with the results, e.g. the checkpoint")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "videos").mkdir(exist_ok=True)
    if args.open_loop:
        return open_loop(args)
    from probes import PROBES, SEQUENCES
    if args.probe not in PROBES:
        parser.error(f"--probe must be one of {sorted(PROBES)}")
    seeds = args.seeds or list(range(args.seed_start, args.seed_start + args.episodes_per_task))
    render = {}
    if args.policy == "remote":
        from board_env import BoardEnv
        from rollout import compare_reference, renderer_name
        env = BoardEnv(0)
        render["renderer"] = renderer_name(env)
        if args.reference_frames:
            render["mean_pixel_difference_from_training_renders"] = compare_reference(env, args.reference_frames)
        # One inference before the workers start, so the server has compiled its model.
        from policy_io import policy_observation
        from rollout import begin
        tick = time.monotonic()
        connect(args.host, args.port).infer(policy_observation(begin(env, seeds[0], "pick_card")[0], "pick up the card"))
        render["first_inference_s"] = time.monotonic() - tick
        env.close()
        if max(render.get("mean_pixel_difference_from_training_renders", {"": 0.}).values()) > 2.:
            raise SystemExit(f"This machine renders the scene differently from the training data: {render}")
    if args.control == "color_sweep":
        from board_env import PAWNS
        jobs = [("pick_piece", seed, color) for seed in seeds for color in PAWNS]
        tasks = ["pick_piece"]
    else:
        tasks = [task for task in args.tasks if task in PROBES[args.probe].tasks]
        if args.sequences:
            tasks = ["+".join(pair) for pair in SEQUENCES]
        jobs = [(task, seed, None) for seed in seeds for task in tasks]
        if args.episodes_file:
            listed = json.loads(args.episodes_file.read_text())["episodes_list"]
            jobs = [(entry["task_name"], entry["seed"], None) for entry in listed]
            seeds, tasks = sorted({entry["seed"] for entry in listed}), [t for t in TASKS if any(e["task_name"] == t for e in listed)]
    began = time.monotonic()
    chunks = [(args, jobs[i::args.workers], i) for i in range(args.workers)]
    if args.workers == 1:
        outputs = [work(chunks[0])]
    else:
        with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
            outputs = pool.map(work, chunks)
    results = sorted((r for output in outputs for r in output[0]), key=lambda r: (r["task_name"], r["seed"]))
    latencies = [value for output in outputs for value in output[1]]
    report = {"policy": args.policy, "label": args.label, "control": args.control, "probe": args.probe,
              "sequences": args.sequences, "seeds": seeds,
              "replan_steps": args.replan_steps, "control_hz": 20, "episodes_file": str(args.episodes_file or ""), **render, "simulation_pauses_during_inference": True,
              "interval": "95% Wilson score", "wall_seconds": time.monotonic() - began,
              "median_inference_s": float(np.median(latencies)) if latencies else None}
    if args.control == "color_sweep":
        from rollout import wilson
        rows = [r for r in results if not r.get("skipped")]
        followed = sum(r["instructed_success"] for r in rows)
        scenes = {}
        for r in rows:
            scenes.setdefault(r["seed"], []).append(r["instructed_success"])
        report["color_sweep"] = {"trials": len(rows), "picked_instructed_pawn": followed,
                                 "rate": followed / max(1, len(rows)), "wilson_95": wilson(followed, len(rows)),
                                 "moved_a_different_pawn": sum(r["instructed_wrong_object"] for r in rows),
                                 "scenes_with_all_colors_correct": sum(all(v) and len(v) == 3 for v in scenes.values()),
                                 "scenes": len(scenes)}
    else:
        report["by_task"], report["overall"] = summarize(results, tasks)
    report["episodes"] = results
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({key: value for key, value in report.items() if key != "episodes"}, indent=1))


if __name__ == "__main__":
    main()
