"""Run pi0.5 on the KUKA KR 6 R900-2 card scene (hybrid jaw + vacuum tool).

Learned actions only: each 10-action chunk is executed 5 steps at a time through
the KR 6 RSI-style control path (kr6_card_sim.py). Card ground truth is used only
by reset, the suction mechanism and the evaluator. A controller stop (limit or
following-error violation) ends the episode, as it would halt the real robot.

    .venv-mlx/bin/python run_kr6_card.py --seeds 42 43 44
    .venv-mlx/bin/mjpython run_kr6_card.py --viewer --seeds 44
"""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw

from episode_diagnostics import EpisodeDiagnostics
from kr6_card_sim import KR6CardSim
from panda_policy import load_panda_policy, peak_memory_bytes

ROOT = Path(__file__).resolve().parent
PROMPT = "Pick up the face-down card."
SOURCES = ["run_kr6_card.py", "kr6_card_sim.py", "end_effector.py", "card_sim.py", "episode_diagnostics.py",
           "panda_policy.py", "pi05_mlx.py", "assets/kr6_r900_2/kr6_r900_2.json",
           "assets/end_effector/end_effector.json", "assets/end_effector/kr6_adapter.json",
           "assets/scene.xml", "assets/policy_profiles.json", "assets/runtime_config.json"]


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def frame(sim, sample, label):
    canvas = Image.new("RGB", (704, 500), "#111821")
    canvas.paste(Image.fromarray(sim.render(width=448, height=448)), (8, 44))
    canvas.paste(Image.fromarray(sim.render("wrist", 224, 224)), (472, 44))
    draw = ImageDraw.Draw(canvas)
    draw.text((8, 8), f"{label} | KR 6 R900-2 + hybrid tool | t = {sample['t']:05.2f} s", fill="white")
    draw.text((8, 24), f"Tool {'CLOSED / vacuum ON' if sample['suction'] else 'OPEN / vacuum OFF'} | "
                       f"attached {sample['attached']} | card lift {sample['card_clearance_m'] * 1000:.0f} mm | "
                       f"cup-card gap {sample['tcp_to_card_surface_m'] * 1000:.0f} mm", fill="#91d9ff")
    draw.text((472, 276), "Wrist camera", fill="white")
    stop = sim.rsi.stop_reason
    if stop:
        draw.text((472, 300), f"CONTROLLER STOP: {stop['reason']} A{stop['axes']}", fill="#ff7b72")
    return np.asarray(canvas)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mlx", "cuda"], default="mlx")
    parser.add_argument("--checkpoint", type=Path, help="Fine-tuned MLX bundle (default: pretrained pi05_libero)")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--policy-noise-seed", type=int, default=42)
    parser.add_argument("--seconds", type=float, default=20.)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--viewer", action="store_true", help="On macOS, launch using mjpython")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args(argv)
    steps = round(args.seconds * 20)
    if steps <= 0 or not 1 <= args.replan_steps <= 10:
        parser.error("Use a positive duration and 1-10 replan steps")
    out = args.output_dir or ROOT / "runs" / ("kr6_card_" + datetime.now().strftime("%Y%m%d_%H%M%S"))
    out.mkdir(parents=True, exist_ok=False)
    for name in SOURCES:
        (out / "source" / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, out / "source" / name)
    report = {"status": "starting", "robot": "KUKA KR 6 R900-2", "tool": "hybrid jaw + vacuum (R4 compact)",
              "controller": "RSI-style 4 ms joint streaming; client IK + trajectory generation",
              "learned_policy_only": True, "controller_uses_card_ground_truth": False,
              "prompt": PROMPT, "scene_seeds": args.seeds, "policy_noise_seed": args.policy_noise_seed,
              "seconds_per_trial": args.seconds, "replan_steps": args.replan_steps, "control_hz": 20,
              "simulation_pauses_during_inference": True,
              "action_mapping": {"first_six": "TCP deltas x0.05 m / x0.5 rad in the base frame",
                                 "seventh": "positive: jaws close + vacuum on; nonpositive: open + off"},
              "source_sha256": {name: sha256(ROOT / name) for name in SOURCES}, "episodes": []}
    sim = policy = viewer = None
    try:
        sim = KR6CardSim(args.seeds[0])
        sim.render()  # create the graphics context before loading the GPU backend
        policy = load_panda_policy(args.backend, seed=args.policy_noise_seed, checkpoint=args.checkpoint)
        finetuned = "finetuning" in policy.metadata
        label = "fine-tuned pi0.5" if finetuned else "pretrained pi0.5 (LIBERO)"
        report.update(model=policy.metadata, policy=label, training_performed=finetuned)
        for trial, seed in enumerate(args.seeds):
            episode = out / f"episode_{trial:03}_seed_{seed}"
            episode.mkdir()
            sim.physics_observer = None
            sim.reset(seed)
            diagnostics = EpisodeDiagnostics(sim, episode)
            sim.physics_observer = diagnostics.physics_step
            initial = diagnostics.snapshot(sim)
            (episode / "initial_state_evaluator_only.json").write_text(json.dumps(initial, indent=2))
            if args.viewer:
                import mujoco.viewer
                viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
                viewer.cam.lookat[:], viewer.cam.distance = [.35, 0, .2], 1.4
                viewer.cam.azimuth, viewer.cam.elevation = 150, -25
            policy.reset_seed(args.policy_noise_seed)
            executed, latencies, chunk, began = 0, [], 0, time.monotonic()
            with imageio.get_writer(episode / "rollout.mp4", fps=20, macro_block_size=1) as video:
                video.append_data(frame(sim, initial, label))
                while executed < steps and sim.rsi.stop_reason is None:
                    inputs = sim.observation(PROMPT)
                    np.savez_compressed(episode / f"observation_{chunk:03}.npz", **inputs)
                    tick = time.monotonic()
                    actions = np.asarray(policy.infer(inputs)["actions"])
                    latencies.append(time.monotonic() - tick)
                    np.save(episode / f"actions_{chunk:03}.npy", actions)
                    np.save(episode / f"noise_{chunk:03}.npy", policy.last_noise)
                    for action in actions[:min(args.replan_steps, steps - executed)]:
                        sim.apply_policy_action(action)
                        executed += 1
                        sample = diagnostics.snapshot(sim)
                        video.append_data(frame(sim, sample, label))
                        if viewer is not None:
                            viewer.sync()
                        if sim.rsi.stop_reason:
                            break
                    print(json.dumps({"seed": seed, "chunk": chunk, "step": executed,
                                      "gap_mm": round(sample["tcp_to_card_surface_m"] * 1000, 1),
                                      "lift_mm": round(sample["card_clearance_m"] * 1000, 1),
                                      "attached_steps": diagnostics.attachment_steps,
                                      "hold_s": round(diagnostics.maximum_hold, 3)}), flush=True)
                    chunk += 1
            if viewer is not None:
                viewer.close()
                viewer = None
            sim.physics_observer = None
            result = {"scene_seed": seed, "steps": executed, "wall_seconds": time.monotonic() - began,
                      "median_inference_s": float(np.median(latencies)), "initial": initial,
                      "controller_stop": sim.rsi.stop_reason, "suction_events": list(sim.events),
                      **diagnostics.save(sim)}
            if sim.rsi.stop_reason and not result["success"]:
                result["failure_category"] = "controller_stop"
            (episode / "result.json").write_text(json.dumps(result, indent=2, default=float))
            report["episodes"].append(result)
            (out / "results.json").write_text(json.dumps(report, indent=2, default=float))
        report.update(status="completed", successes=sum(e["success"] for e in report["episodes"]),
                      completed_trials=len(report["episodes"]))
        print(json.dumps({"successes": report["successes"], "trials": report["completed_trials"], "output": str(out)}))
    except BaseException as error:
        report.update(status="error", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        if viewer is not None:
            viewer.close()
        if sim is not None:
            sim.close()
        if policy is not None:
            report[f"{args.backend}_peak_memory_bytes"] = peak_memory_bytes(args.backend)
        (out / "results.json").write_text(json.dumps(report, indent=2, default=float))


if __name__ == "__main__":
    main()
