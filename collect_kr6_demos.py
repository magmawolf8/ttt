"""Record scripted KR 6 R900-2 card-pickup demonstrations for supervised training.

Same contact/recovery strategy and dataset layout as collect_panda_demos.py, on
the KR 6 scene and its RSI-style control path. The expert may read simulator
state to produce labels; saved model inputs contain only the inference images,
state and prompt. Setup perturbations are not labels. An episode is a success
only under the original criterion (attached, lowest card point >= 50 mm for 2 s)
and with no controller stop. Failed episodes are kept but marked.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from scipy.spatial.transform import Rotation

from episode_diagnostics import EpisodeDiagnostics
from kr6_card_sim import KR6CardSim, RESET_ROTATION

PROMPT = "Pick up the face-down card."
MODES = ("normal", "hover", "lateral", "tilted", "reattach")
SOURCES = ["collect_kr6_demos.py", "kr6_card_sim.py", "end_effector.py", "card_sim.py", "episode_diagnostics.py"]


def collect(sim, seed, mode, out):
    sim.physics_observer = None
    sim.reset(seed)
    rng = np.random.default_rng(seed + 98765)
    d = sim.data
    records = {k: [] for k in ("image", "wrist_image", "state", "actions", "time")}
    phases, telemetry = [], []
    diagnostics = None

    def card_position():
        return d.xpos[sim.card].copy()  # expert only

    def command(desired, on, phase=None, rotation=RESET_ROTATION):
        translation = np.clip((np.asarray(desired) - sim.position) / .05, -1, 1)
        orientation = Rotation.from_matrix(rotation @ sim.rotation.T).as_rotvec()
        action = np.r_[translation, np.clip(orientation / .5, -.3, .3), 1. if on else -1.].astype(np.float32)
        if phase is not None:
            inputs = sim.observation(PROMPT)
            for dest, source in [("image", "observation/image"), ("wrist_image", "observation/wrist_image"),
                                 ("state", "observation/state")]:
                records[dest].append(inputs[source].copy())
            records["actions"].append(action)
            records["time"].append(float(d.time))
            phases.append(phase)
            telemetry.append(diagnostics.snapshot(sim))
        sim.apply_policy_action(action)

    def move(target, steps, on=False, phase=None, rotation=RESET_ROTATION):
        start = sim.position.copy()
        for fraction in np.linspace(0, 1, steps):
            command(start + fraction * (np.asarray(target) - start), on, phase, rotation)

    # Unrecorded physical setup creates recoverable starting states (no teleporting).
    setup_attached = False
    on = False
    if mode == "normal":
        if seed % 2:  # half keep the evaluation start, half vary it
            move([rng.uniform(.40, .53), rng.uniform(-.11, .11), rng.uniform(.16, .27)], 35)
    else:
        card = card_position()
        offset = rng.uniform(-.012, .012, 2)
        height = rng.uniform(.02, .065)
        rotation = RESET_ROTATION
        if mode == "lateral":
            angle = rng.uniform(-np.pi, np.pi)
            offset = rng.uniform(.03, .065) * np.array([np.cos(angle), np.sin(angle)])
            height = rng.uniform(.018, .05)
        elif mode == "tilted":
            rotation = Rotation.from_rotvec(np.r_[rng.uniform(-.12, .12, 2), rng.uniform(-.3, .3)]).as_matrix() @ RESET_ROTATION
            height = rng.uniform(.022, .055)
        elif mode == "reattach":
            move([*card[:2], .04], 45)
            move([*card[:2], -.001], 55, True)
            for _ in range(25):
                if d.eq_active[sim.eq]:
                    break
                command([*card_position()[:2], -.001], True)
            setup_attached = bool(d.eq_active[sim.eq])
            if setup_attached:
                move([*card_position()[:2], .012], 25, True)
            command(sim.position.copy(), False)  # physical release
            move([*card_position()[:2], .04], 30, False)
            card = card_position()
            height = rng.uniform(.02, .055)
        on = bool(rng.integers(0, 2))
        move([*(card[:2] + offset), height], 45, on, rotation=rotation)

    diagnostics = EpisodeDiagnostics(sim, out)
    sim.physics_observer = diagnostics.physics_step
    initial = diagnostics.snapshot(sim)
    contact_offset = rng.uniform(-.006, .006, 2)
    for _ in range(2):
        xy = card_position()[:2] + contact_offset
        if sim.position[2] > .08:
            move([*xy, rng.uniform(.045, .065)], int(rng.integers(40, 66)), False, "approach")
        elif np.linalg.norm(sim.position[:2] - xy) > .018:
            move([*xy, max(.025, sim.position[2])], int(rng.integers(25, 41)), on, "recover_align")
        # A target a few mm below the pad gives a consistent downward label until contact.
        descent_step = rng.uniform(.008, .012)
        for _ in range(140):
            if d.eq_active[sim.eq]:
                break
            xy = card_position()[:2] + contact_offset
            command([*xy, max(-.004, sim.position[2] - descent_step)], True,
                    "contact" if sim.position[2] < .009 else "descend")
        if d.eq_active[sim.eq]:
            break
        move([*card_position()[:2], .03], 25, False, "recover_retry")
        contact_offset[:] = 0
    if d.eq_active[sim.eq]:
        position = sim.position.copy()
        height = rng.uniform(.10, .16)
        move([*position[:2], height], int(rng.integers(65, 91)), True, "lift")
        move([*position[:2], height], 48, True, "hold")
    sim.physics_observer = None
    arrays = {key: np.asarray(value) for key, value in records.items()}
    arrays["prompt"] = np.array(PROMPT)
    success = diagnostics.maximum_hold >= 2. - 1e-8 and sim.rsi.stop_reason is None
    return arrays, {"seed": seed, "mode": mode, "setup_attachment_before_release": setup_attached,
                    "source": "scripted KR 6 contact/recovery expert; setup perturbations excluded from labels",
                    "initial": initial, "frames": len(phases), "phases": phases,
                    "diagnostics": {"success": bool(success), "maximum_continuous_valid_hold_s": diagnostics.maximum_hold,
                                    "maximum_card_clearance_m": diagnostics.maximum_clearance,
                                    "controller_stop": sim.rsi.stop_reason},
                    "suction_events": list(sim.events)}, telemetry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-episodes", type=int, default=128)
    parser.add_argument("--validation-episodes", type=int, default=16)
    parser.add_argument("--seed-start", type=int, default=1000)
    args = parser.parse_args()
    if min(args.train_episodes, args.validation_episodes) < 1 or args.train_episodes > 10000:
        parser.error("Use 1-10000 training and at least 1 validation episode")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {"format": "kr6-hybrid-demos-v1", "robot": "KUKA KR 6 R900-2", "control_hz": 20,
                "policy_inputs": ["image", "wrist_image", "state", "prompt"],
                "actions": "seven values: TCP deltas x0.05 m / x0.5 rad; positive closes jaws + vacuum on",
                "source": "scripted expert; no scripted control used by evaluated policies",
                "profile": "contact-recovery", "episode_split": True, "episodes": [], "status": "collecting",
                "source_sha256": {name: hashlib.sha256(Path(name).read_bytes()).hexdigest() for name in SOURCES}}
    sim = KR6CardSim(args.seed_start)
    began = time.monotonic()
    try:
        for split, count, start in [("train", args.train_episodes, args.seed_start),
                                    ("validation", args.validation_episodes, args.seed_start + 10000)]:
            for index in range(count):
                arrays, metadata, telemetry = collect(sim, start + index, MODES[index % len(MODES)], args.output_dir)
                name = f"{split}_{index:04}"
                np.savez_compressed(args.output_dir / (name + ".npz"), **arrays)
                (args.output_dir / (name + "_evaluator.json")).write_text(json.dumps(telemetry, default=float))
                (args.output_dir / (name + ".json")).write_text(json.dumps(metadata, indent=2, default=float))
                entry = {"file": name + ".npz", "metadata": name + ".json", "split": split,
                         "seed": metadata["seed"], "frames": metadata["frames"], "mode": metadata["mode"],
                         "success": metadata["diagnostics"]["success"],
                         "sha256": hashlib.sha256((args.output_dir / (name + ".npz")).read_bytes()).hexdigest()}
                manifest["episodes"].append(entry)
                print(json.dumps(entry), flush=True)
                (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
        manifest.update(status="completed", wall_seconds=time.monotonic() - began)
    finally:
        sim.close()
        (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    failed = [e["file"] for e in manifest["episodes"] if not e["success"]]
    if failed:
        raise SystemExit(f"{len(failed)} demonstrations failed (kept, excluded from cloning): {failed}")


if __name__ == "__main__":
    main()
