"""Replay recorded demonstrations and check that they reproduce.

For each sampled successful episode: reset to its seed, re-run the executed actions, and compare
the observation built before every step with the recorded one. This verifies that recorded
observations and actions are aligned, that the dataset's images are what an evaluator would
send a policy, and that the recorded outcome is real. Exits with status 4 on any mismatch.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from board_env import BoardEnv
from policy_io import policy_observation
from rollout import begin
from tasks import Evaluator, Task


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=8)
    parser.add_argument("--image-tolerance", type=float, default=1.0, help="mean absolute difference, 0-255")
    args = parser.parse_args()
    manifest = json.loads((args.dataset / "manifest.json").read_text())
    successes = [e for e in manifest["episodes"] if e.get("success")]
    chosen = [successes[i] for i in np.linspace(0, len(successes) - 1, min(args.episodes, len(successes))).astype(int)]
    env = BoardEnv(0)
    report, ok = [], True
    try:
        for entry in chosen:
            with np.load(args.dataset / entry["file"]) as data:
                episode = {key: data[key] for key in data.files}
            obs, *_ = begin(env, entry["seed"], entry.get("chain", [entry["task_name"]])[0])
            task = Task(**entry["task"])
            for action in episode["setup_executed"]:  # includes earlier tasks of a chain
                obs, *_ = env.step(action)
            evaluator = Evaluator(env, task)
            image_error = state_error = 0.
            for index, action in enumerate(episode["executed"]):
                inputs = policy_observation(obs, task.prompt)
                for key in ("image", "wrist_image", "pad_image"):
                    difference = np.abs(inputs[f"observation/{key}"].astype(np.int16) - episode[key][index].astype(np.int16))
                    image_error = max(image_error, float(difference.mean()))
                state_error = max(state_error, float(np.abs(inputs["observation/state"] - episode["state"][index]).max()))
                obs, *_ = env.step(action)
                evaluator.step(env)
            row = {"seed": entry["seed"], "task": entry["task_name"], "segment": entry.get("segment", 0), "prompt_matches": task.prompt == str(episode["prompt"]),
                   "replay_success": evaluator.result()["success"], "max_mean_image_difference": image_error,
                   "max_state_difference": state_error, "frames": len(episode["executed"])}
            row["ok"] = bool(row["prompt_matches"] and row["replay_success"] and image_error <= args.image_tolerance
                             and state_error < 1e-3)
            ok &= row["ok"]
            report.append(row)
            print(json.dumps(row), flush=True)
    finally:
        env.close()
    (args.dataset / "replay_check.json").write_text(json.dumps({"ok": ok, "episodes": report}, indent=1))
    if not ok:
        raise SystemExit(4)


if __name__ == "__main__":
    main()
