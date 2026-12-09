"""Convert successful demonstrations (collect_demos.py output) to a LeRobot dataset for OpenPI.

Runs in OpenPI's environment. The dataset is written under $HF_LEROBOT_HOME/<repo-id>. After
writing, sampled frames are read back and compared with the source episodes.
"""
import argparse
import json
from pathlib import Path
import shutil

from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

IMAGES = ("image", "wrist_image", "pad_image")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, nargs="+",
                        help="one or more collected datasets; several are merged into one training set")
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--max-episodes-per-task", type=int)
    parser.add_argument("--clean-only", action="store_true", help="keep only episodes without noise or a perturbed start")
    args = parser.parse_args()
    manifests = [json.loads((directory / "manifest.json").read_text()) for directory in args.dataset]
    if any(m["format"] != "ttt-board-demos-v1" for m in manifests) or len({m["control_hz"] for m in manifests}) != 1:
        raise ValueError("Not board demonstration datasets recorded at one control rate")
    manifest = manifests[0]
    entries = [(directory, entry) for directory, m in zip(args.dataset, manifests) for entry in m["episodes"]]
    output = HF_LEROBOT_HOME / args.repo_id
    if output.exists():
        shutil.rmtree(output)
    dataset = LeRobotDataset.create(
        repo_id=args.repo_id, robot_type="panda", fps=manifest["control_hz"],
        features={**{key: {"dtype": "image", "shape": (224, 224, 3), "names": ["height", "width", "channel"]} for key in IMAGES},
                  "state": {"dtype": "float32", "shape": (8,), "names": ["state"]},
                  "actions": {"dtype": "float32", "shape": (7,), "names": ["actions"]}},
        image_writer_threads=8, image_writer_processes=4)
    kept, counts, frames = [], {}, 0
    for directory, entry in entries:
        if not entry.get("success"):
            continue  # failures and skipped seeds stay on disk and are never cloned
        if args.clean_only and (entry["noise_sigma"] > 0 or entry["perturbed_start"]):
            continue
        task = entry["task_name"]
        if args.max_episodes_per_task and counts.get(task, 0) >= args.max_episodes_per_task:
            continue
        counts[task] = counts.get(task, 0) + 1
        with np.load(directory / entry["file"]) as data:
            episode = {key: data[key] for key in (*IMAGES, "state", "actions", "prompt")}
        if episode["actions"].shape[1:] != (7,) or not np.isfinite(episode["actions"]).all():
            raise ValueError(f"Invalid actions in {entry['file']}")
        for index in range(len(episode["actions"])):
            dataset.add_frame({**{key: episode[key][index] for key in IMAGES}, "state": episode["state"][index],
                               "actions": episode["actions"][index], "task": str(episode["prompt"])})
        dataset.save_episode()
        kept.append(((directory, entry), frames))
        frames += len(episode["actions"])
    # Read back: first and last frame of a few episodes must equal the source.
    loaded = LeRobotDataset(args.repo_id)
    for (directory, entry), offset in kept[:: max(1, len(kept) // 6)]:
        with np.load(directory / entry["file"]) as data:
            for index in (0, len(data["actions"]) - 1):
                row = loaded[offset + index]
                image = (np.asarray(row["image"]).transpose(1, 2, 0) * 255).round().astype(np.uint8)
                if not (np.array_equal(image, data["image"][index]) and np.allclose(np.asarray(row["actions"]), data["actions"][index])
                        and row["task"] == str(data["prompt"])):
                    raise RuntimeError(f"Converted frame differs from source: {entry['file']} frame {index}")
    summary = {"repo_id": args.repo_id, "path": str(output), "episodes": len(kept), "frames": frames,
               "episodes_per_task": counts, "source": [str(directory) for directory in args.dataset],
               "episodes_per_source": {str(d): sum(1 for (source, _), _ in kept if source == d) for d in args.dataset},
               "read_back_check": "passed",
               "episodes_list": [{"seed": entry["seed"], "task_name": entry["task_name"]} for (_, entry), _ in kept]}
    (output / "ttt_conversion.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({key: value for key, value in summary.items() if key != "episodes_list"}, indent=1))


if __name__ == "__main__":
    main()
