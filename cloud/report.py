"""Summarize a training run from its log and evaluation results: loss curve, per-checkpoint
development success, open-loop action error, and the final held-out evaluation.

  report.py --run DIR            write DIR/summary.json and print a table
  report.py --run DIR --best     print the step with the best development success (ties: latest)
  report.py --norm-stats FILE    sanity-check normalization statistics (exit 6 if degenerate)
"""
import argparse
import json
from pathlib import Path
import re
import sys


def load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def compact(results):
    if results is None or "by_task" not in results:
        return None
    return {"overall": {key: results["overall"][key] for key in ("successes", "trials", "success_rate", "wilson_95")},
            "by_task": {task: {"successes": t["successes"], "trials": t["trials"], "wilson_95": t["wilson_95"],
                               "stage_rates": t.get("stage_rates"), "failures": t["failures"],
                               "first_task_successes": t.get("first_task_successes")} for task, t in results["by_task"].items()},
            "by_crowding": results.get("by_crowding"),
            "placement_error_mm": {task: t.get("placement_error_mm") for task, t in results["by_task"].items() if t.get("placement_error_mm")},
            "survived_instruction": results["by_task"].get("chain", {}).get("survived_instruction"),
            "median_inference_s": results.get("median_inference_s"), "renderer": results.get("renderer"),
            "render_difference": results.get("mean_pixel_difference_from_training_renders")}


def summarize(run):
    steps = {}
    for directory in sorted(run.glob("eval/step_*"), key=lambda p: int(p.name.split("_")[1])):
        step = int(directory.name.split("_")[1])
        open_loop = load(directory / "open_loop/open_loop.json")
        steps[step] = {"dev": compact(load(directory / "dev/results.json")),
                       "sequences": compact(load(directory / "sequences/results.json")),
                       "random_start": compact(load(directory / "random_start/results.json")),
                       "open_loop": open_loop and {"overall": open_loop["overall"], "by_task": open_loop["by_task"]}}
    loss = []
    log = run / "train.log"
    if log.exists():
        for match in re.finditer(r"Step (\d+): (.*)", log.read_text(errors="replace")):
            values = dict(re.findall(r"(\w+)=([-\d.e+naif]+)", match.group(2)))
            try:
                loss.append({"step": int(match.group(1)), **{key: float(value) for key, value in values.items()}})
            except ValueError:
                pass
    final = {}
    for directory in run.glob("eval/final_step_*"):
        sweep, blank = load(directory / "color_sweep/results.json"), load(directory / "blank_images/results.json")
        final = {"step": int(directory.name.split("_")[2]), "test": compact(load(directory / "test/results.json")),
                 "sequences": compact(load(directory / "sequences/results.json")),
                 "random_start": compact(load(directory / "random_start/results.json")),
                 "color_sweep": sweep and sweep.get("color_sweep"), "blank_images": compact(blank),
                 # the chess table's extra evaluations: held-out instances and chains of instructions
                 **{name: compact(load(directory / name / "results.json")) for name in ("squares", "knight", "green", "reworded", "chain")
                    if (directory / name / "results.json").exists()}}
    return {"run": run.name, "loss": loss, "checkpoints": steps, "final": final, "parameters": load(run / "parameters.json")}


def best_step(summary):
    """Highest mean success rate over the evaluations a checkpoint has: development scenes, and
    where they were run, task pairs back to back and random start poses."""
    scored = []
    for step, entry in summary["checkpoints"].items():
        rates = [entry[key]["overall"]["success_rate"] for key in ("dev", "sequences", "random_start") if entry.get(key)]
        if entry["dev"]:
            scored.append((sum(rates) / len(rates), step))
    if not scored:
        raise SystemExit("No development evaluations found")
    return max(scored)[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--best", action="store_true")
    parser.add_argument("--norm-stats", type=Path)
    args = parser.parse_args()
    if args.norm_stats:
        stats = json.loads(args.norm_stats.read_text())["norm_stats"]["actions"]
        spans = [high - low for low, high in zip(stats["q01"][:7], stats["q99"][:7])]
        print("action q01:", [round(v, 3) for v in stats["q01"][:7]], "q99:", [round(v, 3) for v in stats["q99"][:7]])
        state = json.loads(args.norm_stats.read_text())["norm_stats"]["state"]
        print("state q01:", [round(v, 3) for v in state["q01"][:8]], "q99:", [round(v, 3) for v in state["q99"][:8]])
        if min(spans) < .05:
            print("An action dimension is nearly constant; its normalization would amplify noise.", file=sys.stderr)
            raise SystemExit(6)
        return
    summary = summarize(args.run)
    if args.best:
        print(best_step(summary))
        return
    (args.run / "summary.json").write_text(json.dumps(summary, indent=1))
    if summary["loss"]:
        print("loss:", ", ".join(f"{row['step']}: {row.get('loss', float('nan')):.4f}" for row in summary["loss"][:: max(1, len(summary["loss"]) // 12)]))
    for step, entry in summary["checkpoints"].items():
        dev, open_loop = entry["dev"], entry["open_loop"]
        tasks = "  ".join(f"{task} {t['successes']}/{t['trials']}" for task, t in dev["by_task"].items()) if dev else "not evaluated"
        action = f"  | action MAE {open_loop['overall']['translation_mae']:.3f}, direction {open_loop['overall']['direction_cosine']:.2f}, tool {open_loop['overall']['tool_agreement']:.2f}" if open_loop else ""
        extra = ""
        if entry.get("sequences") and entry["sequences"].get("survived_instruction"):
            extra += f"  | chains of 6, still going after each instruction: {entry['sequences']['survived_instruction']} of {entry['sequences']['overall']['trials']}"
        elif entry.get("sequences"):
            pairs = entry["sequences"]["by_task"]
            extra += "  | pairs " + " ".join(f"{t['successes']}/{t['trials']}" for t in pairs.values())
        if entry.get("random_start"):
            extra += f"  | random start {entry['random_start']['overall']['successes']}/{entry['random_start']['overall']['trials']}"
        print(f"step {step:6d}: {tasks}{extra}{action}")
        if dev and dev.get("by_crowding"):
            print(f"step {step:6d}: by number of pieces on the table (successes/trials): {dev['by_crowding']}; placement error mm: "
                  + ", ".join(f"{task} {e['median']:.1f}" for task, e in dev["placement_error_mm"].items()))
    if summary["final"].get("test"):
        test = summary["final"]["test"]
        print(f"final (step {summary['final']['step']}), held-out:", "  ".join(
            f"{task} {t['successes']}/{t['trials']}" for task, t in test["by_task"].items()))
        print("  colour sweep:", summary["final"]["color_sweep"], "\n  blank images:",
              summary["final"]["blank_images"] and summary["final"]["blank_images"]["overall"])
        for key, label in (("sequences", "task pairs back to back"), ("random_start", "random start poses"),
                           ("squares", "held out: squares never used as a destination"), ("knight", "held out: knights never removed"),
                           ("green", "held out: green card never discarded"), ("reworded", "held out: wording"),
                           ("chain", "eight instructions in a row")):
            if summary["final"].get(key):
                print(f"  {label}:", "  ".join(f"{task} {t['successes']}/{t['trials']}" for task, t in summary["final"][key]["by_task"].items()),
                      "| total", summary["final"][key]["overall"],
                      *(["| still going after each instruction:", summary["final"][key]["survived_instruction"]]
                        if summary["final"][key].get("survived_instruction") else []))
        if test.get("by_crowding"):
            print("  held-out test by number of pieces on the table (successes/trials):", test["by_crowding"])
            print("  placement error, mm (median, 90th percentile):", {task: (round(e["median"], 1), round(e["p90"], 1)) for task, e in test["placement_error_mm"].items()})


if __name__ == "__main__":
    main()
