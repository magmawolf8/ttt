"""Print per-task stage rates and failure reasons for every closed-loop evaluation of the given
runs, reading the mounted bucket. Lets results be read from a job log (see sky/read.yaml)."""
import json
from pathlib import Path
import sys

for run in sys.argv[1:]:
    root = Path("/bucket/runs") / run / "eval"
    paths = [p for p in root.glob("*/*/results.json") if p.parts[-2] != "open_loop"]
    for path in sorted(paths, key=lambda p: (len(p.parts[-3]), p.parts[-3], p.parts[-2])):
        data = json.loads(path.read_text())
        print(f"## {run} {path.parts[-3]} {path.parts[-2]}")
        for task, t in data.get("by_task", {}).items():
            stages = " ".join(f"{k}={v:.2f}" for k, v in t.get("stage_rates", {}).items())
            print(f"{task}: {t.get('successes')}/{t.get('trials')} | {stages} | failures {t.get('failures')} | "
                  f"median s {t.get('median_success_time_s')}")
        print("  overall:", json.dumps(data.get("overall"))[:400])
