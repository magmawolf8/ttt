#!/usr/bin/env bash
# Generalization probes for one trained checkpoint (see probes.py): the unchanged baseline and
# each probe on the same scene seeds, task pairs run back to back, and scripted-expert
# reference runs for the probes that change the physical scene.
#   EXP (run name)  CONFIG  STEP (checkpoint)  PROBE_EPISODES (scenes per task)  PROBES (subset)
#   DATASET (the run's training set, which names its normalization statistics)
#   DEMOS_DATASET (collection providing the reference renders; default DATASET)
# Seeds start at 60000: disjoint from training, validation, development, test and controls.
source "$(dirname "$0")/common.sh"
EXP="${EXP:?set EXP}"; CONFIG="${CONFIG:-ttt_lora}"; STEP="${STEP:?set STEP}"; DATASET="${DATASET:-board_v1}"; DEMOS_DATASET="${DEMOS_DATASET:-$DATASET}"
N="${PROBE_EPISODES:-25}"; WORKERS="${EVAL_WORKERS:-6}"
export TTT_REPO_ID="ttt/$DATASET"   # the config looks up normalization statistics under this name
PROBES="${PROBES:-none paraphrase novel_color distractor pawn_outside card_outside dim_light table_tint camera_shift random_start}"
CKPT="$DATA/checkpoints/$CONFIG/$EXP/$STEP"; OUT="$DATA/runs/$EXP/eval/probes_step_$STEP"
REFERENCE="$DATA/demos/$DEMOS_DATASET/reference_frames.npz"
mkdir -p "$OUT" "$(dirname "$REFERENCE")"
cd "$WORK"

line() {  # <label> <results.json>: one line per evaluation, readable from the job log
  "$SIM" - "$1" "$2" <<'PY'
import json, sys
label, data = sys.argv[1], json.load(open(sys.argv[2]))
parts = []
for task, t in data["by_task"].items():
    extra = f" (first task {t['first_task_successes']})" if "first_task_successes" in t else ""
    parts.append(f"{task} {t['successes']}/{t['trials']}{extra}")
overall = data["overall"]
print(f"PROBE {label}: " + "  ".join(parts) + f"  | total {overall['successes']}/{overall['trials']}"
      f" [{overall['wilson_95'][0]:.2f}, {overall['wilson_95'][1]:.2f}]")
for task, t in data["by_task"].items():
    if t["failures"]:
        note = f", left in another square {t['left_in_another_square']}" if t.get("left_in_another_square") else ""
        print(f"PROBE {label}:   {task} failures {t['failures']}{note}")
PY
}

# Expert references first: quick, and they show the changed scenes can be solved at all.
for probe in $PROBES; do
  case "$probe" in distractor|pawn_outside|card_outside)
    "$SIM" eval_policy.py --policy expert --probe "$probe" --seed-start 60000 --episodes-per-task "$N" \
      --workers "$((CPUS - 1))" --output-dir "$OUT/expert_$probe" >"$OUT/expert_$probe.log" 2>&1 \
      && line "expert $probe" "$OUT/expert_$probe/results.json" || echo "PROBE FAILED expert $probe";;
  esac
done
if [ "${SEQUENCES:-1}" = 1 ]; then
  "$SIM" eval_policy.py --policy expert --sequences --seed-start 60000 --episodes-per-task "$N" \
    --workers "$((CPUS - 1))" --output-dir "$OUT/expert_sequences" >"$OUT/expert_sequences.log" 2>&1 \
    && line "expert sequences" "$OUT/expert_sequences/results.json" || echo "PROBE FAILED expert sequences"
fi

down "runs/$EXP/checkpoints/$STEP/params" "$CKPT/params"
down "runs/$EXP/checkpoints/$STEP/assets" "$CKPT/assets"
(aws s3 cp --only-show-errors "$REMOTE/datasets/$DEMOS_DATASET/demos/train/reference_frames.npz" "$REFERENCE" 2>/dev/null \
  || cp "/bucket/datasets/$DEMOS_DATASET/demos/train/reference_frames.npz" "$REFERENCE")
SERVE_MEM_FRACTION="${SERVE_MEM_FRACTION:-0.5}" serve "$CONFIG" "$CKPT" 8000 "$OUT/server.log"
for probe in $PROBES; do
  "$SIM" eval_policy.py --probe "$probe" --seed-start 60000 --episodes-per-task "$N" --workers "$WORKERS" --videos 6 \
    --reference-frames "$REFERENCE" --output-dir "$OUT/$probe" --label "$EXP step $STEP" >"$OUT/$probe.log" 2>&1 \
    && line "$probe" "$OUT/$probe/results.json" || { echo "PROBE FAILED $probe"; tail -15 "$OUT/$probe.log"; }
  up "$OUT" "runs/$EXP/eval/probes_step_$STEP"
done
if [ "${SEQUENCES:-1}" = 1 ]; then
  "$SIM" eval_policy.py --sequences --seed-start 60000 --episodes-per-task "$N" --workers "$WORKERS" --videos 9 \
    --reference-frames "$REFERENCE" --output-dir "$OUT/sequences" --label "$EXP step $STEP" >"$OUT/sequences.log" 2>&1 \
    && line "sequences" "$OUT/sequences/results.json" || { echo "PROBE FAILED sequences"; tail -15 "$OUT/sequences.log"; }
fi
stop_server
up "$OUT" "runs/$EXP/eval/probes_step_$STEP"
echo "PROBES_DONE $EXP $STEP"
