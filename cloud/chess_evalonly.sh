#!/usr/bin/env bash
# One closed-loop evaluation of a saved checkpoint on the chess-and-cards table.
#   EXP (run name)  STEP (checkpoint)  CONFIG  DATASET (names the normalization statistics)
#   STATE_INPUT (as the run was trained)  NAME (output folder)  EVAL_ARGS (chess_eval.py options)
# Output: runs/$EXP/eval/extra_step_$STEP/$NAME in the bucket, and an `EXTRA ...` line per task.
source "$(dirname "$0")/common.sh"
EXP="${EXP:?set EXP}"; STEP="${STEP:?set STEP}"; CONFIG="${CONFIG:-ttt_lora}"; DATASET="${DATASET:-chess_v1}"
DEMOS_DATASET="${DEMOS_DATASET:-$DATASET}"; NAME="${NAME:-trace}"
export TTT_REPO_ID="ttt/$DATASET" TTT_STATE_INPUT="${STATE_INPUT:-0}"
CKPT="$DATA/checkpoints/$CONFIG/$EXP/$STEP"; OUT="$DATA/runs/$EXP/eval/extra_step_$STEP"
REFERENCE="$DATA/demos/$DEMOS_DATASET/reference_frames.npz"
mkdir -p "$OUT" "$(dirname "$REFERENCE")"
cd "$WORK"
down "runs/$EXP/checkpoints/$STEP/params" "$CKPT/params"
down "runs/$EXP/checkpoints/$STEP/assets" "$CKPT/assets"
cp "/bucket/datasets/$DEMOS_DATASET/demos/train/reference_frames.npz" "$REFERENCE"
SERVE_MEM_FRACTION="${SERVE_MEM_FRACTION:-0.5}" serve "$CONFIG" "$CKPT" 8000 "$OUT/server.log"
# shellcheck disable=SC2086
"$SIM" chess_eval.py $EVAL_ARGS --workers "${EVAL_WORKERS:-6}" --reference-frames "$REFERENCE" \
  --output-dir "$OUT/$NAME" --label "$EXP step $STEP" >"$OUT/$NAME.log" 2>&1 || { echo "EVALUATION FAILED"; tail -30 "$OUT/$NAME.log"; }
stop_server
up "$OUT" "runs/$EXP/eval/extra_step_$STEP"
"$SIM" - "$OUT/$NAME/results.json" <<'PY'
import json, sys
data = json.load(open(sys.argv[1]))
for task, t in data["by_task"].items():
    print(f"EXTRA {task}: {t['successes']}/{t['trials']} failures {t['failures']}")
PY
echo "EXTRA_DONE $EXP $STEP $NAME"
