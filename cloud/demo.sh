#!/usr/bin/env bash
# Record policy rollouts for the demo video (see demo_record.py): simulator states only.
#   EXP (run name)  CONFIG  STEP (checkpoint)  DATASET (the run's training set)  SET (demo or bloopers)
# Output: $DATA/$SET on the instance and runs/$EXP/${SET}_step_$STEP/ in the bucket.
source "$(dirname "$0")/common.sh"
EXP="${EXP:?set EXP}"; CONFIG="${CONFIG:-ttt_lora}"; STEP="${STEP:?set STEP}"; DATASET="${DATASET:-board_v1}"
SET="${SET:-demo}"
export TTT_REPO_ID="ttt/$DATASET"   # the config looks up normalization statistics under this name
CKPT="$DATA/checkpoints/$CONFIG/$EXP/$STEP"; OUT="$DATA/$SET"
mkdir -p "$OUT"
cd "$WORK"
down "runs/$EXP/checkpoints/$STEP/params" "$CKPT/params"
down "runs/$EXP/checkpoints/$STEP/assets" "$CKPT/assets"
SERVE_MEM_FRACTION="${SERVE_MEM_FRACTION:-0.5}" serve "$CONFIG" "$CKPT" 8000 "$DATA/demo_server.log"
"$SIM" demo_record.py --set "$SET" --output "$OUT" --workers "${EVAL_WORKERS:-6}" --label "$EXP step $STEP" 2>&1 | grep -v "robosuite WARNING"
stop_server
up "$OUT" "runs/$EXP/${SET}_step_$STEP"
echo "DEMO_RECORDED $SET $EXP $STEP"
