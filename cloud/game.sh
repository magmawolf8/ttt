#!/usr/bin/env bash
# Long-horizon game and untrained-instruction tests (see eval_game.py) for several checkpoints.
#   RUNS: space-separated "EXP:CONFIG:STEP:DATASET:TESTS" (TESTS: game, compose or game+compose)
# Output: `GAME ...` and `COMPOSE ...` lines in the job log and runs/$EXP/eval/game_step_$STEP/ in the bucket.
source "$(dirname "$0")/common.sh"
N="${GAME_EPISODES:-40}"
cd "$WORK"
"$SIM" eval_game.py --policy expert --tests game --episodes "$N" --workers "$((CPUS - 1))" --output-dir "$DATA/game_expert" 2>&1 \
  | grep "^GAME" || echo "GAME FAILED expert"
for run in ${RUNS:?set RUNS}; do
  IFS=: read -r EXP CONFIG STEP DATASET TESTS <<<"$run"
  export TTT_REPO_ID="ttt/$DATASET"   # the config looks up normalization statistics under this name
  CKPT="$DATA/checkpoints/$CONFIG/$EXP/$STEP"; OUT="$DATA/runs/$EXP/eval/game_step_$STEP"
  mkdir -p "$OUT"
  down "runs/$EXP/checkpoints/$STEP/params" "$CKPT/params"
  down "runs/$EXP/checkpoints/$STEP/assets" "$CKPT/assets"
  SERVE_MEM_FRACTION="${SERVE_MEM_FRACTION:-0.5}" serve "$CONFIG" "$CKPT" 8000 "$OUT/server.log"
  # shellcheck disable=SC2086
  "$SIM" eval_game.py --tests ${TESTS//+/ } --episodes "$N" --workers "${EVAL_WORKERS:-6}" --label "$EXP step $STEP" \
    --output-dir "$OUT" >"$OUT/game.log" 2>&1 && grep -E "^(GAME|COMPOSE)" "$OUT/game.log" || { echo "GAME FAILED $EXP"; tail -15 "$OUT/game.log"; }
  stop_server
  up "$OUT" "runs/$EXP/eval/game_step_$STEP"
done
echo "GAMES_DONE"
