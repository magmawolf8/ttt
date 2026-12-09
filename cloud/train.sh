#!/usr/bin/env bash
# Train one configuration, evaluating every saved checkpoint in simulation as it appears, then
# run the final held-out evaluation on the checkpoint that did best on the development scenes.
# Safe to restart: checkpoints, evaluations and logs live in the bucket and the run resumes.
#   EXP (run name, required)  CONFIG (ttt_lora | ttt_expert)  DATASET  STEPS  BATCH
#   EVAL_DURING_TRAINING (1: share the GPU with a policy server while training)
#   DEMOS_DATASET (collection that provides validation demos and reference renders; default DATASET)
#   EVAL_TRAINING_EPISODES (1: evaluate checkpoints on the training set's own scenes and tasks
#                           instead of development scenes: the overfit check)
#   INIT_FROM, NORM_FROM, PEAK_LR, WARMUP (continued training, see below)
#   STATE_INPUT (1: the model also gets the arm state, as numbers in its prompt)
#   EXTRA_EVALS (1: also evaluate task pairs run back to back and single tasks from random
#                tool poses at every checkpoint; the best checkpoint is chosen on all three)
#   SCENE (board: the 3x3 board with eval_policy.py; chess: the chess-and-cards table with
#          chess_eval.py, where EXTRA_EVALS adds chains of six instructions per checkpoint and
#          the final evaluation adds the held-out instances and chains of eight)
source "$(dirname "$0")/common.sh"
CONFIG="${CONFIG:-ttt_lora}"; EXP="${EXP:?set EXP}"; DATASET="${DATASET:-board_v1}"; STEPS="${STEPS:-8000}"
export TTT_REPO_ID="ttt/$DATASET" TTT_STEPS="$STEPS"
DEMOS_DATASET="${DEMOS_DATASET:-$DATASET}"
RUN="$DATA/runs/$EXP"; CKPT="$DATA/checkpoints/$CONFIG/$EXP"; DEMOS="$DATA/demos/$DEMOS_DATASET"
EVAL_WORKERS="${EVAL_WORKERS:-4}"; DEV_EPISODES="${DEV_EPISODES:-25}"; TEST_EPISODES="${TEST_EPISODES:-100}"
SCENE="${SCENE:-board}"
mkdir -p "$RUN/eval" "$CKPT" "$DEMOS"
cd "$WORK"

stamp() { echo "[$(date -u +%H:%M:%S)] $*"; }
stamp "copying the dataset from the bucket"
down "datasets/$DATASET/lerobot" "$HF_LEROBOT_HOME/ttt/$DATASET"
stamp "dataset copied: $(du -sh "$HF_LEROBOT_HOME/ttt/$DATASET" | cut -f1)"
down "datasets/$DEMOS_DATASET/demos/val" "$DEMOS/val"
down "runs/$EXP/eval" "$RUN/eval"
REFERENCE="$DEMOS/reference_frames.npz"
(aws s3 cp --only-show-errors "$REMOTE/datasets/$DEMOS_DATASET/demos/train/reference_frames.npz" "$REFERENCE" 2>/dev/null \
  || cp "/bucket/datasets/$DEMOS_DATASET/demos/train/reference_frames.npz" "$REFERENCE")
[ -f "$HF_LEROBOT_HOME/ttt/$DATASET/meta/info.json" ] || { echo "Dataset ttt/$DATASET is not in the bucket"; exit 1; }

# Continued training: start from an earlier checkpoint (INIT_FROM, a checkpoint directory in the
# bucket) with its learning-rate settings, and keep that run's normalization (NORM_FROM, its
# norm_stats.json): recomputing it would rescale inputs and actions the model has already learned.
if [ -n "${INIT_FROM:-}" ]; then
  [ -d "$DATA/init/params" ] || down "$INIT_FROM/params" "$DATA/init/params"
  export TTT_BASE="$DATA/init/params"
  echo "Starting from $INIT_FROM"
fi
export TTT_STATE_INPUT="${STATE_INPUT:-0}"   # read by training and by the policy server
[ -n "${PEAK_LR:-}" ] && export TTT_PEAK_LR="$PEAK_LR"
[ -n "${WARMUP:-}" ] && export TTT_WARMUP="$WARMUP"

# Normalization statistics from the training split only.
STATS="$DATA/assets/$CONFIG/ttt/$DATASET/norm_stats.json"
if ! exists "runs/$EXP/assets/ttt/$DATASET/norm_stats.json"; then
  # From a random sample of frames: every frame's three images are decoded on the way, so the
  # whole of a large dataset takes hours (2 h per million frames) for no gain in the statistics.
  stamp "computing normalization statistics from up to ${NORM_FRAMES:-100000} frames"
  (cd "$DATA" && "$PI" "$WORK/openpi_ext/cli.py" norm-stats --config-name "$CONFIG" --max-frames "${NORM_FRAMES:-100000}" 2>&1 \
     | stdbuf -oL tr '\r' '\n' | awk '/Computing stats|Generating train split/ { if (++n % 400) next } { print; fflush() }')
  stamp "normalization statistics done"
  if [ -n "${NORM_FROM:-}" ]; then
    echo "This dataset's own statistics (not used):"; "$SIM" cloud/report.py --norm-stats "$STATS" || true
    cp "$STATS" "$RUN/norm_stats_of_this_dataset.json"
    downfile "$NORM_FROM" "$STATS"
    echo "Normalization reused from $NORM_FROM:"
  fi
  up "$DATA/assets/$CONFIG" "runs/$EXP/assets"
else
  down "runs/$EXP/assets" "$DATA/assets/$CONFIG"
fi
"$SIM" cloud/report.py --norm-stats "$STATS"

# Resume from the newest checkpoint whose upload completed (an instance can be lost mid-upload).
LATEST=""
for step in $( (aws s3 ls "$REMOTE/runs/$EXP/checkpoints/" 2>/dev/null | awk '{print $2}' | tr -d / ; ls "/bucket/runs/$EXP/checkpoints" 2>/dev/null) \
               | grep -E '^[0-9]+$' | sort -n); do
  if exists "runs/$EXP/checkpoints/$step/UPLOADED"; then LATEST="$step"; fi
done
MODE=--overwrite
if [ -n "$LATEST" ]; then
  echo "Resuming $EXP from step $LATEST"
  down "runs/$EXP/checkpoints/$LATEST" "$CKPT/$LATEST"
  (aws s3 cp --only-show-errors "$REMOTE/runs/$EXP/train.log" "$RUN/train.log" 2>/dev/null \
    || cp "/bucket/runs/$EXP/train.log" "$RUN/train.log" 2>/dev/null || true)
  MODE=--resume
fi

evaluate_step() {  # <step>: open-loop action error on validation demos, then closed-loop development scenes
  local step="$1" out="$RUN/eval/step_$1"
  mkdir -p "$out"
  serve "$CONFIG" "$CKPT/$step" 8000 "$out/server.log" || { stop_server; return 1; }
  "$SIM" eval_policy.py --open-loop "$DEMOS/val" --episodes-per-task "${OPEN_LOOP_EPISODES:-4}" \
    --output-dir "$out/open_loop" --label "$EXP step $step" >"$out/open_loop.log" 2>&1 || echo "open-loop evaluation failed at step $step"
  if [ "$SCENE" = chess ]; then
    if [ "${EVAL_TRAINING_EPISODES:-0}" = 1 ]; then SEEDS=(--episodes-file "$HF_LEROBOT_HOME/ttt/$DATASET/ttt_conversion.json" --starts reset); else SEEDS=(--seed-start 30000 --episodes-per-task "$DEV_EPISODES"); fi
    "$SIM" chess_eval.py "${SEEDS[@]}" --workers "$EVAL_WORKERS" --videos 4 --reference-frames "$REFERENCE" \
      --output-dir "$out/dev" --label "$EXP step $step" >"$out/dev.log" 2>&1 || { tail -20 "$out/dev.log"; stop_server; return 1; }
    if [ "${EXTRA_EVALS:-0}" = 1 ]; then  # six instructions in a row with no reset
      "$SIM" chess_eval.py --chain 6 --seed-start 31000 --episodes-per-task "${EXTRA_EPISODES:-15}" --workers "$EVAL_WORKERS" --videos 2 \
        --output-dir "$out/sequences" --label "$EXP step $step" >"$out/sequences.log" 2>&1 || echo "chain evaluation failed at step $step"
    fi
    stop_server
    up "$out" "runs/$EXP/eval/step_$step"
    "$SIM" cloud/report.py --run "$RUN" 2>/dev/null | sed "s/^/[eval after step $step] /"
    return 0
  fi
  if [ "${EVAL_TRAINING_EPISODES:-0}" = 1 ]; then SEEDS=(--episodes-file "$HF_LEROBOT_HOME/ttt/$DATASET/ttt_conversion.json"); else SEEDS=(--seed-start 30000 --episodes-per-task "$DEV_EPISODES"); fi
  "$SIM" eval_policy.py "${SEEDS[@]}" --workers "$EVAL_WORKERS" --videos 4 --reference-frames "$REFERENCE" \
    --output-dir "$out/dev" --label "$EXP step $step" >"$out/dev.log" 2>&1 || { tail -20 "$out/dev.log"; stop_server; return 1; }
  if [ "${EXTRA_EVALS:-0}" = 1 ]; then  # task pairs back to back, and single tasks from random tool poses
    "$SIM" eval_policy.py --sequences --seed-start 30000 --episodes-per-task "${EXTRA_EPISODES:-15}" --workers "$EVAL_WORKERS" --videos 3 \
      --output-dir "$out/sequences" --label "$EXP step $step" >"$out/sequences.log" 2>&1 || echo "sequence evaluation failed at step $step"
    "$SIM" eval_policy.py --probe random_start --seed-start 30000 --episodes-per-task "${EXTRA_EPISODES:-15}" --workers "$EVAL_WORKERS" --videos 3 \
      --output-dir "$out/random_start" --label "$EXP step $step" >"$out/random_start.log" 2>&1 || echo "random-start evaluation failed at step $step"
  fi
  stop_server
  up "$out" "runs/$EXP/eval/step_$step"
  # Print the table so far into the job log, where it can be read without bucket access.
  "$SIM" cloud/report.py --run "$RUN" 2>/dev/null | sed "s/^/[eval after step $step] /"
}

watch() {  # upload each finished checkpoint, evaluate it, keep the bucket's log and summary current
  set +e   # a failed upload or evaluation is retried on the next pass, never fatal to training
  while true; do
    local pending=0 finished=0
    # Decide before listing: the last checkpoint may land while an earlier one is being evaluated.
    [ -f "$RUN/TRAINING_DONE" ] && finished=1
    for dir in $(ls -d "$CKPT"/[0-9]* 2>/dev/null | sort -V); do
      local step; step="$(basename "$dir")"
      [[ "$step" =~ ^[0-9]+$ ]] || continue   # skip checkpoints still being written
      if ! exists "runs/$EXP/checkpoints/$step/UPLOADED"; then
        up "$dir" "runs/$EXP/checkpoints/$step" && date -u +%FT%TZ >"$RUN/uploaded" && upfile "$RUN/uploaded" "runs/$EXP/checkpoints/$step/UPLOADED"
      fi
      local tries="$RUN/eval/failures_$step"
      if [ ! -f "$RUN/eval/step_$step/dev/results.json" ] && [ "$(cat "$tries" 2>/dev/null || echo 0)" -lt 3 ]; then
        if [ "${EVAL_DURING_TRAINING:-1}" = 1 ] || [ -f "$RUN/TRAINING_DONE" ]; then
          if ! evaluate_step "$step"; then
            echo $(( $(cat "$tries" 2>/dev/null || echo 0) + 1 )) >"$tries"
            echo "EVALUATION FAILED for step $step (attempt $(cat "$tries") of 3)"; pending=1
          fi
        else pending=1; fi
      fi
    done
    "$SIM" cloud/report.py --run "$RUN" >/dev/null 2>&1 || true
    upfile "$RUN/train.log" "runs/$EXP/train.log" 2>/dev/null || true
    [ -f "$RUN/summary.json" ] && upfile "$RUN/summary.json" "runs/$EXP/summary.json"
    [ -f "$RUN/gpu.log" ] && upfile "$RUN/gpu.log" "runs/$EXP/gpu.log"
    if [ "$finished" = 1 ] && [ "$pending" = 0 ]; then break; fi
    sleep 60
  done
}

nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 30 >>"$RUN/gpu.log" 2>/dev/null &
GPU_LOG_PID=$!
rm -f "$RUN/TRAINING_DONE"
watch &
WATCH_PID=$!
trap 'kill $WATCH_PID $GPU_LOG_PID 2>/dev/null || true' EXIT

(cd "$DATA" && XLA_PYTHON_CLIENT_MEM_FRACTION="${TRAIN_MEM_FRACTION:-0.74}" "$PI" "$WORK/openpi_ext/cli.py" train "$CONFIG" \
   --exp-name "$EXP" "$MODE" --batch-size "${BATCH:-32}" --save-interval "${SAVE_INTERVAL:-1000}" \
   --keep-period "${SAVE_INTERVAL:-1000}" --log-interval "${LOG_INTERVAL:-100}" --num-workers "${DATA_WORKERS:-3}" 2>&1) \
  | tr '\r' '\n' | grep --line-buffered -v "value: (" | tee -a "$RUN/train.log" | grep --line-buffered -E "^Step |Error|error|Traceback|Killed|RESOURCE" || true
# OpenPI writes its last checkpoint at step STEPS-1; its presence is the success signal.
[ -d "$CKPT/$((STEPS - 1))" ] || { echo "TRAINING FAILED"; tail -40 "$RUN/train.log"; upfile "$RUN/train.log" "runs/$EXP/train.log"; exit 1; }
touch "$RUN/TRAINING_DONE"
wait "$WATCH_PID"

# Final evaluation: untouched test scenes on the checkpoint chosen by development success.
BEST="$("$SIM" cloud/report.py --run "$RUN" --best)"
echo "Best development checkpoint: step $BEST"
FINAL="$RUN/eval/final_step_$BEST"; mkdir -p "$FINAL"
if [ "${FINAL_EVAL:-1}" = 1 ] && [ ! -f "$FINAL/test/results.json" ] && [ "$SCENE" = chess ]; then
  [ -d "$CKPT/$BEST" ] || down "runs/$EXP/checkpoints/$BEST" "$CKPT/$BEST"
  serve "$CONFIG" "$CKPT/$BEST" 8000 "$FINAL/server.log"
  final() {  # <name> <chess_eval.py arguments...>
    local name="$1"; shift
    "$SIM" chess_eval.py "$@" --workers "$EVAL_WORKERS" --output-dir "$FINAL/$name" --label "$EXP step $BEST" >"$FINAL/$name.log" 2>&1 \
      || { echo "final $name evaluation failed"; tail -5 "$FINAL/$name.log"; }
  }
  final test --seed-start 40000 --episodes-per-task "$TEST_EPISODES" --videos 8 --reference-frames "$REFERENCE"
  for split in squares knight green reworded; do
    final "$split" --split "$split" --seed-start 50000 --episodes-per-task "${SPLIT_EPISODES:-40}" --videos 3
  done
  final chain --chain 8 --seed-start 60000 --episodes-per-task "${CHAIN_EPISODES:-40}" --videos 4
  final blank_images --control blank_images --seed-start 50000 --episodes-per-task "${BLANK_EPISODES:-5}"
  stop_server
  up "$FINAL" "runs/$EXP/eval/final_step_$BEST"
elif [ "${FINAL_EVAL:-1}" = 1 ] && [ ! -f "$FINAL/test/results.json" ]; then
  [ -d "$CKPT/$BEST" ] || down "runs/$EXP/checkpoints/$BEST" "$CKPT/$BEST"
  serve "$CONFIG" "$CKPT/$BEST" 8000 "$FINAL/server.log"
  "$SIM" eval_policy.py --seed-start 40000 --episodes-per-task "$TEST_EPISODES" --workers "$EVAL_WORKERS" --videos 8 \
    --reference-frames "$REFERENCE" --output-dir "$FINAL/test" --label "$EXP step $BEST" >"$FINAL/test.log" 2>&1
  "$SIM" eval_policy.py --control color_sweep --seed-start 50000 --episodes-per-task "${SWEEP_EPISODES:-20}" --workers "$EVAL_WORKERS" \
    --output-dir "$FINAL/color_sweep" --label "$EXP step $BEST" >"$FINAL/color_sweep.log" 2>&1
  "$SIM" eval_policy.py --control blank_images --seed-start 50000 --episodes-per-task "${BLANK_EPISODES:-10}" --workers "$EVAL_WORKERS" \
    --output-dir "$FINAL/blank_images" --label "$EXP step $BEST" >"$FINAL/blank_images.log" 2>&1
  if [ "${EXTRA_EVALS:-0}" = 1 ]; then
    "$SIM" eval_policy.py --sequences --seed-start 40000 --episodes-per-task "${EXTRA_TEST_EPISODES:-25}" --workers "$EVAL_WORKERS" --videos 9 \
      --output-dir "$FINAL/sequences" --label "$EXP step $BEST" >"$FINAL/sequences.log" 2>&1 || echo "final sequence evaluation failed"
    "$SIM" eval_policy.py --probe random_start --seed-start 40000 --episodes-per-task "${EXTRA_TEST_EPISODES:-25}" --workers "$EVAL_WORKERS" --videos 8 \
      --output-dir "$FINAL/random_start" --label "$EXP step $BEST" >"$FINAL/random_start.log" 2>&1 || echo "final random-start evaluation failed"
  fi
  stop_server
  up "$FINAL" "runs/$EXP/eval/final_step_$BEST"
fi
"$SIM" cloud/report.py --run "$RUN"
upfile "$RUN/summary.json" "runs/$EXP/summary.json"
upfile "$RUN/train.log" "runs/$EXP/train.log"
echo "RUN_DONE $EXP"
