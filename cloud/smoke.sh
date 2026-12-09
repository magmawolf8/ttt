#!/usr/bin/env bash
# Infrastructure smoke test. Exercises every stage at toy scale and measures what the real
# runs need to know: the renderer, training speed and GPU memory per configuration, and the
# untrained (zero-shot) baseline. Results go to s3://$BUCKET/smoke/$SMOKE_ID/.
source "$(dirname "$0")/common.sh"
SMOKE_ID="${SMOKE_ID:-$(date -u +%Y%m%d-%H%M%S)}"
SECTIONS="${SMOKE_SECTIONS:-1 2 3 4 5}"   # rerun a subset on a kept cluster, e.g. SMOKE_SECTIONS="4 5"
want() { [[ " $SECTIONS " == *" $1 "* ]]; }
OUT="$DATA/smoke"; if want 1; then rm -rf "$OUT"; fi; mkdir -p "$OUT"
DATASET=smoke; DEMOS="$DATA/demos/$DATASET"
export TTT_REPO_ID="ttt/$DATASET" TTT_STEPS="${SMOKE_STEPS:-60}"
cd "$WORK"
finish() { up "$OUT" "smoke/$SMOKE_ID" || true; echo "uploaded to smoke/$SMOKE_ID:"; ls "/bucket/smoke/$SMOKE_ID" 2>/dev/null | head -40 || true; }
trap finish EXIT

if want 1; then
echo "== 1. simulator checks and renderer"
"$SIM" check_sim.py --output-dir "$OUT/check_sim" | tail -4
"$SIM" -c "
import json
from board_env import BoardEnv
from rollout import renderer_name
env = BoardEnv(0); print(json.dumps({'renderer': renderer_name(env)})); env.close()" | tail -1 | tee "$OUT/renderer.json"
fi

if want 2; then
echo "== 2. collect, replay-check, convert"
rm -rf "$DEMOS"; mkdir -p "$DEMOS"
"$SIM" collect_demos.py --output-dir "$DEMOS/train" --episodes-per-task 6 --seed-start 0 --workers 6 --min-success 0 | tail -30
"$SIM" collect_demos.py --output-dir "$DEMOS/val" --episodes-per-task 2 --seed-start 20000 --workers 6 --min-success 0 | tail -3
"$SIM" check_demos.py --dataset "$DEMOS/train" --episodes 4
cp "$DEMOS/train/manifest.json" "$OUT/collect_manifest.json"; cp "$DEMOS/train/replay_check.json" "$OUT/"
"$PI" openpi_ext/convert.py --dataset "$DEMOS/train" --repo-id "ttt/$DATASET" 2>&1 | tail -14 | tee "$OUT/convert.log"
fi

if want 3; then
echo "== 3. short training runs: speed and memory"
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader -l 2 >"$OUT/gpu.log" &
GPU_LOG_PID=$!
for CONFIG in ${SMOKE_CONFIGS:-ttt_lora ttt_expert}; do
  "$PI" openpi_ext/cli.py describe "$CONFIG" >"$OUT/parameters_$CONFIG.json" 2>"$OUT/describe_$CONFIG.log" \
    && "$SIM" -c "import json; d = json.load(open('$OUT/parameters_$CONFIG.json')); print({k: d[k] for k in ('config', 'trainable_parameters', 'frozen_parameters')})" \
    || echo "parameter count failed for $CONFIG (see describe_$CONFIG.log)"
  (cd "$DATA" && "$PI" "$WORK/openpi_ext/cli.py" norm-stats --config-name "$CONFIG" 2>&1 | tr '\r' '\n' | tail -2)
  "$SIM" cloud/report.py --norm-stats "$DATA/assets/$CONFIG/ttt/$DATASET/norm_stats.json" || echo "(toy dataset: degenerate statistics are possible here)"
  echo "MARK start $CONFIG $(date +%s)" >>"$OUT/gpu.log"
  (cd "$DATA" && "$PI" "$WORK/openpi_ext/cli.py" train "$CONFIG" --exp-name smoke --overwrite --batch-size "${BATCH:-32}" \
      --save-interval 50 --keep-period 50 --log-interval 10 2>&1) | tr '\r' '\n' | grep -v "value: (" >"$OUT/train_$CONFIG.log" \
    || { echo "TRAINING FAILED: $CONFIG"; tail -30 "$OUT/train_$CONFIG.log"; echo "{\"failed\": true}" >"$OUT/train_$CONFIG.failed"; }
  echo "MARK end $CONFIG $(date +%s)" >>"$OUT/gpu.log"
  (grep -E "^Step |Progress on" "$OUT/train_$CONFIG.log" | tail -8) || true
  (du -sh "$DATA/checkpoints/$CONFIG/smoke"/* "$DATA/checkpoints/$CONFIG/smoke"/*/* 2>/dev/null | tee "$OUT/checkpoint_sizes_$CONFIG.txt") || true
done
kill "$GPU_LOG_PID" || true
fi

if want 4; then
echo "== 4. serve the toy checkpoint and run the evaluator against it"
LAST="$(ls -d "$DATA/checkpoints/ttt_lora/smoke"/[0-9]* | grep -E '/[0-9]+$' | sort -V | tail -1)"
serve ttt_lora "$LAST" 8000 "$OUT/server_toy.log"
nvidia-smi --query-gpu=memory.used --format=csv,noheader | tee "$OUT/serve_memory.txt"
"$SIM" eval_policy.py --open-loop "$DEMOS/val" --episodes-per-task 1 --output-dir "$OUT/toy_open_loop" | tail -12
"$SIM" eval_policy.py --seeds 0 1 2 3 --tasks pick_card pick_piece --workers 4 --videos 2 \
  --reference-frames "$DEMOS/train/reference_frames.npz" --output-dir "$OUT/toy_closed_loop" >"$OUT/toy_closed_loop.log" 2>&1
"$SIM" -c "
import json
r = json.load(open('$OUT/toy_closed_loop/results.json'))
print('toy policy:', r['overall'], 'median inference s:', r['median_inference_s'], 'renderer:', r['renderer'], 'render difference:', r.get('mean_pixel_difference_from_training_renders'))"
stop_server
fi

if want 5; then
echo "== 5. zero-shot baseline: the unmodified pi05_libero checkpoint on the board tasks"
# Training cached only the checkpoint's parameters; the policy also needs its normalization assets.
LIBERO="$OPENPI_DATA_HOME/openpi-assets/checkpoints/pi05_libero"
[ -f "$LIBERO/assets/physical-intelligence/libero/norm_stats.json" ] || "$PI" -c "
import fsspec
fsspec.filesystem('gs', token='anon').get('gs://openpi-assets/checkpoints/pi05_libero/assets/', '$LIBERO/assets/', recursive=True)"
ls "$LIBERO/assets/physical-intelligence/libero/norm_stats.json"
serve pi05_libero "$LIBERO" 8000 "$OUT/server_zero_shot.log"
"$SIM" eval_policy.py --seed-start 30000 --episodes-per-task "${ZERO_SHOT_EPISODES:-10}" --workers 4 --videos 4 \
  --output-dir "$OUT/zero_shot" --label "pi05_libero zero-shot (external + wrist views only)" | tail -3
stop_server
"$SIM" -c "
import json
r = json.load(open('$OUT/zero_shot/results.json'))
print('zero-shot:', {k: (v['successes'], v['trials'], v['stage_rates']) for k, v in r['by_task'].items()})"
fi

echo "SMOKE_DONE $SMOKE_ID"
