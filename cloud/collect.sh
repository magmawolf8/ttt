#!/usr/bin/env bash
# Collect and verify a demonstration dataset, score the scripted experts on held-out seeds,
# convert the training split for OpenPI, and upload everything to the bucket.
#   DATASET (name)  EPISODES_PER_TASK  VAL_EPISODES_PER_TASK  CLEAN_FRACTION
#   SEED_START / VAL_SEED_START   scene seeds (round one: 0 and 20000; round two: 100000 and 120000)
#   CHAINS=1          one to three tasks per scene with no reset between them
#   STARTS=any        random start poses also jaws down or in between; START_FRACTION: share of episodes
#   UNION_WITH        earlier datasets whose demonstrations are merged in; the merged training
#                     set is written as UNION_NAME (default: DATASET)
# Seeds 30000+ are development scenes, 40000+ the final test, 50000+ controls, 60000+ probes.
source "$(dirname "$0")/common.sh"
DATASET="${DATASET:-board_v1}"
OUT="$DATA/demos/$DATASET"
WORKERS="${WORKERS:-$(( CPUS > 1 ? CPUS - 1 : 1 ))}"
echo "Collecting with $WORKERS workers on $CPUS CPUs"
OPTIONS=(--workers "$WORKERS" --clean-fraction "${CLEAN_FRACTION:-0.3}" --starts "${STARTS:-pad}")
[ "${CHAINS:-0}" = 1 ] && OPTIONS+=(--chains)
[ -n "${START_FRACTION:-}" ] && OPTIONS+=(--start-fraction "$START_FRACTION")
cd "$WORK"
rm -rf "$OUT" && mkdir -p "$OUT"
"$SIM" collect_demos.py --output-dir "$OUT/train" --episodes-per-task "${EPISODES_PER_TASK:-200}" \
  --seed-start "${SEED_START:-0}" "${OPTIONS[@]}" | tail -40
"$SIM" collect_demos.py --output-dir "$OUT/val" --episodes-per-task "${VAL_EPISODES_PER_TASK:-16}" \
  --seed-start "${VAL_SEED_START:-20000}" "${OPTIONS[@]}" | tail -40
"$SIM" check_demos.py --dataset "$OUT/train" --episodes 8
if [ "${EXPERT_BASELINE:-1}" = 1 ]; then
  # The milestone's scripted baseline: 100 held-out scenes per task, same scoring as a policy. Gate: 95%.
  "$SIM" eval_policy.py --policy expert --seed-start 40000 --episodes-per-task 100 --workers "$WORKERS" \
    --output-dir "$OUT/expert_test" | tail -5
  "$SIM" -c "
import json, sys
tasks = json.load(open('$OUT/expert_test/results.json'))['by_task']
print({name: (t['successes'], t['trials']) for name, t in tasks.items()})
sys.exit(5 if any(t['success_rate'] < .95 for t in tasks.values()) else 0)"
fi
up "$OUT" "datasets/$DATASET/demos"
SOURCES=("$OUT/train")
for other in ${UNION_WITH:-}; do
  down "datasets/$other/demos/train" "$DATA/demos/$other/train"
  SOURCES+=("$DATA/demos/$other/train")
done
UNION_NAME="${UNION_NAME:-$DATASET}"
"$PI" openpi_ext/convert.py --dataset "${SOURCES[@]}" --repo-id "ttt/$UNION_NAME" ${CONVERT_ARGS:-} 2>&1 | tail -22
if [ "${OVERFIT_SUBSET:-1}" = 1 ]; then
  # A 12-episode subset without execution noise or perturbed starts, for the overfit check.
  "$PI" openpi_ext/convert.py --dataset "$OUT/train" --repo-id "ttt/${DATASET}_overfit" --clean-only --max-episodes-per-task 3 2>&1 | tail -12
  up "$HF_LEROBOT_HOME/ttt/${DATASET}_overfit" "datasets/${DATASET}_overfit/lerobot"
fi
up "$HF_LEROBOT_HOME/ttt/$UNION_NAME" "datasets/$UNION_NAME/lerobot"
echo "COLLECT_DONE $DATASET (training set: $UNION_NAME)"
