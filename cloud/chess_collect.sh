#!/usr/bin/env bash
# Chess-and-cards table: collect and verify demonstrations, score the scripted expert on the
# evaluation scenes, convert the training split for OpenPI, and upload everything to the bucket.
#   DATASET (name)  SCENES / VAL_SCENES / OVERFIT_SCENES (scene seeds; a scene gives about 4.7 episodes)
# Scene seeds: training from 0, validation from 20000, the overfit set from 25000, development
# scenes from 30000 (chains from 31000), the final test from 40000, held-out instances from
# 50000, chain test from 60000.
source "$(dirname "$0")/common.sh"
DATASET="${DATASET:-chess_v1}"
OUT="$DATA/demos/$DATASET"
WORKERS="${WORKERS:-$(( CPUS > 1 ? CPUS - 1 : 1 ))}"
echo "Collecting with $WORKERS workers on $CPUS CPUs"
cd "$WORK"
rm -rf "$OUT" && mkdir -p "$OUT"
# Preflight: every stage at toy scale first, so a broken stage fails in minutes, not after the full collection.
PRE="$DATA/demos/preflight"; rm -rf "$PRE"; mkdir -p "$PRE"
"$SIM" chess_collect.py --output-dir "$PRE/train" --scenes 4 --seed-start 990000 --mishap-fraction "${MISHAP_FRACTION:-0}" --workers 4 --min-success 0 | tail -3
"$SIM" chess_check.py --dataset "$PRE/train" --episodes 2
"$SIM" chess_eval.py --policy expert --seed-start 990100 --episodes-per-task 2 --workers "$WORKERS" --output-dir "$PRE/expert" | grep -E '"successes"|"trials"' | tail -2
"$SIM" chess_eval.py --policy expert --chain 3 --seed-start 990100 --episodes-per-task 2 --workers 2 --output-dir "$PRE/chain" | grep survived -A 4 | tr -d '\n '; echo
"$PI" openpi_ext/convert.py --dataset "$PRE/train" --repo-id ttt/preflight 2>&1 | tail -4
echo "PREFLIGHT_OK"
# One line per 250 episodes as progress, then the summary table.
"$SIM" chess_collect.py --output-dir "$OUT/train" --scenes "${SCENES:-800}" --seed-start 0 --mishap-fraction "${MISHAP_FRACTION:-0}" --workers "$WORKERS" \
  | awk '/^\{"seed"/ { n++; if (n % 250 == 0) { print "collected " n " episodes"; fflush() } next } { print; fflush() }'
# The two small sets are not gated: with about eight episodes per kind of task, one failure reads as under 95%.
"$SIM" chess_collect.py --output-dir "$OUT/val" --scenes "${VAL_SCENES:-16}" --seed-start 20000 --mishap-fraction "${MISHAP_FRACTION:-0}" --workers "$WORKERS" \
  --min-success 0 | tail -12
# Overfit set: single instructions, no execution noise, from the reset pose, so a policy trained on it can be re-run on the same scenes.
"$SIM" chess_collect.py --output-dir "$OUT/overfit" --scenes "${OVERFIT_SCENES:-16}" --seed-start 25000 --max-chain 1 \
  --clean-fraction 1 --start-fraction 0 --workers "$WORKERS" --min-success 0 | tail -12
"$SIM" chess_check.py --dataset "$OUT/train" --episodes 12
"$SIM" chess_check.py --dataset "$OUT/overfit" --episodes 4
if [ "${EXPERT_BASELINE:-1}" = 1 ]; then
  # The scripted baseline on the scenes a policy will be tested on, with the same scoring. Gate: 95% per kind of task.
  N="${BASELINE_EPISODES:-50}"
  "$SIM" chess_eval.py --policy expert --seed-start 40000 --episodes-per-task "$N" --workers "$WORKERS" --output-dir "$OUT/expert_test" >"$OUT/expert_test.log" 2>&1
  for split in squares knight green; do
    "$SIM" chess_eval.py --policy expert --split "$split" --seed-start 50000 --episodes-per-task "$N" --workers "$WORKERS" \
      --output-dir "$OUT/expert_$split" >"$OUT/expert_$split.log" 2>&1
  done
  "$SIM" chess_eval.py --policy expert --chain 8 --seed-start 60000 --episodes-per-task "$N" --workers "$WORKERS" --output-dir "$OUT/expert_chain" >"$OUT/expert_chain.log" 2>&1
  "$SIM" -c "
import json, sys
bad = False
for name in ('test', 'squares', 'knight', 'green', 'chain'):
    report = json.load(open('$OUT/expert_' + name + '/results.json'))
    print('EXPERT', name, {task: (t['successes'], t['trials']) for task, t in report['by_task'].items()}, 'by crowding', report['by_crowding'])
    if name == 'chain':
        print('EXPERT chain: still going after instruction 1..8:', report['by_task']['chain']['survived_instruction'])
    else:
        bad |= any(t['trials'] and t['success_rate'] < .95 for t in report['by_task'].values())
sys.exit(5 if bad else 0)"
fi
up "$OUT" "datasets/$DATASET/demos"
"$PI" openpi_ext/convert.py --dataset "$OUT/train" --repo-id "ttt/$DATASET" 2>&1 | tail -24
"$PI" openpi_ext/convert.py --dataset "$OUT/overfit" --repo-id "ttt/${DATASET}_overfit" 2>&1 | tail -16
up "$HF_LEROBOT_HOME/ttt/${DATASET}_overfit" "datasets/${DATASET}_overfit/lerobot"
up "$HF_LEROBOT_HOME/ttt/$DATASET" "datasets/$DATASET/lerobot"
echo "COLLECT_DONE $DATASET"
