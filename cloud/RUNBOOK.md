# Runbook: monitoring the pi0.5 board-task training jobs

All jobs are SkyPilot managed jobs on AWS (`sky jobs queue`). Each runs on one `g6e.2xlarge`
(L40S, 8 vCPUs) and tears its instance down when it exits. Quota allows two at once: one spot,
one on-demand. Everything a job produces goes to `s3://ttt-pi05-a1f91d77/`. This machine has no
AWS credentials, so read results through job logs (`sky jobs logs <id> --no-follow`), which
print the same tables that go to the bucket.

## Jobs

| Name | Instance | What it does | Done when the log prints |
|---|---|---|---|
| `ttt-collect` | spot | Collects 200 demos per task, verifies them, scores the scripted baseline on 100 held-out scenes per task, converts for OpenPI, uploads | `COLLECT_DONE board_v1` |
| `ttt-lora` | on-demand | Main run: LoRA, 8,000 steps, evaluating every 1,000-step checkpoint, then the held-out test | `RUN_DONE lora_v1` |
| `ttt-overfit` | spot | Trains 2,000 steps on 12 clean episodes and re-runs those scenes: a pipeline test | `RUN_DONE overfit_v1` |
| `ttt-expert` | spot | Ablation: language model frozen, action expert and vision trained fully | `RUN_DONE expert_v1` |

Launch commands, from the repository root:

```bash
sky jobs launch -n ttt-lora sky/train.yaml --env EXP=lora_v1 --no-use-spot -y -d
sky jobs launch -n ttt-overfit sky/train.yaml --env EXP=overfit_v1 --env DATASET=board_v1_overfit \
    --env STEPS=2000 --env BATCH=16 --env SAVE_INTERVAL=500 --env EVAL_TRAINING_EPISODES=1 --env FINAL_EVAL=0 -y -d
sky jobs launch -n ttt-expert sky/train.yaml --env EXP=expert_v1 --env CONFIG=ttt_expert -y -d
```

Order: `ttt-lora` and `ttt-overfit` start once `ttt-collect` has succeeded. `ttt-expert` starts
when `ttt-overfit` has finished and passed its gate (it takes over the spot slot).

Measured on this instance type: setup takes about 10 minutes; training runs at about 4 s per
step at batch 32 (8,000 steps is roughly 9 hours, longer while a checkpoint is being
evaluated on the same GPU); each checkpoint evaluation is 100 episodes.

## How to watch

`cloud/watch_jobs.sh <max seconds> <first job id>` blocks until a job from that ID onward
changes status or prints a new evaluation table, result or error line, or until the time is
up, then prints a digest: the queue, each job's latest `Step` line with how long ago it first
appeared, and on a change the newest table and event lines. It only reads. The cleaned logs
it fetched are in `~/.cache/ttt-monitor/log_<id>`. A "no change" return is normal; run it again.

Per-stage failure breakdowns live in the bucket; `sky jobs launch -n ttt-read sky/read.yaml
--env RUNS="lora_v1" -y` prints them into a job log (a two-minute CPU job).

## What a healthy training log looks like

- `Step N: grad_norm=..., loss=..., param_norm=...` every 100 steps. Loss starts around
  0.1-0.5 and should fall well below 0.05 within the first few thousand steps. NaN, or a loss
  that rises steadily, is a failure.
- After each saved checkpoint the job evaluates it and prints the table so far, each line
  prefixed `[eval after step N]`: the loss curve, then one row per checkpoint with successes
  per task and the open-loop action error. The same data is in `runs/<EXP>/summary.json` in
  the bucket.
- `RESOURCE_EXHAUSTED` or `Killed` in the log means the GPU could not hold training and the
  policy server together. Report it; the fix is relaunching with `--env EVAL_DURING_TRAINING=0`,
  which you may do once.
- `EVALUATION FAILED for step N (attempt k of 3)` means a checkpoint's evaluation crashed;
  training continues and the evaluation is retried up to three times. Report it with the
  lines printed just before it. A checkpoint missing from the table is a gap, not a zero.
- A spot preemption shows as status `RECOVERING`; the job restarts and prints
  `Resuming <EXP> from step N`. That is expected and needs no action. Checkpoints saved before
  the preemption but not yet evaluated are skipped, so the table may have gaps after one.

## Gates

1. **Collection** fails by itself (non-zero exit) if expert success while collecting is below
   95% for a task, if replay does not reproduce, or if the scripted baseline is below 95/100
   for a task. If it fails, stop and report; do not launch training.
2. **Overfit check**: by its last checkpoint the policy should complete most of its 12
   training scenes (at least 8 of 12). Fewer than 4 of 12 at every checkpoint means the
   training or evaluation pipeline is likely broken, not that the task is hard: do not launch
   `ttt-expert`, and report immediately. Leave `ttt-lora` running; its own table is evidence too.
3. **Main run**: development success should rise across checkpoints. Report the table as it
   fills in. No action is needed if it is low; that is a result.

## Round two: continued training (jobs 408 and 409)

Both runs continue from a round-one checkpoint on `board_v1v2` (round-one data plus chained
tasks with random start poses and end positions), 6,000 steps, keeping round-one normalization.

| Name | Job | Instance | Run | Starts from |
|---|---|---|---|---|
| `ttt-expert2` | 408 | on-demand | `expert_v2` (language model frozen) | `runs/expert_v1/checkpoints/7999` |
| `ttt-lora2` | 409 | spot | `lora_v2` (LoRA) | `runs/lora_v1/checkpoints/7999` |

```bash
sky jobs launch -n ttt-expert2 sky/train.yaml --no-use-spot --env EXP=expert_v2 --env CONFIG=ttt_expert \
    --env DATASET=board_v1v2 --env DEMOS_DATASET=board_v2 --env STEPS=6000 \
    --env INIT_FROM=runs/expert_v1/checkpoints/7999 --env NORM_FROM=runs/expert_v1/assets/ttt/board_v1/norm_stats.json \
    --env PEAK_LR=2.5e-5 --env WARMUP=200 --env EXTRA_EVALS=1 -y -d
sky jobs launch -n ttt-lora2 sky/train.yaml --env EXP=lora_v2 --env CONFIG=ttt_lora \
    --env DATASET=board_v1v2 --env DEMOS_DATASET=board_v2 --env STEPS=6000 \
    --env INIT_FROM=runs/lora_v1/checkpoints/7999 --env NORM_FROM=runs/lora_v1/assets/ttt/board_v1/norm_stats.json \
    --env PEAK_LR=2.5e-5 --env WARMUP=200 --env EXTRA_EVALS=1 -y -d
```

The start-from-checkpoint, reused-normalization and extra-evaluation code paths have not run
in the cloud before. A healthy start prints, in order: `Starting from runs/...`, this
dataset's own statistics, `Normalization reused from ...` followed by the reused statistics,
then `Step 0`. Because the model is already trained, loss at step 0 should be far below a
fresh run's: report it if it is above 0.1 (the checkpoint may not have loaded).

Each checkpoint row now ends with `| pairs a/b c/d e/f | random start x/y`: two tasks run back
to back without a reset (15 scenes per pair; round one scored about 1 in 5), and single tasks
from a random tool pose (60 scenes). `sequence evaluation failed` or `random-start evaluation
failed` in the log, or a row missing those columns, is a defect to report with the lines
around it. Expected direction: the single-task columns stay near round one's (about 90/100 or
better), pairs and random start rise. Low numbers are a result, not a reason to act.

## What you may do

- Check status and read logs as often as needed (every 10-15 minutes is enough).
- Relaunch a job once, with the identical command, if it failed for an infrastructure reason
  (provisioning error, lost instance, network failure during setup). Runs resume from the bucket.
- Launch the next job in the sequence below when its precondition is met.
- Cancel a job (`sky jobs cancel <id> -y`) only if it is clearly stuck: no new log output for
  60 minutes while `RUNNING`. Then relaunch it once; it resumes from the bucket.

## What you may not do

- Do not edit code, YAMLs or this runbook. If something needs a code change, report it.
- Do not launch anything not listed here, change instance types, or run more than one spot
  and one on-demand job at a time.
- Do not delete anything from the bucket.

## Reporting back

Stop and report when: all jobs have finished; a gate failed; a job failed twice; or you need
a decision. Report the job IDs and final statuses, the per-checkpoint tables exactly as
printed, the final held-out numbers with their intervals, anything that looked wrong, and
which claims you verified from logs versus inferred.

## Round three: the chess-and-cards table (jobs from 415)

A new scene (`chess_env.py`): an 8x8 board of 4 cm squares, up to 32 pieces, two trays and a
card row. One LoRA run from the original `pi05_libero` checkpoint, on about 3,700 scripted
episodes. The question is whether the policy can place pieces within the 9 mm a square allows.

| Name | Instance | What it does | Done when the log prints |
|---|---|---|---|
| `ttt-chess-collect` | on-demand | Toy-scale preflight of every stage, then 800 training scenes (chains of 1-8 instructions), replay check, scripted baseline on the test scenes, conversion, upload | `COLLECT_DONE chess_v1` |
| `ttt-chess-lora` | on-demand | Main run: LoRA, 16,000 steps, a checkpoint evaluated every 2,000, then the held-out test | `RUN_DONE chess_lora_v1` |
| `ttt-chess-overfit` | spot | 3,000 steps on 16 clean single-instruction episodes, re-run on those scenes: a pipeline test | `RUN_DONE chess_overfit_v1` |

```bash
sky jobs launch -n ttt-chess-collect sky/chess_collect.yaml --no-use-spot -y -d
sky jobs launch -n ttt-chess-lora sky/train.yaml --no-use-spot --env EXP=chess_lora_v1 --env SCENE=chess \
    --env DATASET=chess_v1 --env DEMOS_DATASET=chess_v1 --env STEPS=16000 --env SAVE_INTERVAL=2000 \
    --env DEV_EPISODES=12 --env TEST_EPISODES=50 --env EXTRA_EVALS=1 --env OPEN_LOOP_EPISODES=2 -y -d
sky jobs launch -n ttt-chess-overfit sky/train.yaml --env EXP=chess_overfit_v1 --env SCENE=chess \
    --env DATASET=chess_v1_overfit --env DEMOS_DATASET=chess_v1 --env STEPS=3000 --env BATCH=16 \
    --env SAVE_INTERVAL=500 --env EVAL_TRAINING_EPISODES=1 --env FINAL_EVAL=0 --env OPEN_LOOP_EPISODES=1 -y -d
```

Order: `ttt-chess-collect` first, alone. When it has succeeded, launch `ttt-chess-lora` and
`ttt-chess-overfit` together (one on-demand, one spot). The spot job may wait hours for
capacity; that is not a failure.

### What the collection log should show

1. `PREFLIGHT_OK` within about 15 minutes of the run starting. If the job fails before that
   line, a stage is broken: report the lines above the failure; do not relaunch.
2. Three tables (training, validation, overfit set), one row per kind of task:
   `move  912/ 915  mean frames 250  placement error median 2.6 max 8.9 mm  failures {...}`.
   Locally the expert scored 99% overall with every kind at or above 97%.
3. Replay-check lines, each ending `"ok": true`.
4. `EXPERT test|squares|knight|green|chain ...` lines: the scripted baseline on the scenes the
   policy will be tested on.
5. Two conversion summaries with `"read_back_check": "passed"`, then `COLLECT_DONE chess_v1`.

Gates (the job exits non-zero by itself): expert success below 95% for a kind of task while
collecting (exit 3), a replay mismatch (exit 4), scripted baseline below 95% for a kind of
task (exit 5). If a gate fails, stop and report; do not launch training.

### What the training logs should show

As in round one (`Step N: ... loss=...` every 100 steps, a table after every evaluated
checkpoint). The table rows are different:

```
step   1999: move a/12  remove a/12  place a/12  capture a/12  deal a/12  discard a/12  move_card a/12  return_card a/12  | chains of 6, still going after each instruction: [..] of 15  | action MAE ...
step   1999: by number of pieces on the table (successes/trials): {...}; placement error mm: move 3.1, ...
```

A kind of task may show fewer than 12 trials (scenes that offer no instance are skipped).
Low numbers at early checkpoints are a result, not a reason to act. Evaluating a weak
checkpoint is slow (a failed episode runs to its 40 s limit unless the policy disturbs
another object, which ends it at once): up to two hours per checkpoint.

The overfit check's rows count its own 16 training scenes. Gate: at least 10 of its episodes
succeed at some checkpoint. Fewer than 4 at every checkpoint means the pipeline is likely
broken: report immediately, and leave `ttt-chess-lora` running.

### Continued training (job 829, `ttt-chess-lora-b`, run `chess_lora_v1b`)

`chess_lora_v1` learned the card tasks (35 of 39 development scenes at step 12,000) but only
2-5 of 43 piece tasks, and its learning rate had decayed to almost nothing by step 14,000
while the piece tasks were still improving. The continuation starts from that checkpoint
with a fresh schedule:

    sky jobs launch -n ttt-chess-lora-b sky/train.yaml --env EXP=chess_lora_v1b --env SCENE=chess \
        --env DATASET=chess_v1 --env DEMOS_DATASET=chess_v1 \
        --env INIT_FROM=runs/chess_lora_v1/checkpoints/14000 \
        --env NORM_FROM=runs/chess_lora_v1/assets/ttt/chess_v1/norm_stats.json --env NORM_FRAMES=2000 \
        --env PEAK_LR=5e-5 --env WARMUP=500 --env STEPS=24000 --env SAVE_INTERVAL=3000 \
        --env DEV_EPISODES=12 --env TEST_EPISODES=30 --env SPLIT_EPISODES=20 --env CHAIN_EPISODES=30 \
        --env EXTRA_EVALS=1 --env OPEN_LOOP_EPISODES=2

Its Step-0 loss should be near 0.012; a loss near 0.1 means the checkpoint was not loaded.
It is a spot job: `RECOVERING` followed by `Resuming chess_lora_v1b from step N` is normal.

### The same continuation with the arm state as input (job 859, `ttt-chess-lora-s`, run `chess_lora_v1s`)

Until this run the model never received the arm state: pi0.5 only reads it as numbers in the
prompt, and the configurations inherited `discrete_state_input=False` from `pi05_libero`. Job
859 is job 829 with `--env STATE_INPUT=1 --no-use-spot` and `EXP=chess_lora_v1s`; everything
else (starting checkpoint, schedule, evaluations) is identical, so the two runs compare
directly at steps 3,000, 6,000, 9,000.

The prompt format changes when the state is added, so the loss at Step 0 is higher than
829's (around 0.02-0.06) and should fall back below 0.015 within about 1,000 steps. A loss
that stays above 0.03 after step 1,000, or a failed first inference in the step-3,000
evaluation (`Policy server exited`, `EVALUATION FAILED`), is a failure signal.

### Round four: decisive final moves (jobs 921-923)

Tool paths from the first run (`sky/chess_eval.yaml`, job 889) showed the policy reaching the
named piece and then stopping 3-5 mm above grasp height, drifting for 10-20 s before closing
on nothing. The demonstrations ended every descent with sub-millimetre steps and closed at a
1.5 mm threshold. The expert now keeps a smallest step and a 2.5 mm threshold for those moves
(`FINE_FLOOR`, `FINE_TOLERANCE_M` in `chess_experts.py`), keeps half the execution noise
during them, and 12% of piece tasks start from an unrecorded missed grasp.

| Job | Name | What |
|---|---|---|
| 921 | `ttt-chess-collect-v2` | collects `chess_v2` (800 scenes, 16 CPUs, about 3-4 hours); same log lines and gates as job 415 |
| 922 | `ttt-chess-lora-b` | job 829 relaunched; resumes `chess_lora_v1b` from step 9,000 (`Resuming chess_lora_v1b from step 9000`) |
| 923 | `ttt-chess-lora-s` | job 859 relaunched; resumes `chess_lora_v1s` (arm state as input) from step 6,000 |

    sky jobs launch -n ttt-chess-collect-v2 sky/chess_collect.yaml --no-use-spot --cpus 16 \
        --env DATASET=chess_v2 --env SCENES=800 --env MISHAP_FRACTION=0.12 --env BASELINE_EPISODES=30

Job 921 finished with every gate passed (3,703 of 3,725 training episodes succeeded). Training
on `chess_v2` is job 951 `ttt-chess-lora-v2` (`EXP=chess_lora_v2`, on-demand). It starts from
`runs/chess_lora_v1b/checkpoints/9000`, the checkpoint job 922 also resumed from, so its
tables after steps 3,000 and 6,000 compare with job 922's after steps 12,000 and 15,000: same
start, new demonstrations against old.

    sky jobs launch -n ttt-chess-lora-v2 sky/train.yaml --no-use-spot --env EXP=chess_lora_v2 --env SCENE=chess \
        --env DATASET=chess_v2 --env DEMOS_DATASET=chess_v2 --env INIT_FROM=runs/chess_lora_v1b/checkpoints/9000 \
        --env NORM_FROM=runs/chess_lora_v1/assets/ttt/chess_v1/norm_stats.json --env NORM_FRAMES=2000 \
        --env PEAK_LR=5e-5 --env WARMUP=500 --env STEPS=15000 --env SAVE_INTERVAL=3000 --env DEV_EPISODES=12 \
        --env TEST_EPISODES=30 --env SPLIT_EPISODES=20 --env CHAIN_EPISODES=30 --env EXTRA_EVALS=1 --env OPEN_LOOP_EPISODES=2

Expected in job 951's log: `Starting from runs/chess_lora_v1b/checkpoints/9000`, the dataset
copy (about 25 minutes), normalization statistics (about 10 minutes), then `Step 0` with a
loss below 0.03 falling towards 0.012. Failure signals are the same as for job 829.

### Round five: one jaw angle (job 976)

Jaw angles recorded in two extra evaluations (jobs 974 and 975, `sky/chess_eval.yaml` with
`NAME=turn`) showed the policy's jaw turn is close to arbitrary: where the expert would have
turned, the policy's angle matched in 9 of 46 episodes (old demonstrations) and 21 of 46
(`chess_v2`), and it solved 12 and 8 of those 46 against 28 and 25 of the 64 that need no
turn. The expert preferred straight jaws and turned only when a neighbour was in the way at
either end of the move, which was 46% of piece tasks. It now prefers -45 degrees (`YAWS` in
`chess_experts.py`), which fits 94% of piece tasks, so the angle is nearly constant.

| Job | Name | What |
|---|---|---|
| 976 | `ttt-chess-collect-v3` | collects `chess_v3` (800 scenes, 16 CPUs, about 4 hours); same log lines and gates as jobs 415 and 921 |

    sky jobs launch -n ttt-chess-collect-v3 sky/chess_collect.yaml --no-use-spot --cpus 16 \
        --env DATASET=chess_v3 --env SCENES=800 --env MISHAP_FRACTION=0.12 --env BASELINE_EPISODES=30

Job 976 failed with exit status 3 after its training set had passed (3,717 of 3,725): the gate
also applied to the 16-scene validation set, where three failures in 76 episodes put `move`
(19/21) and `deal` (7/8) under 95%. Further local batches at the same seeds and beyond gave 1
failure in 427 episodes, so that was chance. The two small sets are no longer gated
(`--min-success 0` in `cloud/chess_collect.sh`); the training table and the `EXPERT` baseline
still are. The relaunch is the next `ttt-chess-collect-v3` job in the queue after 976.

The relaunch (job 988) finished with every gate passed (3,717 of 3,740 training episodes).
Training on `chess_v3` is the `ttt-chess-lora-v3` job (`EXP=chess_lora_v3`, on-demand, 18,000
steps). It starts from `runs/chess_lora_v2/checkpoints/9000`, the run whose demonstrations
differ from `chess_v3` only in the jaw angle.

    sky jobs launch -n ttt-chess-lora-v3 sky/train.yaml --no-use-spot --env EXP=chess_lora_v3 --env SCENE=chess \
        --env DATASET=chess_v3 --env DEMOS_DATASET=chess_v3 --env INIT_FROM=runs/chess_lora_v2/checkpoints/9000 \
        --env NORM_FROM=runs/chess_lora_v1/assets/ttt/chess_v1/norm_stats.json --env NORM_FRAMES=2000 \
        --env PEAK_LR=5e-5 --env WARMUP=500 --env STEPS=18000 --env SAVE_INTERVAL=3000 --env DEV_EPISODES=12 \
        --env TEST_EPISODES=30 --env SPLIT_EPISODES=20 --env CHAIN_EPISODES=30 --env EXTRA_EVALS=1 --env OPEN_LOOP_EPISODES=2

Expected in its log: `Starting from runs/chess_lora_v2/checkpoints/9000`, then `Step 0` with a
loss below 0.03. Job 922 reached 29 of 43 piece tasks at step 21,000 on the old
demonstrations, so 922 and 923 now run to their end (step 24,000 and the held-out test:
`TEST`, `SPLIT` and `CHAIN` lines, then `summary.json`). Jobs 922 and
923 (old demonstrations) are to be cancelled by the main session once their next tables are in.
