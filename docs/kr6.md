# KUKA KR 6 R900-2 with the hybrid end effector

The card scene now has a KUKA KR 6 R900-2 (KR AGILUS) carrying the
[hybrid jaw + vacuum end effector](end-effector.md). It mounts on a new flange
adapter. The arm is modelled on how the real robot is commanded externally,
not on a simulator-friendly torque controller.

```bash
# Scripted model/controller/pickup checks with renders (no learned policy):
.venv-mlx/bin/python tools/check_kr6.py --output-dir runs/my_kr6_check
# Interactive viewer:
.venv-mlx/bin/mjpython view_scene.py --kr6
```

The KR 6 scene needs only `mujoco`, `numpy`, `scipy` and `pillow`. It does not
use robosuite or LIBERO.

## How the real arm is controlled

| Aspect | Real KR 6 R900-2 | Simulation (`kr6_card_sim.py`) |
| --- | --- | --- |
| Controller | KR C5 micro or KR C4 compact running KSS. User torque control is not available on KR arms | Joint position drives only |
| External real-time interface | RSI (RobotSensorInterface). Every 4 ms, or 12 ms, the client returns absolute axis positions (`AK.A1..A6`, `RSI_PROCESS_ON(#ABSOLUTE)`). The controller sends back measured axis positions (`AIPos`) | `KukaRSI`: 4 ms cycle; each command is applied in the next cycle; a missed packet holds the last setpoint |
| Monitoring | KSS stops the robot on software-limit, speed/acceleration or following-error/collision violations | Software-limit, velocity, acceleration and following-error (5°) checks; on violation the arm holds and the reason is recorded |
| Client trajectory | The client, e.g. KUKA's ROS 2 driver with its controllers, must stream smooth setpoints within the axis limits | `JointStreamer`: per-axis online trajectory generation inside KUKA's limits (0.5° margin), towards the latest IK target |
| Drives | Stiff servo loops with model-based feedforward | Position feedback with velocity and gravity feedforward; setpoints interpolated within each cycle; total torque capped at KUKA's limits |

Policy actions keep the seven-value interface:

- TCP translation deltas ×0.05 m;
- rotation deltas ×0.5 rad;
- one tool command: positive closes the jaws and turns the vacuum on.

Damped least-squares IK converts each 20 Hz action into a joint target. The
same IK, streamer and RSI exchange could drive the real arm through
[kuka_drivers](https://github.com/kuka-ros/kuka_drivers) or a direct RSI client.

This was chosen over robosuite because robosuite's controllers command joint
torques (OSC), which the real arm cannot accept. Also, robosuite has no KR 6.

## Robot model (`assets/kr6_r900_2/`)

`tools/convert_kr6.py` generates the model from KUKA's official ROS
description (`kuka-ros/kuka_robot_descriptions`, `kuka_agilus_support`, Apache-2.0,
revision `5ddbc41ce8726fd680bcc19562d78bcabfbdf96d`). Kinematics, joint ranges,
velocity, acceleration and torque limits, link inertias and meshes are
KUKA's. `tools/check_kr6.py` verifies them against the data sheet:

| Check | Value |
| --- | --- |
| Arm mass | 55.16 kg (data sheet ≈ 55 kg) |
| Axis ranges (°) | A1 ±170, A2 −190/+45, A3 −120/+156, A4 ±185, A5 ±120, A6 ±350 |
| Max axis speeds (°/s) | 360, 300, 360, 450, 450, 540 |
| Flange at home (A2 −90°, A3 +90°) | (0.535, 0, 0.880) m, matching the OPW parameters |

**Estimates, not KUKA data:**

- drive gains, chosen for a critically damped ~15 Hz loop;
- reflected rotor inertia;
- the 5° following-error threshold.

**Collision filtering:**

- Adjacent links are excluded from colliding, because KUKA's meshes overlap at the joints.
- MuJoCo collides meshes as convex hulls, so two more pairs are excluded. A mesh-boolean check showed their hulls overlap inside the joint ranges while the true meshes do not:
  - `link_4`/`link_6` beyond |A5| ≈ 108°;
  - `link_2`/`link_4` beyond A3 ≈ 145° (115 cm³ of hull overlap at +156°, none for the true meshes).
- All other self-, tool- and table-collisions remain.

To regenerate, check out the pinned description in `vendor/kuka_robot_descriptions`.
Then run the converter in the `requirements-cad.txt` environment.

## Flange adapter (`end_effector/kr6_adapter/`)

The tool was designed for the Panda's ISO 9409-1-A50 flange. The KR 6 R900-2
flange (data sheet drawing) has:

- a Ø20 H7 bore;
- seven M5 threads plus a Ø5 H7 pin hole, on a Ø31.5 bolt circle at 45° pitch.

`tools/make_kr6_adapter.py` generates a STEP plate that reproduces the Panda
interface on top, so the tool mounts unchanged. The plate is:

- 6061 aluminium, Ø63 × 12 mm, 88 g;
- located by a Ø20 g6 spigot and a Ø5 dowel;
- held by 4× M5×10 socket-head screws, sunk below the tool-side recess;
- topped with a Ø31.5 H7 recess for the tool's pilot and 4× M6 holes on Ø50 for the tool's existing screws.

**Check the drawing before machining.** It is generated from the data-sheet
flange drawing, not KUKA's CAD.

## Placement and posture

The table, card distribution and external camera are those of the original
scene. The robot base sits at the origin.

The vacuum pad faces sideways, so the flange axis is horizontal about 70 mm
above the table during pickup. A sweep over tool-axis direction and base
position (card region x 0.40–0.52 m, y ±0.10 m) gave these results:

| Tool axis | Result |
| --- | --- |
| Away from the base | A3 folds against its +156° limit; part of the region is unreachable |
| To the robot's left (+y), chosen | Every card position reachable; joints ≥ 19.7° from their limits; \|A5\| ≥ 87°, far from the wrist singularity; forearm (`link_4`) ≥ 16 mm above the table |

Moving the base back did not improve on that.

The 16 mm forearm clearance is the tightest margin in the setup. It comes from
the pad's 70 mm offset from the flange axis. To gain margin for suction, the
options are an angled adapter (pad along the flange axis) or a longer pad
standoff.

## Scripted checks (`tools/check_kr6.py`, 20 pass)

- **Model:** mass, axis ranges and home flange position.
- **RSI:** one-cycle application, hold on a missed packet, stops on velocity and software-limit violations.
- **Free-space streaming:** 500 random full-scale policy steps with no controller stop; worst following error 1.48°.
- **Tool:** one command closes the jaws and turns the vacuum on, and the reverse.
- **Scripted pickup:** seal at 4.18 s, lift to 118 mm, 3.58 s continuous hold; release on the open command; edge overhang rejected; no arm or tool contact with the table.
- **Collision:** driving the tool into the table trips the following-error stop.

These are scripted results, not learned-policy results. The wrist camera
bracket (beside the pad, looking along its normal) is an assumed design.

## Learned policy (pi0.5)

`run_kr6_card.py` runs pi0.5 on this scene with the same protocol as the Panda
runner:

- **Inputs:** two 224 px views, an 8-value state and the prompt.
- **Execution:** ten-action chunks, five actions executed before re-planning, 20 s per trial.
- **Seeding:** fixed policy-noise seed 42.

The images are mirrored left-right. OpenPI rotates robosuite's raw render, which
is vertically flipped, by 180°; for an upright render that equals a horizontal
mirror. This was measured against the Panda pipeline's policy image (mean
absolute difference 8.8/255, from lighting settings only). A controller stop
ends the trial.

```bash
.venv-mlx/bin/python run_kr6_card.py --seeds 42 43 44 41000 41001 41002 41003 41004 41005
.venv-mlx/bin/python run_kr6_card.py --checkpoint runs/<training>/checkpoint --seeds ...
```

### Pretrained pi05_libero, zero-shot: 0/9 (`runs/kr6_pretrained_zero_shot`)

| Outcome | Trials |
| --- | --- |
| Collision stop (following error) after 1.4–5 s; the tool tips and the KUKA wrist/forearm is driven into the table | 7 |
| 20 s without approaching the card (closest pad-to-card gap 128 and 156 mm) | 2 |

The pad never touched a card. The policy was trained on a Panda with a
downward gripper, so it does not transfer to this arm and side-facing tool.

### KR 6 fine-tuning

`collect_kr6_demos.py` records the Panda contact/recovery expert strategy on
the KR 6, in five modes: normal, hover, lateral, tilted and re-attach. The
dataset format is `kr6-hybrid-demos-v1`. `train_panda_mlx.py` accepts it and
runs its development pickups on the KR 6 scene.

`datasets/kr6_recovery_v1` (seeds 1000–1127 and 11000–11015):

- 128/128 training episodes succeeded, 19,450 frames;
- 16/16 validation episodes succeeded, 2,419 frames;
- collected in 401 s.

```bash
.venv-mlx/bin/python collect_kr6_demos.py --output-dir datasets/kr6_recovery_v1 --train-episodes 128 --validation-episodes 16 --seed-start 1000
.venv-mlx/bin/python train_panda_mlx.py --dataset datasets/kr6_recovery_v1 --output-dir runs/kr6_sft_v1 --steps 800 --batch-size 4 --cache-size 160 --phase-balanced --validation-samples 48 --validation-every 100 --rollout-every 200 --development-seeds 31000 31001 31002
```

**Memory on a 64 GB Apple M5 Pro:** each cached image prefix costs about 65 MB,
and training peaks near 44 GB with a 160-entry cache. The `--cache-size 1024`
used on a larger machine would not fit. Steps take about 6 s.

Development seeds 31000–31002 select the checkpoint. Final results use the
untouched seeds 42–44 and 41000–41005.

### Fine-tuned `runs/kr6_sft_v1`: 2/9 held-out (`runs/kr6_sft_v1_eval`)

The run took 800 updates and 2 h 44 min, which is less than one pass over the
3,943 training anchors. Development pickups by checkpoint:

| Step | Development pickups |
| --- | --- |
| 200 | 1/3 |
| 400 | 0/3 |
| 600 | 0/3 |
| 800 | 1/3, selected (lowest validation loss among the tied checkpoints) |

The exported bundle reloads bit-exactly.

| Held-out outcome | Pretrained | Fine-tuned |
| --- | --- | --- |
| Pickup (attached, ≥ 50 mm for 2 s) | 0 | 2 (seed 44: 157 mm, 14.2 s; 41001: 145 mm, 10.1 s) |
| Attached, insufficient lift | 0 | 1 (41003: 6.9 mm) |
| Contact without a seal | 0 | 3 |
| No contact (closest 9, 16 and 76 mm) | 2 | 3 |
| Controller (collision) stop | 7 | 0 |

**Diagnosis.** Replaying the development rollouts shows prompt, level descents:
table height within 2.7–4.5 s at 1–3° tilt. The failures land 50–80 mm off the
card centre in the card's frame, outside the footprint needed for a seal (about
±24 × ±36 mm), and do not re-aim. Card localization is the weak point:

- the external view shows the card at about 15 × 10 px, in the arm's shadow and partly occluded during descent;
- the assumed wrist camera never shows the pad, and below about 40 mm the card fills its view with no reference.

Two in nine is progress, not reliability; with nine trials the confidence
interval is wide.
