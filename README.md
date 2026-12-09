# Panda + hybrid jaw/vacuum end effector in MuJoCo

A physics simulation of a Franka Panda carrying the custom **"R4 compact assembly
– 20 mm"** end effector, on a table with one playing card. It is set up as a
robosuite training environment with nothing attached: no policy, no
demonstrations, no reward.

The tool has two jaws on DOLD MGN7 linear guides, driven by a ROBOTIS
XL330-M288-T servo through a 20-tooth, module-1 rack and pinion, plus a PISCO
VPMB15 vacuum pad on the side of the palm. It mounts on the Panda's
ISO 9409-1-A50 flange.

## Setup

Python 3.10–3.12 on Windows, Linux or macOS:

```bash
python setup_env.py          # creates .venv, installs requirements.txt, patches robosuite on Windows
```

Then, with the `.venv` interpreter (`.venv\Scripts\python.exe` on Windows,
`.venv/bin/python` elsewhere):

```bash
python check_sim.py          # physics checks + renders in runs/check_sim/
python view_scene.py         # interactive viewer (macOS: run with mjpython)
```

On a headless Linux machine robosuite renders through EGL, which needs working
OpenGL/EGL drivers. `view_scene.py` needs a display.

## Using the environment

```python
from hybrid_env import PandaHybridEnv

env = PandaHybridEnv(seed=0)                 # seeds the sequence of card placements
obs = env.reset()
obs, reward, done, info = env.step(action)   # action: 7 values in [-1, 1]
```

| | |
|---|---|
| Action | robosuite `OSC_POSE` end-effector delta `[dx, dy, dz, rx, ry, rz]`, then one tool command: positive closes the jaws and turns the vacuum on; zero or negative opens them and turns it off |
| Observations | `agentview_image` (external), `gripper0_wrist_cam_image` (jaws) and `gripper0_pad_cam_image` (vacuum pad), all 224×224 RGB; robot proprioception including `robot0_gripper_qpos` (the two jaws), `vacuum_on`, `vacuum_attached`. The card pose is not observed |
| Reset | Card at a random position (x 0.40–0.52 m, y ±0.10 m) and yaw. Arm at a fixed pose: pad 0.23 m above the table facing down, tool axis pointing back toward the base |
| Task | `reward()` returns 0 and `_check_success()` returns False. Define both for your task. `env.card_clearance()` gives the card's height above the table |
| Rate | 20 Hz control, 2 ms physics steps; `horizon` 1000, `ignore_done=True` |

## Files

| Path | Contents |
|---|---|
| `hybrid_env.py` | `PandaHybridEnv`, the robosuite gripper model `HybridGripper`, and the vacuum model `VacuumPad` |
| `end_effector.py` | Builds the gripper MJCF from `assets/end_effector/` |
| `assets/scene.xml` | Table, card, camera and lighting |
| `assets/suction.json` | Vacuum seal and holding limits |
| `assets/end_effector/` | Gripper meshes and `end_effector.json` (mass properties, jaw travel, pad frame) |
| `end_effector/R4 compact assembly - 20 mm/` | Onshape STEP export, one file per part |
| `tools/convert_end_effector.py` | Regenerates `assets/end_effector/` from the STEP files (separate environment: `requirements-cad.txt`) |
| `tools/patch_robosuite_windows.py` | Windows fixes for robosuite 1.4.1, run by `setup_env.py` |
| `check_sim.py` | Physics checks |
| `view_scene.py` | Interactive viewer |

## Model

| Element | Model |
|---|---|
| Jaws | Two slide joints coupled 1:1 (the pinion). Travel per jaw −15 to +10 mm, so the opening is 50 to 0 mm. Position servo force-limited to 52 N (XL330 stall torque 0.52 N·m at a 10 mm pitch radius). The jaws cover full travel in about 0.4 s |
| Vacuum pad | `eef` body at the pad face (0, 70, 56) mm in the CAD frame, with a 15 mm contact disk |
| Seal | A weld to the card forms after the pad has been in contact for 40 ms, inside the card footprint (inset by the 7.5 mm pad radius), within 12° of the card normal and moving slower than 0.04 m/s relative to it. It releases on the open command, above 2 N of holding force, or above 8 mm of constraint error |
| Mount | Bolt pattern rotated −90° from the Franka Hand orientation. With the Franka Hand orientation, `link7` goes 17 mm into the table when the pad reaches the card. With this mount, the nearest link stays 26 mm above it |
| Collision | Palm convex hull, adapter cylinder, finger and pad boxes, pad cylinders. Visual meshes do not collide |
| Cameras | Two tool cameras on assumed brackets (`end_effector.py`). `wrist_cam` sits on the palm's rear top edge, opposite the pad, and looks across the fingertips: both jaws, the gap and the object beyond. `pad_cam` sits beside the pad and looks along its normal: the pad lip and what it is about to touch. The Panda's stock `robot0_eye_in_hand` camera is not used: with this tool it sits behind the palm plate and looks into the palm block |

The STEP export has no materials, so **masses are density estimates** (total
326 g, of which 81 g is the Panda adapter, pilot and M6 screws):

| Material | Density |
| --- | --- |
| Steel (purchased hardware) | 7.85 g/cm³ |
| 6061 aluminium (adapter) | 2.70 g/cm³ |
| Silicone pads | 1.10 g/cm³ |
| Printed parts (assumed solid) | 1.20 g/cm³ |
| XL330 servo | 18 g catalogue mass |

The pad faces sideways, perpendicular to the tool axis. Picking up a face-down
card therefore needs the flange axis horizontal.

## Board tasks and pi0.5 post-training

`BoardEnv` (`board_env.py`) adds a 3×3 board, three pawns and a discard zone to the card
table. Every scene contains every object, so only the instruction selects the task:

| Task | Tool | Instruction | Success, scored from simulator state |
|---|---|---|---|
| `pick_card` | vacuum | "pick up the card" | sealed, lowest point ≥ 50 mm above the table for 2 s |
| `place_card` | vacuum | "put the card on the discard zone" | carried, released, at rest with its centre within 20 mm of the zone centre for 1 s |
| `pick_piece` | jaws | "pick up the red pawn" | named pawn between both pads, ≥ 50 mm for 2 s |
| `move_piece` | jaws | "move the blue pawn to the top left square" | named pawn carried, released, upright and at rest fully inside the named square for 1 s |

No other pawn may be moved more than 20 mm. Squares are named as the external camera sees
them: "top" is the row nearest the robot, "left" is −y.

| Path | Contents |
|---|---|
| `tasks.py` | Instructions, time limits and the staged evaluators |
| `experts.py` | Scripted experts (they read simulator state; used for labels and as the reference) |
| `policy_io.py` | The policy's observation: three images, an 8-value state, the instruction |
| `rollout.py` | One episode of an expert or a policy, scored |
| `collect_demos.py`, `check_demos.py` | Record demonstrations; replay them to verify they reproduce |
| `eval_policy.py` | Closed-loop evaluation against an OpenPI policy server, controls, open-loop action error |
| `openpi_ext/` | OpenPI training configurations, LeRobot conversion, wrappers for OpenPI's scripts |
| `cloud/`, `sky/` | Cluster-side scripts and the SkyPilot task YAMLs that run them |

Locally (simulator only, no GPU needed):

```bash
pip install -r requirements-eval.txt
python collect_demos.py --output-dir datasets/try --episodes-per-task 4 --seed-start 0
python check_demos.py --dataset datasets/try
python eval_policy.py --policy expert --episodes-per-task 10 --output-dir runs/expert
```

Training and policy evaluation run on AWS through SkyPilot, on one L40S (`g6e.2xlarge`):

```bash
sky jobs launch -n ttt-smoke   sky/smoke.yaml                      # toy-scale test of every stage
sky jobs launch -n ttt-collect sky/collect.yaml                    # dataset to s3://<bucket>/datasets/board_v1
sky jobs launch -n ttt-lora    sky/train.yaml --env EXP=lora_v1    # train, evaluate every checkpoint, final test
```

Scene seeds are disjoint by purpose: training from 0, validation from 20000, development
(checkpoint selection) from 30000, final test from 40000, controls from 50000.

## Chess-and-cards table

`ChessEnv` (`chess_env.py`) is a larger scene on the same table: an 8×8 board of 4 cm squares
(rank 1 nearest the robot, file a on its left), up to 32 pieces coloured by type (hue) and
side (light or dark), a tray of eight cells beside each edge of the board, and a card row in
front of it (deck, three slots, discard pile) with up to six coloured cards. Each scene seed
draws how many pieces there are (2–32), which, where they stand, what is already on the
trays and where the cards lie.

| Task | Tool | Example instruction |
|---|---|---|
| `move` | jaws | "move the white knight from g1 to f3" |
| `remove` | jaws | "take the black pawn on e5 off the board" (to the nearest free tray cell) |
| `place` | jaws | "put the white queen from the tray on d1" |
| `capture` | jaws | "capture the black pawn on e5 with the white knight on f3" (two moves) |
| `deal` | vacuum | "deal a card to slot 2" (top card of the deck) |
| `discard` | vacuum | "discard the red card" |
| `move_card` | vacuum | "move the blue card to slot 3" |
| `return_card` | vacuum | "put the yellow card back on the deck" |

A task succeeds when every object it moves is where the instruction says, released and at
rest for 1 s (a piece wholly inside its square: within 9 mm of the centre on each axis), and
no other piece was pushed 10 mm, lifted or knocked over. Demonstrations are chains of one to
eight instructions per scene with no reset between them. Five squares, removing knights,
discarding the green card and one wording per task never appear in training
(`chess_tasks.py`), to test whether a policy follows the instruction.

| Path | Contents |
|---|---|
| `chess_env.py` | The scene, its random layouts and suction that works on any card |
| `chess_tasks.py` | Instructions, held-out sets and the evaluator |
| `chess_experts.py` | Scripted experts for piece moves and card handling |
| `chess_rollout.py` | Chains of tasks run by the expert or a policy |
| `chess_collect.py`, `chess_check.py`, `chess_eval.py` | Record, replay-check and evaluate, as for the board tasks |

```bash
python chess_collect.py --output-dir datasets/chess_try --scenes 8 --seed-start 0
python chess_check.py --dataset datasets/chess_try
python chess_eval.py --policy expert --episodes-per-task 10 --output-dir runs/chess_expert
sky jobs launch -n ttt-chess-collect sky/chess_collect.yaml       # dataset to s3://<bucket>/datasets/chess_v1
```

Training uses `sky/train.yaml` with `--env SCENE=chess` (see the examples in that file).

A few options matter for this scene:

- **Decisive final moves.** The piece expert keeps a smallest step and a 2.5 mm threshold when
  it comes down to grasp or set down (`FINE_FLOOR`, `FINE_TOLERANCE_M` in `chess_experts.py`).
  A policy trained on demonstrations that crept the last millimetres hovered above the piece
  and closed on nothing.
- **One jaw angle.** The piece expert holds the jaws at -45° unless a neighbour is in the way
  (`YAWS` in `chess_experts.py`); that fits 94% of piece moves. When it preferred straight
  jaws, half of all moves needed a turn that depended on the neighbours at both ends, and the
  policy's angle was close to arbitrary.
- **Missed grasps.** `chess_collect.py --mishap-fraction 0.12` (`MISHAP_FRACTION` in
  `sky/chess_collect.yaml`) starts that share of piece tasks from a missed grasp that is run
  but not recorded, so the recorded episode begins with the jaws closed on nothing beside the
  piece.
- **Arm state.** pi0.5 reads the arm state only as numbers in its prompt, and by default the
  model does not get it. `--env STATE_INPUT=1` in `sky/train.yaml` turns it on for training
  and for the policy server.
- **Tool paths.** `chess_eval.py` saves where the pieces stood and where the tool went in
  every policy episode (`pieces_at_start_mm`, `tool_path_mm` with the jaw turn, and
  `first_disturbance` in `results.json`), to tell a wrong target from an imprecise one.
- **One more evaluation.** `sky/chess_eval.yaml` evaluates a saved checkpoint again with any
  `chess_eval.py` arguments, without training.

## Checks

`check_sim.py` runs 25 checks. Motions are scripted from the true card pose,
so they test the mechanism and the interface, not any learned behaviour.

- Standalone gripper: mass matches the manifest; jaws reach −15/0/+10 mm and stay mirrored, giving openings of 50/20/0 mm; the tool point sits on the pad face.
- Jaw grasp, jaws pointing down: boxes of 20 mm/50 g, 30 mm/200 g and 40 mm/500 g slip less than 2 mm over 3 s under gravity. This uses the Panda scene's solver settings (elliptic friction cone, `impratio` 20). With MuJoCo's defaults the boxes creep out of the jaws.
- On the Panda:
  - Interface: 7-value action; the expected observations are present and no card pose is observed; the pad faces down at reset; the seal check uses the pad's radius.
  - Physics: the scene stays still over 2 s of idle physics; one command closes the jaws with the vacuum on, and the next opens them with it off.
  - Pickup: an aligned pad seals, lifts the card to 119 mm and holds it for 5.15 s; the open command releases it; a pad placed 29 mm off-centre (over the card edge) does not seal; the arm never touches the table.

## License

MIT (`LICENSE`). Depends on robosuite (MIT) and MuJoCo (Apache-2.0).
