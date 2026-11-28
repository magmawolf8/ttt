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
| Observations | `agentview_image` and `robot0_eye_in_hand_image` (224×224 RGB), robot proprioception including `robot0_gripper_qpos` (the two jaws), `vacuum_on`, `vacuum_attached`. The card pose is not observed |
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
