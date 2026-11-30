# Hybrid jaw + vacuum end effector

The simulator includes the Onshape design **"R4 compact assembly - 20 mm"**
(document "Panda Hybrid R3 - Guided Jaws and Integrated Vacuum"). It has two
jaws on DOLD MGN7 linear guides, driven by a ROBOTIS XL330-M288-T servo
through a 20-tooth, module-1 rack and pinion. A PISCO VPMB15 vacuum pad sits
on the side of the palm. The tool mounts on the Panda ISO 9409-1-A50 flange.

```bash
# Scripted mechanism checks (standalone and on the Panda), with renders:
.venv-mlx/bin/python tools/check_end_effector.py --output-dir runs/my_end_effector_check
# Interactive viewer:
.venv-mlx/bin/mjpython view_scene.py --hybrid
```

## Source and conversion

`end_effector/R4 compact assembly - 20 mm/` holds the Onshape export: one STEP
file per part, all in the assembly frame. `tools/convert_end_effector.py`
converts these into `assets/end_effector/`:

- merged STL meshes for each moving body and colour;
- `end_effector.json`, holding mass properties, jaw travel, the vacuum-pad frame and provenance.

The converter needs OpenCASCADE (`requirements-cad.txt`), installed in a
separate environment. Two routing references (servo cable and vacuum tube)
are omitted, because they run back along the arm.

The STEP export carries no materials, so **masses are estimates**:

| Material | Density |
| --- | --- |
| Steel (purchased hardware) | 7.85 g/cm³ |
| 6061 aluminium (adapter) | 2.70 g/cm³ |
| Silicone pads | 1.10 g/cm³ |
| Printed parts (assumed solid) | 1.20 g/cm³ |
| XL330 servo | 18 g catalogue mass |

The total is 326 g, of which 81 g is the Panda adapter, pilot and M6 screws.
Replace the estimates with weighed parts when available.

## Model (`end_effector.py`)

| Element | Model |
| --- | --- |
| Frame | Flange face origin, +z tool axis, jaws travel along x (CAD frame) |
| Jaws | Two slide joints, coupled 1:1 by an equality constraint (the pinion). Travel per jaw -15 to +10 mm; opening 50 to 0 mm (20 mm as exported). Limits come from the end stops and from the pads meeting |
| Jaw drive | Position actuator on the jaw tendon, force limited to 52 N (XL330 stall torque 0.52 N·m at 10 mm pitch radius) |
| Vacuum pad | `eef` body at the pad face (0, 70, 56) mm, with +z along the pad normal (CAD +y). A 15 mm `cup_contact` disk and the `grip_site` TCP match the original cup interface |
| Collision | Palm convex hull, adapter cylinder, finger and pad boxes, pad cylinders. Visual meshes do not collide. Contact parameters match the original scene and cup |

The pad faces sideways, perpendicular to the tool axis. Picking up a face-down
card therefore needs the flange axis horizontal, with the jaws pointing
sideways. The TCP is the pad face. A `jaw_site` marks the point between the
fingertips.

## Action interface

The seven-value action is unchanged. The seventh value drives both mechanisms
together:

- **positive:** jaws close and vacuum turns on;
- **zero or negative:** jaws open and vacuum turns off.

The jaws move at the native Panda gripper's normalized rate, about 0.4 s for
full travel. The vacuum uses the original attachment rules (`CardSim`), with
the footprint check using this pad's 7.5 mm radius.

## KUKA KR 6 R900-2

The hardware arm is a KR 6 R900-2. The tool mounts unchanged on an
ISO 9409-1-31.5 → A50 adapter plate; see the [KR 6 guide](kr6.md).

## Panda integration (`PandaHybridEnv`)

- **Mount:** the bolt pattern is rotated -90° from the Franka Hand orientation
  (robosuite's standard gripper mount). With the Franka Hand orientation,
  `link7` penetrates the table by 17 mm when the pad reaches the card. With
  this mount, the nearest link stays 26 mm above it.
- **Reset:** reset puts the TCP at (0.45, 0, 0.23) m with the pad down and
  the tool axis pointing back toward the base (-x). With the pad down, the
  Panda cannot point the tool axis away from its base.

`tools/check_end_effector.py` passes 19 scripted checks:

- mass and jaw travel, opening 50/20/0 mm with mirrored jaws;
- TCP on the pad face;
- one command for both jaws and vacuum;
- aligned seal, then lift to 119 mm with a 5.15 s hold;
- release on the open command;
- edge-overhang rejection;
- no arm–table contact.

The original suction-cup checks (`tools/check_panda_suction.py`) still pass
74/74.

These are scripted mechanism results, not learned-policy results. The
pretrained policy has not been evaluated with this tool. Its training gripper
had parallel fingers along the tool axis, not a side-facing pad.
