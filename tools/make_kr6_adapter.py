"""Generate the KR 6 R900-2 flange adapter: ISO 9409-1-31.5 (robot) -> ISO 9409-1-50 (tool).

The hybrid end effector was designed for the Panda's A50 flange. This plate
bolts to the KR 6 R900-2 flange and reproduces the Panda interface on top, so
the tool (its M01 adapter, P02 pilot and 4x M6 screws) mounts unchanged.

Robot side (KUKA KR 6 R900-2 data sheet, mounting flange): Ø20 H7 bore,
M5 threads on a Ø31.5 bolt circle at 45° pitch (7 threads + one Ø5 H7 pin hole),
max. thread engagement 6 mm. Tool side (Panda/ISO 9409-1-50-4-M6): Ø31.5 H7
recess for the tool's Ø31.35 pilot, 4x M6 on a Ø50 bolt circle.

Frame: origin at the robot flange face, +z away from the robot, +x towards the
robot's dowel-pin position. `TOOL_ROLL_DEG` rotates the tool-side pattern; the
tool's own frame is then rotated by the same angle about +z.

Writes end_effector/kr6_adapter/KR6_A31.5_to_A50_adapter.step, its mesh and a
manifest in assets/end_effector/. Requires cadquery-ocp (requirements-cad.txt).
"""
import json
import math
from pathlib import Path
import sys

from OCP.BRepAlgoAPI import BRepAlgoAPI_Cut, BRepAlgoAPI_Fuse
from OCP.BRepGProp import BRepGProp
from OCP.BRepPrimAPI import BRepPrimAPI_MakeCone, BRepPrimAPI_MakeCylinder
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.gp import gp_Ax2, gp_Dir, gp_Pnt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_end_effector import triangles, write_stl  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
STEP = ROOT / "end_effector/kr6_adapter/KR6_A31.5_to_A50_adapter.step"
OUT = ROOT / "assets/end_effector"
DENSITY_G_CM3 = 2.70  # 6061 aluminium

# All lengths in millimetres.
PLATE_DIAMETER, THICKNESS = 63., 12.
SPIGOT_DIAMETER, SPIGOT_HEIGHT = 19.98, 2.5      # Ø20 g6 into the robot's Ø20 H7 bore
ROBOT_PCD, M5_CLEARANCE = 31.5, 5.5
M5_HEAD_COUNTERBORE, M5_HEAD_DEPTH = 9.5, 5.5    # ISO 4762 M5x10 from the top
DOWEL_DIAMETER, DOWEL_DEPTH = 5., 6.             # Ø5 H7 pin, robot pin position at +x
TOOL_PILOT_RECESS, TOOL_RECESS_DEPTH = 31.5, 3.  # Ø31.5 H7 for the tool's P02 pilot
TOOL_PCD, M6_TAP_DRILL = 50., 5.                 # 4x M6 through
TOOL_ROLL_DEG = 0.


def cylinder(diameter, height, x=0., y=0., z=0.):
    return BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(x, y, z), gp_Dir(0, 0, 1)), diameter / 2, height).Shape()


def build():
    shape = BRepAlgoAPI_Fuse(cylinder(PLATE_DIAMETER, THICKNESS),
                             cylinder(SPIGOT_DIAMETER, SPIGOT_HEIGHT, z=-SPIGOT_HEIGHT)).Shape()
    cuts = [cylinder(TOOL_PILOT_RECESS, TOOL_RECESS_DEPTH + 1, z=THICKNESS - TOOL_RECESS_DEPTH)]
    # Robot bolts at 45, 135, 225, 315 deg (the pin occupies 0 deg); heads below the recess floor.
    head_floor = THICKNESS - TOOL_RECESS_DEPTH - M5_HEAD_DEPTH
    for angle in [45, 135, 225, 315]:
        x, y = ROBOT_PCD / 2 * math.cos(math.radians(angle)), ROBOT_PCD / 2 * math.sin(math.radians(angle))
        cuts += [cylinder(M5_CLEARANCE, THICKNESS + 1, x, y, -0.5),
                 cylinder(M5_HEAD_COUNTERBORE, THICKNESS, x, y, head_floor)]
    cuts.append(cylinder(DOWEL_DIAMETER, DOWEL_DEPTH, ROBOT_PCD / 2, 0., -0.01))
    for angle in [45, 135, 225, 315]:
        a = math.radians(angle + TOOL_ROLL_DEG)
        cuts.append(cylinder(M6_TAP_DRILL, THICKNESS + 1, TOOL_PCD / 2 * math.cos(a), TOOL_PCD / 2 * math.sin(a), -0.5))
    for cut in cuts:
        shape = BRepAlgoAPI_Cut(shape, cut).Shape()
    return shape


def main():
    shape = build()
    STEP.parent.mkdir(parents=True, exist_ok=True)
    writer = STEPControl_Writer()
    writer.Transfer(shape, STEPControl_AsIs)
    if writer.Write(str(STEP)) != IFSelect_RetDone:
        raise RuntimeError("STEP export failed")
    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shape, props)
    com, inertia = props.CentreOfMass(), props.MatrixOfInertia()
    mass = DENSITY_G_CM3 * props.Mass() * 1e-6
    write_stl(OUT / "meshes/kr6_adapter.stl", triangles(shape, 0.05))
    manifest = {
        "description": "ISO 9409-1-31.5 (KR 6 R900-2) to ISO 9409-1-50 (Panda interface) adapter plate",
        "step": str(STEP.relative_to(ROOT)), "mesh": "meshes/kr6_adapter.stl",
        "material": "6061 aluminium (assumed)", "mass_kg": mass,
        "com_m": [com.X() / 1000, com.Y() / 1000, com.Z() / 1000],
        "fullinertia": [DENSITY_G_CM3 * 1e-12 * inertia.Value(r, c) for r, c in [(1, 1), (2, 2), (3, 3), (1, 2), (1, 3), (2, 3)]],
        "thickness_m": THICKNESS / 1000, "diameter_m": PLATE_DIAMETER / 1000,
        "tool_roll_deg": TOOL_ROLL_DEG,
        "fasteners": {"robot": "4x ISO 4762 M5x10 at 45/135/225/315 deg, Ø5 h6 dowel pin at 0 deg",
                      "tool": "existing 4x DIN 7984 M6x10 (thread fully through the 12 mm plate)"},
    }
    (OUT / "kr6_adapter.json").write_text(json.dumps(manifest, indent=1))
    print(f"{STEP.relative_to(ROOT)}: {mass * 1000:.1f} g")


if __name__ == "__main__":
    main()
