"""Convert the Onshape STEP export of the hybrid end effector into simulator assets.

Input: one STEP file per part, all in the assembly frame (origin at the flange
face, +z along the tool axis), as exported from Onshape "R4 compact assembly -
20 mm". Output: merged binary STL meshes per (moving body, colour) and a
manifest with per-body mass properties, jaw travel and the vacuum-pad frame.

The STEP files carry no material data. Masses use the densities below and the
servo's catalogue mass; replace them with weighed values when available.

Requires OpenCASCADE bindings, e.g. a separate environment with
`pip install -r requirements-cad.txt`, then:
    python tools/convert_end_effector.py
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import re

import numpy as np
from OCP.BRep import BRep_Tool
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.GProp import GProp_GProps
from OCP.IFSelect import IFSelect_RetDone
from OCP.STEPControl import STEPControl_Reader
from OCP.TopAbs import TopAbs_FACE, TopAbs_REVERSED
from OCP.TopExp import TopExp_Explorer
from OCP.TopLoc import TopLoc_Location
from OCP.TopoDS import TopoDS

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "end_effector/R4 compact assembly - 20 mm"
OUT = ROOT / "assets/end_effector"
ONSHAPE = {"document": "3874d77147b84a0d86c284b4", "workspace": "5daf7b810f50e3db92b0cee2",
           "element": "01783236ac92a2283f6825d8", "name": "R4 compact assembly - 20 mm"}
# Routing references extend behind the flange along the arm; they are not rigid tool parts.
SKIP = ("REF_servo_cable", "BUY_PISCO_UB0425_20_B_tube_route")
# Parts that only exist to mount on the Panda's ISO 9409-1-A50 flange.
PANDA_INTERFACE = ("M01_Panda_ISO9409_A50_adapter", "P02_Panda_trial_pilot", "BUY_DIN7984_M6x10_PANDA_MATING")
XL330_CATALOGUE_MASS_KG = 0.018  # ROBOTIS XL330-M288-T


def density_g_cm3(name):
    """Assumed densities; the STEP export has no material assignments."""
    if name.startswith("BUY_PISCO"):
        return 1.5   # drawing envelope of pad + fitting, not the real solid
    if name.startswith("BUY_"):
        return 7.85  # steel fasteners, rail, carriages, bearing
    if name.startswith("M01"):
        return 2.70  # 6061 aluminium adapter
    if name.startswith(("P05", "M04")):
        return 1.10  # silicone pads, soft tube liner
    if name.startswith("M0"):
        return 7.85  # turned spacers
    return 1.20      # P parts: assumed solid printed polymer


def body_of(name):
    # Jaw, pad, carriage and carriage-screw names all carry their side.
    return "jaw_left" if "left" in name else "jaw_right" if "right" in name else "base"


def read(path):
    reader = STEPControl_Reader()
    if reader.ReadFile(str(path)) != IFSelect_RetDone:
        raise RuntimeError(f"Cannot read {path}")
    reader.TransferRoots()
    return reader.OneShape()  # OpenCASCADE converts lengths to millimetres


def colour(path):
    found = re.findall(r"COLOUR_RGB\('[^']*',([\d.eE+-]+),([\d.eE+-]+),([\d.eE+-]+)\)", path.read_text())
    if not found:
        return (0.6, 0.6, 0.6)
    return tuple(round(float(v), 3) for v in Counter(found).most_common(1)[0][0])


def triangles(shape, deflection_mm):
    BRepMesh_IncrementalMesh(shape, deflection_mm, False, 0.35, True)
    out = []
    explorer = TopExp_Explorer(shape, TopAbs_FACE)
    while explorer.More():
        face = TopoDS.Face(explorer.Current())
        location = TopLoc_Location()
        mesh = BRep_Tool.Triangulation_s(face, location)
        if mesh is not None:
            transform = location.Transformation()
            nodes = np.array([[p.X(), p.Y(), p.Z()] for p in
                              (mesh.Node(i).Transformed(transform) for i in range(1, mesh.NbNodes() + 1))])
            tris = np.array([mesh.Triangle(i).Get() for i in range(1, mesh.NbTriangles() + 1)]) - 1
            if face.Orientation() == TopAbs_REVERSED:
                tris = tris[:, ::-1]
            out.append(nodes[tris])
        explorer.Next()
    return np.concatenate(out) / 1000.  # metres


def write_stl(path, tris):
    tris = tris.astype(np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    record = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    record["n"], record["v"] = normals, tris
    with open(path, "wb") as handle:
        handle.write(b"hybrid end effector".ljust(80, b" "))
        handle.write(np.uint32(len(tris)).tobytes())
        handle.write(record.tobytes())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--deflection-mm", type=float, default=0.1)
    args = parser.parse_args()
    (args.output / "meshes").mkdir(parents=True, exist_ok=True)
    for old in (args.output / "meshes").glob("*.stl"):
        old.unlink()

    parts, groups = {}, defaultdict(list)
    for path in sorted(args.source.glob("*.step")):
        name = path.stem.split(" - ")[-1]
        if name.startswith(SKIP):
            continue
        shape = read(path)
        props = GProp_GProps()
        BRepGProp.VolumeProperties_s(shape, props)
        com = props.CentreOfMass()
        inertia = props.MatrixOfInertia()  # about the centre of mass, unit density, mm^5
        tris = triangles(shape, args.deflection_mm)
        interface = name.startswith(PANDA_INTERFACE)
        parts[name] = {"body": body_of(name), "panda_interface": interface, "rgb": colour(path),
                       "volume_mm3": props.Mass(), "density_g_cm3": density_g_cm3(name),
                       "com_mm": [com.X(), com.Y(), com.Z()],
                       "inertia_mm5": [[inertia.Value(r, c) for c in (1, 2, 3)] for r in (1, 2, 3)],
                       "min_m": tris.reshape(-1, 3).min(0).tolist(), "max_m": tris.reshape(-1, 3).max(0).tolist()}
        group = "panda_interface" if interface else parts[name]["body"]
        groups[(group, parts[name]["rgb"])].append(tris)

    servo = [p for n, p in parts.items() if n.startswith("BUY_ROBOTIS_XL330")]
    servo_volume = sum(p["volume_mm3"] for p in servo)
    for p in servo:
        p["density_g_cm3"] = XL330_CATALOGUE_MASS_KG / (servo_volume * 1e-6)
    for p in parts.values():
        p["mass_kg"] = p["density_g_cm3"] * p["volume_mm3"] * 1e-6

    bodies = {}
    for body in ["base", "jaw_left", "jaw_right"]:
        members = [p for p in parts.values() if p["body"] == body]
        mass = sum(p["mass_kg"] for p in members)
        com = sum(p["mass_kg"] * np.array(p["com_mm"]) for p in members) / mass / 1000.
        inertia = np.zeros((3, 3))
        for p in members:
            offset = np.array(p["com_mm"]) / 1000. - com
            inertia += p["density_g_cm3"] * 1e-6 * np.array(p["inertia_mm5"]) * 1e-6
            inertia += p["mass_kg"] * (offset @ offset * np.eye(3) - np.outer(offset, offset))
        bodies[body] = {"mass_kg": mass, "com_m": com.tolist(),
                        "fullinertia": [inertia[0, 0], inertia[1, 1], inertia[2, 2],
                                        inertia[0, 1], inertia[0, 2], inertia[1, 2]]}
    panda_interface_mass = sum(p["mass_kg"] for p in parts.values() if p["panda_interface"])

    meshes = []
    for index, ((group, rgb), chunks) in enumerate(sorted(groups.items())):
        name = f"{group}_{index:02d}"
        write_stl(args.output / "meshes" / f"{name}.stl", np.concatenate(chunks))
        meshes.append({"name": name, "file": f"meshes/{name}.stl", "group": group, "rgb": list(rgb)})
    write_stl(args.output / "meshes/palm_collision.stl",
              triangles(read(next(args.source.glob("*P03_integrated_palm_and_vacuum_bulkhead.step"))), 0.5))

    def box(name):
        return np.array(parts[name]["min_m"]), np.array(parts[name]["max_m"])
    palm_lo, palm_hi = box("P03_integrated_palm_and_vacuum_bulkhead")
    jaw_lo, jaw_hi = box("P04_integral_rack_jaw_left")
    pad_lo, pad_hi = box("P05_silicone_pad_left")
    stop_lo, stop_hi = box("BUY_ISO7380_M3x6_stop_-1")
    right_stop_lo, _ = box("BUY_ISO7380_M3x6_stop_1")
    adapter_lo, adapter_hi = box("M01_Panda_ISO9409_A50_adapter_AL6")
    vac_lo, vac_hi = box("BUY_PISCO_VPMB15RS_4J_drawing_envelope (1)")
    fitting_lo, fitting_hi = box("BUY_PISCO_VPMB15RS_4J_drawing_envelope")
    # Finger = the part of the left jaw that protrudes beyond the palm.
    finger = triangles(read(next(args.source.glob("*P04_integral_rack_jaw_left.step"))), 0.1).reshape(-1, 3)
    finger = finger[finger[:, 2] > palm_hi[2]]
    travel_open = float(jaw_lo[0] - stop_hi[0])                       # left jaw outer end meets its stop screw
    travel_close = float(min(-pad_hi[0], right_stop_lo[0] - jaw_hi[0]))  # pads meet, or rack end meets stop
    manifest = {
        "source": {"onshape": ONSHAPE, "step_directory": str(args.source.relative_to(ROOT)),
                   "parts_converted": len(parts), "skipped_route_references": list(SKIP),
                   "deflection_mm": args.deflection_mm},
        "frame": "assembly frame = flange frame: origin on the flange face, +z along the tool axis, jaws travel along x",
        "mass_note": "Estimated: STEP export has no materials. See density_g_cm3 per part; XL330 uses catalogue mass.",
        "bodies": bodies,
        "panda_interface_mass_kg": panda_interface_mass,
        "meshes": meshes,
        "collision": {
            "palm_mesh": "meshes/palm_collision.stl",
            "adapter_cylinder": {"radius_m": float(adapter_hi[0]), "z_m": [float(adapter_lo[2]), float(adapter_hi[2])]},
            "finger_box_left": {"min_m": finger.min(0).tolist(), "max_m": finger.max(0).tolist()},
            "pad_box_left": {"min_m": pad_lo.tolist(), "max_m": pad_hi.tolist()},
        },
        "jaws": {"axis": "left jaw closes along +x, right along -x, coupled by the M1 Z20 pinion",
                 "pinion_pitch_radius_m": 0.010,
                 "exported_opening_m": float(-2 * pad_hi[0]),
                 "travel_per_jaw_m": [-travel_open, travel_close],
                 "opening_range_m": [float(-2 * pad_hi[0] - 2 * travel_close), float(-2 * pad_hi[0] + 2 * travel_open)]},
        "vacuum_pad": {"model": "PISCO VPMB15RS-4J (drawing envelope)",
                       "face_center_m": [float((vac_lo[0] + vac_hi[0]) / 2), float(vac_hi[1]), float((vac_lo[2] + vac_hi[2]) / 2)],
                       "normal": [0., 1., 0.],
                       "radius_m": float((vac_hi[0] - vac_lo[0]) / 2),
                       "pad_depth_m": float(vac_hi[1] - vac_lo[1]),
                       "fitting_start_y_m": float(fitting_lo[1])},
        "parts": {name: {k: p[k] for k in ["body", "panda_interface", "density_g_cm3", "mass_kg"]}
                  for name, p in parts.items()},
    }
    (args.output / "end_effector.json").write_text(json.dumps(manifest, indent=1))
    total = sum(b["mass_kg"] for b in bodies.values())
    print(f"{len(parts)} parts -> {len(meshes)} meshes; mass {total:.3f} kg "
          f"(Panda interface {panda_interface_mass:.3f} kg); jaw travel {manifest['jaws']['travel_per_jaw_m']}")


if __name__ == "__main__":
    main()
