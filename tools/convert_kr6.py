"""Convert KUKA's official KR 6 R900-2 description into a MuJoCo arm model.

Source: kuka-ros/kuka_robot_descriptions (Apache-2.0), package kuka_agilus_support,
pinned in vendor/kuka_robot_descriptions. Kinematics, joint ranges, velocity,
acceleration and torque limits, link inertias and meshes are KUKA's. Visual
Collada meshes are split by material into STL; collision meshes are copied.

Output: assets/kr6_r900_2/{kr6_r900_2.xml, kr6_r900_2.json, meshes/}.
Requires trimesh + pycollada (requirements-cad.txt):
    python tools/convert_kr6.py
"""
import json
from pathlib import Path
import shutil
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
import trimesh
import yaml
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/kuka_robot_descriptions"
PACKAGE = SOURCE / "kuka_agilus_support"
OUT = ROOT / "assets/kr6_r900_2"
MODEL = "kr6_r900_2"
LINKS = ["base_link", "link_1", "link_2", "link_3", "link_4", "link_5", "link_6"]
JOINTS = [f"joint_{i}" for i in range(1, 7)]
# Drive model: per joint, position feedback plus velocity feedforward (a position
# and a velocity actuator), with gravity compensated through the actuators
# (model-based feedforward, as in the KUKA controller). Total joint torque is
# clamped to KUKA's limits. Gains give a critically damped ~15 Hz loop on the
# worst-case joint inertia (Kp = I w^2, Kv = 2 I w). Gains and reflected rotor
# inertia are estimates; KUKA does not publish them.
KP = [40000., 48000., 11000., 600., 500., 200.]
KV = [850., 1000., 240., 12., 10., 4.]
ARMATURE = [0.4, 0.4, 0.2, 0.04, 0.04, 0.02]


def vec(values):
    return " ".join(f"{float(v):.10g}" for v in values)


def quat(rpy):
    q = Rotation.from_euler("xyz", rpy).as_quat()
    return [q[3], *q[:3]]


def origin(element):
    node = element.find("origin")
    if node is None:
        return np.zeros(3), np.zeros(3)
    return (np.fromstring(node.get("xyz", "0 0 0"), sep=" "),
            np.fromstring(node.get("rpy", "0 0 0"), sep=" "))


def add(parent, tag, **attrs):
    return ET.SubElement(parent, tag, {k: str(v) for k, v in attrs.items()})


def main():
    revision = subprocess.check_output(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True).strip()
    text = (PACKAGE / f"urdf/{MODEL}_macro.xacro").read_text()
    text = text.replace("${prefix}", "").replace("${package_name}", "kuka_agilus_support")
    robot = ET.fromstring(text)  # links/joints sit inside the xacro macro element
    links = {link.get("name"): link for link in robot.iter("link")}
    joints = {joint.get("name"): joint for joint in robot.iter("joint")}
    limits = yaml.safe_load((PACKAGE / f"config/{MODEL}_joint_limits.yaml").read_text())["joint_limits"]

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "meshes").mkdir(parents=True)
    root = ET.Element("mujoco", model="KUKA KR 6 R900-2")
    add(root, "compiler", angle="radian", autolimits="true", meshdir="meshes")
    asset = add(root, "asset")
    world = add(root, "worldbody")

    def geoms(body, link_name):
        link = links[link_name]
        pos, rpy = origin(link.find("visual"))
        scene = trimesh.load(PACKAGE / f"meshes/{MODEL}/visual/{link_name}.dae", force="scene")
        groups = {}
        for mesh in scene.dump(concatenate=False):
            rgb = tuple(np.round(np.asarray(mesh.visual.material.main_color)[:3] / 255., 3))
            groups.setdefault(rgb, []).append(mesh)
        for index, (rgb, meshes) in enumerate(sorted(groups.items())):
            name = f"{link_name}_visual_{index}"
            trimesh.util.concatenate(meshes).export(OUT / f"meshes/{name}.stl")
            add(asset, "mesh", name=name, file=f"{name}.stl")
            add(body, "geom", name=name, type="mesh", mesh=name, pos=vec(pos), quat=vec(quat(rpy)),
                group="1", contype="0", conaffinity="0", mass="0", rgba=vec([*rgb, 1]))
        pos, rpy = origin(link.find("collision"))
        name = f"{link_name}_collision"
        shutil.copy(PACKAGE / f"meshes/{MODEL}/collision/{link_name}.stl", OUT / f"meshes/{name}.stl")
        add(asset, "mesh", name=name, file=f"{name}.stl")
        # Group 3: collides but is hidden by default (visual meshes are shown instead).
        add(body, "geom", name=name, type="mesh", mesh=name, pos=vec(pos), quat=vec(quat(rpy)), group="3", mass="0")
        inertial = link.find("inertial")
        pos, rpy = origin(inertial)
        inertia = inertial.find("inertia").attrib
        add(body, "inertial", pos=vec(pos), quat=vec(quat(rpy)), mass=inertial.find("mass").get("value"),
            diaginertia=vec([inertia["ixx"], inertia["iyy"], inertia["izz"]]))

    body = add(world, "body", name="base_link", gravcomp="1")
    geoms(body, "base_link")
    joint_data = []
    for index, name in enumerate(JOINTS):
        joint = joints[name]
        pos, rpy = origin(joint)
        body = add(body, "body", name=joint.find("child").get("link"), pos=vec(pos), quat=vec(quat(rpy)), gravcomp="1")
        limit = joint.find("limit").attrib
        lower, upper, effort = float(limit["lower"]), float(limit["upper"]), float(limit["effort"])
        add(body, "joint", name=name, type="hinge", axis=joint.find("axis").get("xyz"), range=vec([lower, upper]),
            armature=ARMATURE[index], damping="0.5", actuatorgravcomp="true",
            actuatorfrcrange=vec([-effort, effort]))
        geoms(body, joint.find("child").get("link"))
        joint_data.append({"name": name, "lower_rad": lower, "upper_rad": upper, "effort_nm": effort,
                           "max_velocity_rad_s": limits[name]["max_velocity"],
                           "max_acceleration_rad_s2": limits[name]["max_acceleration"]})
    for frame in ["flange", "tool0"]:
        pos, rpy = origin(joints[f"link6-{frame}"])
        add(body, "site", name=frame, pos=vec(pos), quat=vec(quat(rpy)), size="0.005", rgba="1 0 0 0", group="4")
    # KUKA's collision meshes overlap at each joint. Exclude adjacent links only (the
    # base is welded to the world, so MuJoCo would not filter base/link_1 itself).
    contact = add(root, "contact")
    for parent, child in zip(LINKS, LINKS[1:]):
        add(contact, "exclude", body1=parent, body2=child)
    # MuJoCo collides meshes as convex hulls. Within the joint ranges these pairs'
    # hulls overlap although the true meshes do not (checked by mesh boolean):
    # link_4/link_6 beyond |A5| ~108 deg; link_2/link_4 beyond A3 ~145 deg
    # (115 cm^3 hull overlap at the +156 deg limit, none for the true meshes).
    for a, b in [("link_4", "link_6"), ("link_2", "link_4")]:
        add(contact, "exclude", body1=a, body2=b)
    actuator = add(root, "actuator")
    for index, data in enumerate(joint_data):
        add(actuator, "position", name=f"{data['name']}_servo", joint=data["name"], kp=KP[index],
            ctrlrange=vec([data["lower_rad"], data["upper_rad"]]))
    for index, data in enumerate(joint_data):
        vmax = data["max_velocity_rad_s"]
        add(actuator, "velocity", name=f"{data['name']}_velocity", joint=data["name"], kv=KV[index],
            ctrlrange=vec([-vmax, vmax]))
    ET.indent(root)
    ET.ElementTree(root).write(OUT / f"{MODEL}.xml", encoding="unicode")
    opw_text = (PACKAGE / "config/opw_parameters_kr6r900_2.yaml").read_text()
    opw = yaml.safe_load(opw_text.replace("deg(-90.0)", "-90.0"))  # joint offsets in degrees
    manifest = {"source": {"repository": "https://github.com/kuka-ros/kuka_robot_descriptions",
                           "revision": revision, "package": "kuka_agilus_support", "license": "Apache-2.0"},
                "robot": "KUKA KR 6 R900-2",
                "joints": joint_data,
                "opw_parameters": opw,
                "drive_model_estimates": {"kp_nm_per_rad": KP, "kv_nm_s_per_rad": KV, "armature_kg_m2": ARMATURE,
                                          "note": "KUKA does not publish servo gains or reflected inertia"},
                "home_rad": [0., -np.pi / 2, np.pi / 2, 0., 0., 0.]}
    (OUT / f"{MODEL}.json").write_text(json.dumps(manifest, indent=1))
    print(f"{OUT / (MODEL + '.xml')} from {revision[:12]}")


if __name__ == "__main__":
    main()
