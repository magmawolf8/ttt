"""Physics checks of the hybrid end effector, standalone and on the Panda.

Motions are scripted from the true card pose; these validate the mechanism and
the environment interface, not any learned behaviour. Writes results.json and
renders to --output-dir; exits nonzero if any check fails.
"""
import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from PIL import Image

from end_effector import build_gripper, manifest
from hybrid_env import PandaHybridEnv

# Same solver settings as the Panda scene (robosuite base: elliptic cone, impratio 20).
FLANGE_WORLD = """<mujoco><option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="20"/>
<visual><global offwidth="960" offheight="720"/></visual>
<worldbody><light pos="0 -0.4 0.6" dir="0 0.5 -1"/><light pos="0.3 0.3 0.5" dir="-0.5 -0.5 -1"/>
<geom type="plane" size="1 1 .01" pos="0 0 -0.3" rgba=".3 .3 .33 1"/>
<body name="flange"><geom type="cylinder" size="0.03 0.02" pos="0 0 -0.02" rgba=".8 .8 .8 1"
 contype="0" conaffinity="0"/><frame name="mount"/></body></worldbody></mujoco>"""


def render(model, data, path, lookat, distance, azimuth, elevation):
    with mujoco.Renderer(model, 720, 960) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
        options = mujoco.MjvOption()
        options.geomgroup[0] = 0  # visual meshes only; collision geoms (group 0) z-fight with them
        renderer.update_scene(data, camera, options)
        Image.fromarray(renderer.render()).save(path)


def tool_on_flange(out, flange_euler="0 0 0", box=None):
    spec = mujoco.MjSpec.from_string(FLANGE_WORLD.replace('<body name="flange">', f'<body name="flange" euler="{flange_euler}">'))
    tool = mujoco.MjSpec.from_file(str(build_gripper(out / "gripper.xml")))
    spec.frame("mount").attach_body(tool.body("right_gripper"), "", "")
    if box is not None:  # (position, width, mass): a free box between the jaws
        body = spec.worldbody.add_body(name="object", pos=box[0])
        body.add_freejoint()
        body.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[box[1] / 2, .008, .008], mass=box[2],
                      friction=[1, .01, .0001])
    model = spec.compile()
    return model, mujoco.MjData(model)


def standalone(out, checks, report):
    model, data = tool_on_flange(out)
    expected = manifest()
    mass = sum(model.body_mass[model.body(name).id] for name in ["right_gripper", "jaw_left", "jaw_right", "eef"])
    checks["mass_matches_manifest"] = bool(np.isclose(mass, sum(b["mass_kg"] for b in expected["bodies"].values())))
    low, high = expected["jaws"]["travel_per_jaw_m"]
    left, right = (model.joint(f"jaw_{side}_joint").qposadr[0] for side in ["left", "right"])
    pads = [model.geom(f"{side}_pad_collision").id for side in ["left", "right"]]
    openings = {}
    for target in [low, 0., high, low]:
        data.ctrl[0] = target
        for _ in range(500):
            mujoco.mj_step(model, data)
        openings[target] = float(data.geom_xpos[pads[1]][0] - data.geom_xpos[pads[0]][0] - 2 * model.geom_size[pads[0]][0])
        checks[f"jaw_target_{target * 1000:+.0f}mm_reached"] = bool(abs(data.qpos[left] - target) < 5e-4)
        checks[f"jaws_mirrored_at_{target * 1000:+.0f}mm"] = bool(abs(data.qpos[left] - data.qpos[right]) < 1e-5)
    checks["opening_range_0_to_50mm"] = bool(np.allclose([openings[low], openings[high]], [.05, 0.], atol=1e-3))
    site = data.site_xpos[model.site("grip_site").id]
    checks["tcp_on_pad_face"] = bool(np.allclose(site, expected["vacuum_pad"]["face_center_m"], atol=1e-6))
    report["standalone"] = {"mass_kg": float(mass), "pad_opening_m": {str(k): v for k, v in openings.items()},
                            "tcp_m": site.tolist()}
    data.ctrl[0] = 0.
    for _ in range(500):
        mujoco.mj_step(model, data)
    render(model, data, out / "end_effector.png", [0, .015, .05], .32, 135, -25)


def jaw_grasp(out, checks, report):
    """Jaws pointing down clamp a free box, then hold it against gravity for 3 s."""
    low, high = manifest()["jaws"]["travel_per_jaw_m"]
    probe, probe_data = tool_on_flange(out, "3.14159265 0 0")
    probe_data.ctrl[0] = low
    mujoco.mj_forward(probe, probe_data)
    between_pads = probe_data.site_xpos[probe.site("jaw_site").id].copy()
    report["jaw_grasp"] = {}
    for width, mass in [(.02, .05), (.03, .2), (.04, .5)]:
        model, data = tool_on_flange(out, "3.14159265 0 0", (between_pads, width, mass))
        gravity = model.opt.gravity.copy()
        model.opt.gravity[:] = 0
        data.ctrl[0] = low
        for _ in range(300):
            mujoco.mj_step(model, data)
        data.ctrl[0] = high
        for _ in range(1000):
            mujoco.mj_step(model, data)
        start = data.xpos[model.body("object").id].copy()
        model.opt.gravity[:] = gravity
        for _ in range(1500):
            mujoco.mj_step(model, data)
        slip = float(np.linalg.norm(data.xpos[model.body("object").id] - start))
        key = f"{width * 1000:.0f}mm_{mass * 1000:.0f}g"
        report["jaw_grasp"][key] = {"slip_m": slip, "servo_force_n": float(data.actuator_force[0])}
        checks[f"jaws_hold_{key}_for_3s"] = slip < .002


def panda(out, checks, report):
    env = PandaHybridEnv(44)
    try:
        obs = env.reset()
        model, data = env.sim.model._model, env.sim.data._data
        jaw = model.joint(env.robots[0].gripper.correct_naming("jaw_left_joint")).qposadr[0]
        low, high = manifest()["jaws"]["travel_per_jaw_m"]
        checks["seven_value_action_interface"] = env.action_dim == 7
        checks["observations_present"] = all(key in obs for key in [
            "agentview_image", "gripper0_wrist_cam_image", "gripper0_pad_cam_image", "robot0_gripper_qpos", "robot0_eef_pos",
            "vacuum_on", "vacuum_attached"]) and obs["agentview_image"].shape == (224, 224, 3)
        checks["card_pose_not_observed"] = not any("card" in key for key in obs)
        checks["reset_pad_faces_down"] = bool(np.allclose(env.vacuum.rotation[:, 2], [0, 0, -1], atol=1e-4))
        checks["footprint_uses_pad_radius"] = bool(np.isclose(env.vacuum.config["pad_radius_m"], manifest()["vacuum_pad"]["radius_m"]))
        card_rest = data.xpos[env.card_id].copy()
        for _ in range(40):  # 2 s idle: physics only, tool open
            obs, *_ = env.step([0.] * 6 + [-1.])
        checks["idle_scene_stable"] = bool(np.isfinite(data.qpos).all() and np.linalg.norm(data.xpos[env.card_id] - card_rest) < 1e-3)
        for _ in range(12):
            obs, *_ = env.step([0.] * 6 + [1.])
        checks["positive_command_vacuum_on_and_jaws_closed"] = bool(
            env.vacuum.suction and float(obs["vacuum_on"]) == 1 and data.qpos[jaw] > high - 5e-4)
        for _ in range(12):
            obs, *_ = env.step([0.] * 6 + [0.])
        checks["zero_command_vacuum_off_and_jaws_open"] = bool(
            not env.vacuum.suction and float(obs["vacuum_on"]) == 0 and data.qpos[jaw] < low + 5e-4)

        table, arm_table_contacts = model.geom("table").id, set()

        def move(target, steps, on):
            start = env.vacuum.position.copy()
            for fraction in np.linspace(0, 1, steps):
                desired = start + fraction * (np.asarray(target) - start)
                env.step([*np.clip((desired - env.vacuum.position) / .05, -1, 1), 0, 0, 0, 1 if on else -1])

        hold = {"current": 0., "maximum": 0., "clearance": 0.}

        def observe(environment):
            clearance = environment.card_clearance()
            hold["clearance"] = max(hold["clearance"], clearance)
            hold["current"] = hold["current"] + model.opt.timestep if environment.vacuum.attached and clearance >= .05 else 0.
            hold["maximum"] = max(hold["maximum"], hold["current"])
            for contact in data.contact[:data.ncon]:
                pair = {int(contact.geom1), int(contact.geom2)}
                if table in pair and any(model.geom(g).name.startswith("robot0_") for g in pair):
                    arm_table_contacts.add(model.geom((pair - {table}).pop()).name)

        def pickup(offset=(0., 0., 0.)):
            env.physics_observer = None
            env.reset()
            hold.update(current=0., maximum=0., clearance=0.)
            card = data.xpos[env.card_id] + data.xmat[env.card_id].reshape(3, 3) @ np.array(offset)  # scripted only
            env.physics_observer = observe
            move([card[0], card[1], .06], 60, False)
            move([card[0], card[1], -.001], 60, True)
            move([card[0], card[1], -.001], 40, True)
            return card, env.vacuum.attached

        card, sealed = pickup()
        checks["aligned_contact_seals"] = sealed
        move([card[0], card[1], .12], 80, True)
        render(model, data, out / "panda_lift.png", [card[0] + .03, card[1], .14], .5, 300, -20)
        move([card[0], card[1], .12], 60, True)
        checks["lifted_card_held_2s_above_50mm"] = hold["maximum"] >= 2.
        report["scripted_pickup"] = {"maximum_hold_s": hold["maximum"], "maximum_card_clearance_m": hold["clearance"],
                                     "vacuum_events": env.vacuum.events.copy()}
        env.step([0.] * 6 + [-1.])
        checks["open_command_releases"] = not env.vacuum.attached
        _, sealed_on_edge = pickup(offset=(.029, 0., 0.))
        checks["edge_overhang_rejected"] = not sealed_on_edge
        checks["no_arm_table_contact"] = not arm_table_contacts
        report["arm_table_contacts"] = sorted(arm_table_contacts)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/check_sim"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checks = {}
    report = {"controller": "scripted motions using the true card pose", "checks": checks}
    try:
        standalone(args.output_dir, checks, report)
        jaw_grasp(args.output_dir, checks, report)
        panda(args.output_dir, checks, report)
    finally:
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"checks": len(checks), "failed": [k for k, v in checks.items() if not v]}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
