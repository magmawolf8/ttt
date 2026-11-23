"""Scripted checks of the hybrid end effector, standalone and on the Panda.

Scripted motions use the evaluator card pose; these are mechanism checks, never
learned-policy results. Writes results.json and renders to --output-dir.
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from end_effector import build_gripper, manifest
from panda_suction import PandaHybridEnv, PandaSuctionDiagnostics

FLANGE_WORLD = """<mujoco><option timestep="0.002" integrator="implicitfast"/>
<visual><global offwidth="960" offheight="720"/></visual>
<worldbody><light pos="0 -0.4 0.6" dir="0 0.5 -1"/><light pos="0.3 0.3 0.5" dir="-0.5 -0.5 -1"/>
<geom type="plane" size="1 1 .01" pos="0 0 -0.3" rgba=".3 .3 .33 1"/>
<body name="flange"><geom type="cylinder" size="0.03 0.02" pos="0 0 -0.02" rgba=".8 .8 .8 1"
 contype="0" conaffinity="0"/><frame name="mount"/></body></worldbody></mujoco>"""


def render(model, data, path, lookat, distance, azimuth, elevation):
    with mujoco.Renderer(model, 720, 960) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
        renderer.update_scene(data, camera)
        Image.fromarray(renderer.render()).save(path)


def standalone(out, checks, report):
    spec = mujoco.MjSpec.from_string(FLANGE_WORLD)
    tool = mujoco.MjSpec.from_file(str(build_gripper(out / "gripper.xml")))
    spec.frame("mount").attach_body(tool.body("right_gripper"), "", "")
    model = spec.compile()
    data = mujoco.MjData(model)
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


def panda(out, checks, report):
    env = PandaHybridEnv(44)
    try:
        env.reset()
        model, data = env.sim.model._model, env.sim.data._data
        gripper = env.robots[0].gripper
        jaw = model.joint(gripper.correct_naming("jaw_left_joint")).qposadr[0]
        low, high = manifest()["jaws"]["travel_per_jaw_m"]
        checks["seven_value_action_interface"] = env.action_dim == 7
        checks["reset_pad_faces_down"] = bool(np.allclose(env.suction_tool.rotation[:, 2], [0, 0, -1], atol=1e-4))
        checks["footprint_uses_pad_radius"] = bool(np.isclose(env.suction_tool.suction_config["cup_radius_m"], manifest()["vacuum_pad"]["radius_m"]))
        for _ in range(12):
            env.step([0.] * 6 + [1.])
        checks["positive_command_vacuum_on_and_jaws_closed"] = bool(env.suction_tool.suction and data.qpos[jaw] > high - 5e-4)
        for _ in range(12):
            env.step([0.] * 6 + [0.])
        checks["zero_command_vacuum_off_and_jaws_open"] = bool(not env.suction_tool.suction and data.qpos[jaw] < low + 5e-4)

        table, arm_table_contacts = model.geom("table").id, set()

        def move(target, steps, on):
            start = env.suction_tool.position.copy()
            for fraction in np.linspace(0, 1, steps):
                desired = start + fraction * (np.asarray(target) - start)
                env.step([*np.clip((desired - env.suction_tool.position) / .05, -1, 1), 0, 0, 0, 1 if on else -1])

        def pickup(offset=(0., 0., 0.)):
            env.physics_observer = None
            env.reset()
            card = data.xpos[env.card_id] + data.xmat[env.card_id].reshape(3, 3) @ np.array(offset)  # scripted only
            diagnostics = PandaSuctionDiagnostics(env)

            def observe(environment):
                diagnostics.physics_step(environment)
                for contact in data.contact[:data.ncon]:
                    pair = {int(contact.geom1), int(contact.geom2)}
                    if table in pair and any(model.geom(g).name.startswith("robot0_") for g in pair):
                        arm_table_contacts.add(model.geom((pair - {table}).pop()).name)
            env.physics_observer = observe
            move([card[0], card[1], .06], 60, False)
            move([card[0], card[1], -.001], 60, True)
            move([card[0], card[1], -.001], 40, True)
            sealed = bool(data.eq_active[env.suction_tool.eq])
            return card, sealed, diagnostics

        card, sealed, diagnostics = pickup()
        checks["aligned_contact_seals"] = sealed
        move([card[0], card[1], .12], 80, True)
        render(model, data, out / "panda_lift.png", [card[0] + .03, card[1], .14], .5, 300, -20)
        move([card[0], card[1], .12], 60, True)
        score = diagnostics.report()
        checks["scripted_lift_passes_2s_hold"] = score["success"]
        report["scripted_pickup_diagnostics"] = score
        env.step([0.] * 6 + [-1.])
        checks["open_command_releases"] = not bool(data.eq_active[env.suction_tool.eq])
        _, sealed_on_edge, _ = pickup(offset=(.029, 0., 0.))
        checks["edge_overhang_rejected"] = not sealed_on_edge
        checks["no_arm_table_contact"] = not arm_table_contacts
        report["arm_table_contacts"] = sorted(arm_table_contacts)
    finally:
        env.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/end_effector_check"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checks = {}
    report = {"controller": "scripted mechanics validation using evaluator card pose",
              "learned_policy_result": False, "checks": checks}
    try:
        standalone(args.output_dir, checks, report)
        panda(args.output_dir, checks, report)
    finally:
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"checks": len(checks), "failed": [k for k, v in checks.items() if not v]}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
