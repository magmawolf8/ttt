"""Scripted checks of the KR 6 R900-2 card scene and its RSI-style control path.

Scripted motions use the evaluator card pose; these are mechanism and
controller checks, never learned-policy results. Writes results.json and renders.
"""
import argparse
import json
from pathlib import Path
import sys

import mujoco
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from episode_diagnostics import EpisodeDiagnostics
from kr6_card_sim import KR6CardSim, KukaRSI, RESET_POSITION, arm_manifest

# KUKA KR 6 R900-2 data sheet: axis ranges (deg) and approx. 55 kg.
DATASHEET_RANGES = [(-170, 170), (-190, 45), (-120, 156), (-185, 185), (-120, 120), (-350, 350)]
ARM = ["base_link"] + [f"link_{i}" for i in range(1, 7)]
TOOL = ["kr6_adapter", "right_gripper", "jaw_left", "jaw_right", "eef"]


def model_checks(sim, checks, report):
    m = sim.model
    arm_mass = sum(m.body_mass[m.body(name).id] for name in ARM)
    checks["arm_mass_matches_datasheet_55kg"] = bool(abs(arm_mass - 55.) < 1.)
    ranges = np.degrees(m.jnt_range[sim.arm_joints])
    checks["axis_ranges_match_datasheet"] = bool(np.allclose(ranges, DATASHEET_RANGES, atol=.01))
    d = mujoco.MjData(m)
    d.qpos[sim.qpos_index] = arm_manifest()["home_rad"]
    mujoco.mj_forward(m, d)
    flange = d.site_xpos[m.site("flange").id]
    # OPW: a1 + c3 + c4 forward, c1 + c2 + |a2| up.
    checks["home_flange_matches_kinematics"] = bool(np.allclose(flange, [.025 + .42 + .09, 0, .4 + .455 + .025], atol=1e-6))
    checks["no_self_contact_at_home"] = d.ncon == 0
    report["model"] = {"arm_mass_kg": float(arm_mass), "tool_and_adapter_mass_kg":
                       float(sum(m.body_mass[m.body(name).id] for name in TOOL)), "home_flange_m": flange.tolist()}


def controller_checks(sim, checks):
    limits = arm_manifest()["joints"]
    rsi = KukaRSI(sim.model, limits)
    q = np.array(arm_manifest()["home_rad"])
    rsi.start(q)
    rsi.receive(q + 1e-6)  # within every axis acceleration limit from rest
    checks["rsi_applies_command_next_cycle"] = bool(np.array_equal(rsi.setpoint, q) and np.allclose(rsi.cycle(q), q + 1e-6, atol=0, rtol=0) and rsi.stop_reason is None)
    checks["rsi_missed_packet_holds"] = bool(np.allclose(rsi.cycle(q + 1e-6), q + 1e-6, atol=0, rtol=0) and not rsi.velocity.any())
    for name, command in [("velocity_limit", q + .001 + np.r_[.1, 0, 0, 0, 0, 0]),
                          ("software_limit", np.r_[3.2, q[1:]])]:
        rsi.start(q + .001)
        rsi.receive(command)
        held = rsi.cycle(q + .001)
        checks[f"rsi_stops_on_{name}"] = rsi.stop_reason is not None and rsi.stop_reason["reason"] == name \
            and np.allclose(held, q + .001)


def streaming_checks(sim, checks, report):
    """Random full-scale actions in free space above the table: never trip monitoring."""
    worst, stops, steps = 0., [], 0
    for episode in range(5):
        sim.reset(episode)
        rng = np.random.default_rng(episode)
        for _ in range(100):
            action = rng.uniform(-1, 1, 7)
            action[3:6] *= .2  # keep the pad roughly down so the tool stays off the table
            if sim.position[2] < .15:
                action[2] = abs(action[2])
            sim.apply_policy_action(action)
            steps += 1
            worst = max(worst, float(np.abs(sim.joint_positions - sim.rsi.setpoint).max()))
            if sim.rsi.stop_reason:
                stops.append(sim.rsi.stop_reason)
                break
    checks["free_space_streaming_never_stops"] = not stops
    report["free_space_streaming"] = {"policy_steps": steps, "stops": stops,
                                      "max_following_error_deg": float(np.degrees(worst))}


def pickup_checks(sim, out, checks, report):
    m, d = sim.model, sim.data
    sim.reset(44)
    for _ in range(10):
        sim.apply_policy_action([0.] * 6 + [1.])
    jaw = d.qpos[m.joint("jaw_left_joint").qposadr[0]]
    checks["positive_command_vacuum_on_and_jaws_closed"] = bool(sim.suction and jaw > sim.jaw_high - 5e-4)
    for _ in range(10):
        sim.apply_policy_action([0.] * 7)
    jaw = d.qpos[m.joint("jaw_left_joint").qposadr[0]]
    checks["zero_command_vacuum_off_and_jaws_open"] = bool(not sim.suction and jaw < sim.jaw_low + 5e-4)

    contacts = set()
    robot = {m.body(name).id for name in ARM[1:] + TOOL}

    def move(target, steps, on):
        start = sim.position.copy()
        for fraction in np.linspace(0, 1, steps):
            desired = start + fraction * (np.asarray(target) - start)
            sim.apply_policy_action([*np.clip((desired - sim.position) / .05, -1, 1), 0, 0, 0, 1 if on else -1])

    def pickup(offset=(0., 0., 0.)):
        sim.physics_observer = None
        sim.reset(44)
        card = d.xpos[sim.card] + d.xmat[sim.card].reshape(3, 3) @ np.array(offset)  # scripted only
        diagnostics = EpisodeDiagnostics(sim, out)

        def observe(s):
            diagnostics.physics_step(s)
            for c in d.contact[:d.ncon]:
                bodies = {int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])}
                if 0 in bodies and bodies & robot and c.geom1 != sim.cup_geom and c.geom2 != sim.cup_geom:
                    contacts.add(m.body((bodies - {0}).pop()).name)
        sim.physics_observer = observe
        move([card[0], card[1], .06], 40, False)
        move([card[0], card[1], -.001], 40, True)
        move([card[0], card[1], -.001], 20, True)
        return card, bool(d.eq_active[sim.eq]), diagnostics

    card, sealed, diagnostics = pickup()
    checks["aligned_contact_seals"] = sealed
    move([card[0], card[1], .12], 40, True)
    render(sim, out / "kr6_lift.png", [card[0], card[1] + .05, .15], .75, 200, -15)
    Image.fromarray(sim.render("wrist", 320, 320)).save(out / "kr6_wrist_camera.png")
    for _ in range(50):
        sim.apply_policy_action([0.] * 6 + [1.])
    checks["scripted_lift_passes_2s_hold"] = diagnostics.maximum_hold >= 2. - 1e-8
    report["scripted_pickup"] = {"maximum_continuous_valid_hold_s": diagnostics.maximum_hold,
                                 "maximum_card_clearance_m": diagnostics.maximum_clearance,
                                 "events": list(sim.events), "rsi_stop": sim.rsi.stop_reason}
    checks["pickup_without_controller_stop"] = sim.rsi.stop_reason is None
    sim.apply_policy_action([0.] * 7)
    checks["open_command_releases"] = not bool(d.eq_active[sim.eq])
    _, sealed_on_edge, _ = pickup(offset=(.029, 0., 0.))
    checks["edge_overhang_rejected"] = not sealed_on_edge
    checks["no_arm_or_tool_table_contact"] = not contacts
    report["arm_or_tool_table_contacts"] = sorted(contacts)

    # Driving the tool into the table must trip the following-error (collision) stop.
    sim.physics_observer = None
    sim.reset(44)
    sim.streamer.target = sim.ik(RESET_POSITION * [1, 1, 0] + [0, 0, -.03], sim.rotation)
    sim.step_physics(1000)
    checks["collision_triggers_following_error_stop"] = bool(sim.rsi.stop_reason and
                                                             sim.rsi.stop_reason["reason"] == "following_error")


def render(sim, path, lookat, distance, azimuth, elevation):
    with mujoco.Renderer(sim.model, 600, 800) as renderer:
        camera = mujoco.MjvCamera()
        camera.lookat[:], camera.distance, camera.azimuth, camera.elevation = lookat, distance, azimuth, elevation
        renderer.update_scene(sim.data, camera)
        Image.fromarray(renderer.render()).save(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/kr6_check"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    checks = {}
    report = {"controller": "scripted mechanics validation using evaluator card pose",
              "learned_policy_result": False, "checks": checks}
    sim = KR6CardSim(seed=44)
    try:
        model_checks(sim, checks, report)
        reset_q = sim.joint_positions
        checks["reset_pad_down_at_target"] = bool(np.allclose(sim.position, RESET_POSITION, atol=1e-3)
                                                  and np.allclose(sim.rotation[:, 2], [0, 0, -1], atol=1e-3))
        checks["reset_wrist_far_from_singularity"] = bool(abs(np.degrees(reset_q[4])) > 30)
        render(sim, args.output_dir / "kr6_reset.png", [.25, 0, .3], 1.7, 150, -20)
        controller_checks(sim, checks)
        streaming_checks(sim, checks, report)
        pickup_checks(sim, args.output_dir, checks, report)
    finally:
        sim.close()
        (args.output_dir / "results.json").write_text(json.dumps(report, indent=2, default=float))
    print(json.dumps({"checks": len(checks), "failed": [k for k, v in checks.items() if not v]}, indent=2))
    if not all(checks.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
