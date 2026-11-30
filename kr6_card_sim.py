"""KUKA KR 6 R900-2 with the hybrid jaw + vacuum tool, in the original card scene.

The arm is modelled on how the real robot is commanded externally. A KR C5 micro
or KR C4 compact runs KSS with the RobotSensorInterface (RSI). The client
streams absolute joint positions every 4 ms; the controller applies each setpoint
in the next cycle, monitors software limits and stops the robot on a violation.
There is no user torque control. Here:

- KukaRSI: controller side. 4 ms cycle, one-cycle transport delay, soft-limit,
  velocity, acceleration and following-error monitoring, stop-and-hold on violation.
- JointStreamer: client side. Online trajectory generation towards the latest
  IK target, within KUKA's joint velocity/acceleration limits (as the ROS 2
  driver's controllers must).
- Drives: position feedback with velocity and gravity feedforward, torque-limited
  (assets/kr6_r900_2, from KUKA's official description).

Policy actions keep the 7-value interface: Cartesian TCP deltas plus one tool
command (positive = jaws close and vacuum on). Card ground truth is used only for
reset, the suction mechanism and evaluation.
"""
from copy import deepcopy
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from card_sim import CardSim
from end_effector import build_gripper, manifest as end_effector_manifest

ROOT = Path(__file__).resolve().parent
ARM = ROOT / "assets/kr6_r900_2"
RSI_CYCLE_S = 0.004
CONTROL_PERIOD_S = 0.05  # policy rate, 20 Hz
# Tool roll on the flange (adapter top pattern). It only offsets A6 (+-350 deg range).
TOOL_ROLL_DEG = 0.
BASE_POSITION = [0., 0., 0.]  # robot base on the table top, as the UR7e/Panda scenes
# Reset: TCP 0.45 m in front of the base, pad facing down, tool axis pointing to the
# robot's left (+y). Across the card region this keeps link_4 >= 16 mm above the
# table at pickup, every joint >= 19.7 deg from its limits and |A5| >= 87 deg
# (far from the wrist singularity). Pointing the tool axis away from the base
# folds A3 against its limit and cannot reach the whole region.
RESET_POSITION = np.array([.45, 0., .23])
RESET_ROTATION = np.column_stack([[0., 1., 0.], [1., 0., 0.], [0., 0., -1.]])
WORKSPACE = (np.array([.25, -.25, .0002]), np.array([.65, .25, .60]))


def arm_manifest():
    return json.loads((ARM / "kr6_r900_2.json").read_text())


def build_model(tool_roll_deg=TOOL_ROLL_DEG):
    """Original table/card/cameras + KR 6 R900-2 + KR adapter plate + hybrid tool."""
    original = ET.parse(ROOT / "assets/scene.xml").getroot()
    root = ET.Element("mujoco", model="KUKA KR 6 R900-2 card manipulation")
    ET.SubElement(root, "compiler", angle="radian", autolimits="true")
    for tag in ["option", "visual"]:
        root.append(deepcopy(original.find(tag)))
    default = ET.SubElement(root, "default")
    default.append(deepcopy(original.find("default/geom")))
    asset = ET.SubElement(root, "asset")
    for item in original.find("asset"):
        if item.tag in ("texture", "material"):
            item = deepcopy(item)
            if item.get("file"):
                item.set("file", str(ROOT / "assets" / item.get("file")))
            asset.append(item)
    world = ET.SubElement(root, "worldbody")
    profile = json.loads((ROOT / "assets/policy_profiles.json").read_text())["libero"]
    for item in original.find("worldbody"):
        if item.tag == "body" and item.get("name") != "card":
            continue  # the original UR7e
        item = deepcopy(item)
        if item.tag == "camera" and item.get("name") == "external":
            item.attrib.clear()  # same external view as the Panda card scene
            item.attrib.update(name="agentview", pos=" ".join(map(str, profile["external_camera_position_m"])),
                               quat=" ".join(map(str, profile["external_camera_quaternion_wxyz"])),
                               fovy=str(profile["external_camera_fovy_degrees"]))
        world.append(item)
    spec = mujoco.MjSpec.from_string(ET.tostring(root, encoding="unicode"))

    robot = mujoco.MjSpec.from_file(str(ARM / "kr6_r900_2.xml"))
    for mesh in robot.meshes:
        mesh.file = str(ARM / "meshes" / mesh.file)
    spec.worldbody.add_frame(pos=BASE_POSITION).attach_body(robot.body("base_link"), "", "")
    tool0 = spec.site("tool0")
    adapter_data = json.loads((ROOT / "assets/end_effector/kr6_adapter.json").read_text())
    spec.add_mesh(name="kr6_adapter", file=str(ROOT / "assets/end_effector" / adapter_data["mesh"]))
    adapter = spec.body("link_6").add_body(name="kr6_adapter", pos=tool0.pos, quat=tool0.quat, gravcomp=1)
    adapter.add_geom(name="kr6_adapter_visual", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="kr6_adapter",
                     group=1, contype=0, conaffinity=0, mass=0, rgba=[.75, .76, .78, 1])
    radius, thickness = adapter_data["diameter_m"] / 2, adapter_data["thickness_m"]
    adapter.add_geom(name="kr6_adapter_collision", type=mujoco.mjtGeom.mjGEOM_CYLINDER, group=3, mass=0,
                     size=[radius, thickness / 2, 0], pos=[0, 0, thickness / 2])
    adapter.mass = adapter_data["mass_kg"]
    adapter.ipos = adapter_data["com_m"]
    adapter.fullinertia = adapter_data["fullinertia"]
    adapter.explicitinertial = True
    roll = Rotation.from_euler("z", tool_roll_deg, degrees=True).as_quat()
    mount = adapter.add_frame(pos=[0, 0, thickness], quat=[roll[3], *roll[:3]])
    tool = mujoco.MjSpec.from_file(str(build_gripper(ROOT / "runs/kr6_assets/gripper.xml")))
    mount.attach_body(tool.body("right_gripper"), "", "")
    for body in ["right_gripper", "jaw_left", "jaw_right", "eef"]:
        spec.body(body).gravcomp = 1  # the arm's model-based feedforward includes the tool load
    # Wrist camera (assumed bracket): beside the pad, looking along the pad normal
    # and slightly under it, image up towards the fingertips. Tool frame, then rolled.
    forward = np.array([-.35, 1., 0.]) / np.linalg.norm([-.35, 1., 0.])
    up = np.array([0., 0., 1.])
    z_axis = -forward
    y_axis = up - up @ z_axis * z_axis
    y_axis /= np.linalg.norm(y_axis)
    camera = Rotation.from_euler("z", tool_roll_deg, degrees=True) * \
        Rotation.from_matrix(np.column_stack([np.cross(y_axis, z_axis), y_axis, z_axis]))
    camera_quat = camera.as_quat()
    adapter.add_camera(name="wrist", fovy=75, quat=[camera_quat[3], *camera_quat[:3]],
                       pos=Rotation.from_euler("z", tool_roll_deg, degrees=True).apply([.035, .055, thickness + .04]))
    weld = original.find("equality/weld[@name='suction_weld']").attrib
    data = np.zeros(11)
    data[6], data[10] = 1., float(weld["torquescale"])  # identity relpose (set on attach), torque scale
    spec.add_equality(name="suction_weld", type=mujoco.mjtEq.mjEQ_WELD, name1="eef", name2="card",
                      objtype=mujoco.mjtObj.mjOBJ_BODY, active=False, data=data,
                      solref=[float(v) for v in weld["solref"].split()],
                      solimp=[float(v) for v in weld["solimp"].split()][:3] + [.5, 2])
    return spec.compile()


class KukaRSI:
    """Controller side: KSS + RSI absolute joint streaming (4 ms, AxisCorr #ABSOLUTE).

    A command received in one cycle is applied in the next. Setpoints outside the
    software limits, or implying more than the axis velocity/acceleration
    limits, stop the robot: it holds the last valid setpoint and reports why,
    as the controller would. A following error above `following_error_rad`
    (e.g. after a collision) also stops it, standing in for KSS's
    following-error/collision monitoring.
    """
    def __init__(self, model, limits, tolerance=1.05, following_error_rad=np.radians(5)):
        self.lower = np.array([j["lower_rad"] for j in limits])
        self.upper = np.array([j["upper_rad"] for j in limits])
        self.vmax = np.array([j["max_velocity_rad_s"] for j in limits])
        self.amax = np.array([j["max_acceleration_rad_s2"] for j in limits])
        self.tolerance = tolerance
        self.following_error_rad = following_error_rad
        self.substeps = round(RSI_CYCLE_S / model.opt.timestep)
        if abs(self.substeps * model.opt.timestep - RSI_CYCLE_S) > 1e-12:
            raise ValueError("Physics timestep must divide the 4 ms RSI cycle")

    def start(self, q):
        self.setpoint = np.array(q, dtype=float)
        self.velocity = np.zeros(6)
        self.received = None
        self.stop_reason = None
        self.cycles = 0

    def receive(self, q):
        self.received = np.array(q, dtype=float)

    def cycle(self, measured):
        """One 4 ms interpolation cycle; returns the joint setpoint for the drives."""
        self.cycles += 1
        command, self.received = self.received, None
        if self.stop_reason is None and (np.abs(measured - self.setpoint) > self.following_error_rad).any():
            self.stop_reason = {"reason": "following_error", "cycle": self.cycles,
                                "axes": (np.flatnonzero(np.abs(measured - self.setpoint) > self.following_error_rad) + 1).tolist()}
        if self.stop_reason is not None or command is None:
            self.velocity[:] = 0  # missed packet (HOLDON) or stopped: hold position
            return self.setpoint
        velocity = (command - self.setpoint) / RSI_CYCLE_S
        acceleration = (velocity - self.velocity) / RSI_CYCLE_S
        checks = [("software_limit", (command < self.lower) | (command > self.upper)),
                  ("velocity_limit", np.abs(velocity) > self.vmax * self.tolerance),
                  ("acceleration_limit", np.abs(acceleration) > self.amax * self.tolerance + 1e-6)]
        for reason, violated in checks:
            if violated.any():
                self.stop_reason = {"reason": reason, "axes": (np.flatnonzero(violated) + 1).tolist(),
                                    "cycle": self.cycles}
                self.velocity[:] = 0
                return self.setpoint
        self.setpoint, self.velocity = command, velocity
        return self.setpoint


class JointStreamer:
    """Client side: per-axis online trajectory generation within KUKA limits.

    Plans inside the software limits by `margin`, so discrete braking overshoot
    (< amax * cycle^2) never reaches them.
    """
    def __init__(self, limits, override=1., margin=np.radians(.5)):
        self.vmax = np.array([j["max_velocity_rad_s"] for j in limits]) * override
        self.amax = np.array([j["max_acceleration_rad_s2"] for j in limits]) * override
        self.lower = np.array([j["lower_rad"] for j in limits]) + margin
        self.upper = np.array([j["upper_rad"] for j in limits]) - margin

    def start(self, q):
        self.position = np.array(q, dtype=float)
        self.velocity = np.zeros(6)
        self.target = self.position.copy()

    def next(self):
        error = np.clip(self.target, self.lower, self.upper) - self.position
        # Fastest approach that can still stop at the target in whole 4 ms cycles
        # (discrete braking curve), then the acceleration bound. If the target
        # jumps behind a moving axis, it overshoots and returns rather than
        # exceeding the deceleration limit.
        step = self.amax * RSI_CYCLE_S

        def braking(distance):
            return step * (np.sqrt(.25 + 2 * np.maximum(distance, 0.) / (step * RSI_CYCLE_S)) - .5)
        desired = np.sign(error) * np.minimum(self.vmax, braking(np.abs(error)))
        velocity = np.clip(desired, self.velocity - step, self.velocity + step)
        # Brake before the (margin-reduced) software limits; KSS would stop the robot.
        velocity = np.clip(velocity, -braking(self.position - self.lower), braking(self.upper - self.position))
        exact = error / RSI_CYCLE_S
        arrive = (np.abs(velocity) >= np.abs(exact)) & (np.abs(exact - self.velocity) <= step)
        velocity[arrive] = exact[arrive]
        self.velocity = velocity
        self.position = self.position + velocity * RSI_CYCLE_S
        return self.position.copy()


class KR6CardSim:
    """Card pickup scene; the suction rules are the original CardSim implementation."""
    set_suction = CardSim.set_suction
    _release = CardSim._release
    attachment_eligibility = CardSim.attachment_eligibility
    update_suction = CardSim.update_suction

    def __init__(self, seed=0, override=1.):
        self.model = build_model()
        self.data = mujoco.MjData(self.model)
        limits = arm_manifest()["joints"]
        self.arm_joints = [self.model.joint(j["name"]).id for j in limits]
        self.qpos_index = self.model.jnt_qposadr[self.arm_joints]
        self.dof_index = self.model.jnt_dofadr[self.arm_joints]
        self.arm_actuators = [self.model.actuator(f"{j['name']}_servo").id for j in limits]
        self.arm_velocity_actuators = [self.model.actuator(f"{j['name']}_velocity").id for j in limits]
        self.jaw_actuator = self.model.actuator("jaw_servo").id
        self.tcp = self.model.site("grip_site").id
        self.cup = self.model.body("eef").id
        self.cup_geom = self.model.geom("cup_contact").id
        self.card = self.model.body("card").id
        self.card_geom = self.model.geom("card_geom").id
        self.table_geom = self.model.geom("table").id
        self.eq = self.model.equality("suction_weld").id
        self.card_qpos = self.model.jnt_qposadr[self.model.joint("card_free").id]
        self.suction_config = json.loads((ROOT / "assets/runtime_config.json").read_text())["suction"]
        self.suction_config["cup_radius_m"] = float(self.model.geom_size[self.cup_geom][0])
        self.rsi = KukaRSI(self.model, limits)
        self.streamer = JointStreamer(limits, override)
        self.jaw_low, self.jaw_high = end_effector_manifest()["jaws"]["travel_per_jaw_m"]
        self.physics_observer = None
        self._renderers = {}
        self.reset(seed)

    @property
    def position(self):
        return self.data.site_xpos[self.tcp].copy()

    @property
    def rotation(self):
        return self.data.site_xmat[self.tcp].reshape(3, 3).copy()

    @property
    def joint_positions(self):
        return self.data.qpos[self.qpos_index].copy()

    def reset(self, seed=0):
        rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.model, self.data)
        yaw = rng.uniform(-np.pi, np.pi)
        self.data.qpos[self.card_qpos:self.card_qpos + 7] = [rng.uniform(.40, .52), rng.uniform(-.10, .10), .00025,
                                                             np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.data.qpos[self.qpos_index] = arm_manifest()["home_rad"]
        mujoco.mj_forward(self.model, self.data)
        q = self.ik(RESET_POSITION, RESET_ROTATION, iterations=300)
        self.data.qpos[self.qpos_index] = q
        self.data.qvel[:] = 0
        self.data.eq_active[self.eq] = False
        self.suction, self.suction_state, self.dwell = False, "off", 0.
        self.events, self.interventions = [], []
        self.tool_command = 0.  # normalized jaw target, as robosuite grippers
        self.tool_closed = False
        self.physics_steps = 0
        self.data.ctrl[self.arm_actuators] = q
        mujoco.mj_forward(self.model, self.data)
        self.rsi.start(q)
        self.streamer.start(q)
        self.step_physics(100)

    def ik(self, pos, rot, iterations=60, seed=None):
        """Damped least squares on the TCP site, within joint ranges (client side)."""
        scratch = mujoco.MjData(self.model)
        scratch.qpos[:] = self.data.qpos
        if seed is not None:
            scratch.qpos[self.qpos_index] = seed
        lower, upper = self.streamer.lower, self.streamer.upper
        jp, jr = np.zeros((3, self.model.nv)), np.zeros((3, self.model.nv))
        for _ in range(iterations):
            mujoco.mj_kinematics(self.model, scratch)
            mujoco.mj_comPos(self.model, scratch)
            current = scratch.site_xmat[self.tcp].reshape(3, 3)
            error = np.r_[np.asarray(pos) - scratch.site_xpos[self.tcp],
                          Rotation.from_matrix(rot @ current.T).as_rotvec()]
            if np.linalg.norm(error) < 1e-6:
                break
            mujoco.mj_jacSite(self.model, scratch, jp, jr, self.tcp)
            jac = np.vstack([jp[:, self.dof_index], jr[:, self.dof_index]])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * 1e-4, error)
            scratch.qpos[self.qpos_index] = np.clip(scratch.qpos[self.qpos_index] + np.clip(delta, -.2, .2), lower, upper)
        self.ik_error = float(np.linalg.norm(error))
        return scratch.qpos[self.qpos_index].copy()

    def set_tool(self, command):
        """One command for both: positive closes the jaws and turns the vacuum on."""
        self.tool_closed = bool(command > 0)
        self.set_suction(self.tool_closed)

    def step_physics(self, count=1):
        for _ in range(count):
            phase = self.physics_steps % self.rsi.substeps
            if phase == 0:
                self.cycle_start = self.rsi.setpoint.copy()
                self.rsi.cycle(self.joint_positions)
                self.rsi.receive(self.streamer.next())  # applied next cycle
            # Drives interpolate between 4 ms setpoints, with velocity feedforward.
            fraction = (phase + 1) / self.rsi.substeps
            self.data.ctrl[self.arm_actuators] = self.cycle_start + fraction * (self.rsi.setpoint - self.cycle_start)
            self.data.ctrl[self.arm_velocity_actuators] = self.rsi.velocity
            self.tool_command = np.clip(self.tool_command + (.01 if self.tool_closed else -.01), -1, 1)
            bias, weight = (self.jaw_high + self.jaw_low) / 2, (self.jaw_high - self.jaw_low) / 2
            self.data.ctrl[self.jaw_actuator] = bias + weight * self.tool_command
            mujoco.mj_step(self.model, self.data)
            self.physics_steps += 1
            self.update_suction()
            if self.physics_observer is not None:
                self.physics_observer(self)
            if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
                raise RuntimeError("Nonfinite simulation state")

    def apply_policy_action(self, action):
        """7 values: TCP translation/rotation deltas (x0.05 m, x0.5 rad) and the tool command."""
        action = np.asarray(action, dtype=float)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError(f"Invalid policy action: {action}")
        bounded = np.clip(action, -1., 1.)
        if not np.array_equal(bounded, action):
            self.interventions.append({"step": self.physics_steps, "kind": "action_clipped"})
        requested = self.position + bounded[:3] * .05
        pos = np.clip(requested, *WORKSPACE)
        if not np.array_equal(requested, pos):
            self.interventions.append({"step": self.physics_steps, "kind": "workspace"})
        rot = Rotation.from_rotvec(bounded[3:6] * .5).as_matrix() @ self.rotation
        self.streamer.target = self.ik(pos, rot, seed=self.streamer.target)
        self.set_tool(bounded[6])
        self.step_physics(round(CONTROL_PERIOD_S / self.model.opt.timestep))

    def render(self, camera="agentview", width=224, height=224):
        key = (width, height)
        if key not in self._renderers:
            self._renderers[key] = mujoco.Renderer(self.model, height, width)
        renderer = self._renderers[key]
        renderer.update_scene(self.data, camera=camera)
        return renderer.render().copy()

    def observation(self, prompt="Pick up the face-down card."):
        """Policy inputs in the pi0.5 LIBERO convention, as the Panda runner feeds them.

        Images: 224 px renders mirrored left-right. OpenPI rotates robosuite's raw
        (vertically flipped) render by 180 deg; for an upright render that is a
        horizontal mirror (measured: matches the Panda path's policy image).
        State: TCP position, axis-angle, jaw half-openings (8 values).
        """
        opening = self.data.geom_xpos[self.model.geom("right_pad_collision").id] - \
            self.data.geom_xpos[self.model.geom("left_pad_collision").id]
        half = max(float(np.linalg.norm(opening)) - .001, 0.) / 2
        state = np.r_[self.position, Rotation.from_matrix(self.rotation).as_rotvec(), half, -half]
        return {"observation/state": state.astype(np.float32),
                "observation/image": np.ascontiguousarray(self.render()[:, ::-1]),
                "observation/wrist_image": np.ascontiguousarray(self.render("wrist")[:, ::-1]), "prompt": prompt}

    def close(self):
        for renderer in self._renderers.values():
            renderer.close()
        self._renderers.clear()
