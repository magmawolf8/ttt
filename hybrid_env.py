"""Franka Panda with the hybrid jaw + vacuum end effector on the card table.

A robosuite environment, ready for a policy or trainer to drive:

- Action (7 values in [-1, 1]): OSC_POSE end-effector delta [dx, dy, dz, rx, ry, rz]
  then one tool command. Positive closes the jaws and turns the vacuum on;
  zero or negative opens the jaws and turns it off.
- Observations: robot proprioception (including the two jaw joints), the external
  `agentview` camera and the tool's own `gripper0_wrist_cam` (jaws) and
  `gripper0_pad_cam` (vacuum pad) RGB cameras, and the vacuum state
  (`vacuum_on`, `vacuum_attached`). Card pose is deliberately not observed.
- Reward is 0 and success is never reported: define the task in `reward` and
  `_check_success`.

The vacuum pad attaches to the card through a finite-strength weld, created
only when the pad is in slow, aligned contact inside the card footprint for a
short dwell. It breaks above a force or constraint-error limit (`assets/suction.json`).
"""
from copy import deepcopy
import json
from pathlib import Path
import platform
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robosuite import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import EmptyArena
from robosuite.models.grippers import GRIPPER_MAPPING, GripperModel
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.observables import Observable, sensor

from end_effector import build_gripper, manifest

ROOT = Path(__file__).resolve().parent
CARD_HALF_SIZE_M = np.array([.0315, .044, .00015])


def configure_renderer():
    """On macOS, use MuJoCo's CGL context: robosuite 1.4.1 otherwise opens a hidden GLFW window."""
    if platform.system() != "Darwin":
        return
    from mujoco.cgl import GLContext
    from robosuite.utils import binding_utils

    class RobosuiteCGLContext(GLContext):
        def __init__(self, max_width, max_height, device_id=-1):
            super().__init__(max_width, max_height)

    binding_utils.GLContext = RobosuiteCGLContext


class HybridGripper(GripperModel):
    """Onshape R4 hybrid tool: rack-and-pinion jaws and a side-facing vacuum pad on one command.

    The jaws move at the native Panda gripper's normalized rate (about 0.4 s full travel).
    """
    def __init__(self, idn=0):
        # Bolt pattern rotated -90 deg from the Franka Hand orientation (robosuite's
        # standard gripper mount). With the pad down, this keeps link6/link7 26 mm
        # above the table at pickup; the hand orientation puts link7 into the table.
        path = build_gripper(ROOT / "runs/hybrid_gripper/gripper.xml", mount_quat="0.707107 0 0 -0.707107")
        super().__init__(str(path), idn=idn)

    @property
    def speed(self):
        return 0.01

    @property
    def dof(self):
        return 1

    @property
    def init_qpos(self):
        low, high = manifest()["jaws"]["travel_per_jaw_m"]
        return np.full(2, (low + high) / 2)  # matches the initial zero command

    @property
    def _important_geoms(self):
        return {"left_finger": ["left_finger_collision", "left_pad_collision"],
                "right_finger": ["right_finger_collision", "right_pad_collision"],
                "left_fingerpad": ["left_pad_collision"], "right_fingerpad": ["right_pad_collision"]}

    def format_action(self, action):
        if np.asarray(action).shape != (1,) or not np.isfinite(action).all():
            raise ValueError("Hybrid gripper expects one finite gripper command")
        step = self.speed if action[0] > 0 else -self.speed
        self.current_action = np.clip(self.current_action + step, -1., 1.)
        return self.current_action


GRIPPER_MAPPING["HybridR4"] = HybridGripper


class VacuumPad:
    """Conditional finite-strength suction weld between the pad (`eef`) and the card."""
    def __init__(self, env):
        self.model, self.data = env.sim.model._model, env.sim.data._data
        gripper = env.robots[0].gripper
        self.tcp = env.robots[0].eef_site_id
        self.pad = self.model.body(gripper.correct_naming("eef")).id
        self.pad_geom = self.model.geom(gripper.correct_naming("cup_contact")).id
        self.card, self.card_geom = env.card_id, env.card_geom_id
        self.eq = self.model.equality("suction_weld").id
        self.config = json.loads((ROOT / "assets/suction.json").read_text())
        self.config["pad_radius_m"] = float(self.model.geom_size[self.pad_geom][0])
        self.data.eq_active[self.eq] = False
        self.suction = False
        self.state = "off"
        self.dwell = 0.
        self.events = []

    @property
    def position(self):
        return self.data.site_xpos[self.tcp].copy()

    @property
    def rotation(self):
        return self.data.site_xmat[self.tcp].reshape(3, 3).copy()

    @property
    def attached(self):
        return bool(self.data.eq_active[self.eq])

    def set_suction(self, on):
        self.suction = bool(on)
        if not on:
            if self.attached:
                self._release("released")
            else:
                self.state = "off"
            self.dwell = 0.
        elif not self.attached:
            self.state = "attempting"

    def _release(self, reason):
        self.data.eq_active[self.eq] = False
        self.state = reason
        self.dwell = 0.
        self.events.append({"time": float(self.data.time), "event": reason})

    def attachment_eligibility(self):
        """Pad touching the card, inside its footprint, aligned and slow relative to it."""
        contact = any({int(c.geom1), int(c.geom2)} == {self.pad_geom, self.card_geom} and c.dist < .00015
                      for c in self.data.contact)
        card_rotation = self.data.xmat[self.card].reshape(3, 3)
        local = card_rotation.T @ (self.position - self.data.xpos[self.card])
        radius = self.config["pad_radius_m"]
        inside = abs(local[0]) < CARD_HALF_SIZE_M[0] - radius and abs(local[1]) < CARD_HALF_SIZE_M[1] - radius
        normal = -self.rotation[:, 2] @ card_rotation[:, 2]
        pad_velocity, card_velocity = np.zeros(6), np.zeros(6)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.pad, pad_velocity, 0)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, self.card, card_velocity, 0)
        slow = np.linalg.norm(pad_velocity[3:] - card_velocity[3:]) < self.config["relative_speed_limit_m_s"]
        aligned = normal > np.cos(np.deg2rad(self.config["normal_tolerance_degrees"]))
        return contact and inside and aligned and slow and local[2] > -.00015

    def update(self):
        """Called after every physics step."""
        if not self.suction:
            return
        if self.attached:
            rows = (self.data.efc_type == int(mujoco.mjtConstraint.mjCNSTR_EQUALITY)) & (self.data.efc_id == self.eq)
            wrench = self.data.efc_force[rows]
            force = np.linalg.norm(wrench[:3]) if len(wrench) else 0.
            relative = self.data.xmat[self.pad].reshape(3, 3).T @ (self.data.xpos[self.card] - self.data.xpos[self.pad])
            error = np.linalg.norm(relative - self.model.eq_data[self.eq, 3:6])
            if force > self.config["maximum_force_n"] or error > self.config["maximum_constraint_error_m"]:
                self._release("failed_holding_limit")
            return
        if not self.attachment_eligibility():
            self.dwell = 0.
            return
        self.dwell += self.model.opt.timestep
        if self.dwell >= self.config["contact_dwell_s"]:
            relative = self.data.xmat[self.pad].reshape(3, 3).T @ (self.data.xpos[self.card] - self.data.xpos[self.pad])
            inverse = self.data.xquat[self.pad].copy()
            inverse[1:] *= -1
            relative_quat = np.zeros(4)
            mujoco.mju_mulQuat(relative_quat, inverse, self.data.xquat[self.card])
            self.model.eq_data[self.eq, 3:6] = relative
            self.model.eq_data[self.eq, 6:10] = relative_quat
            self.data.eq_active[self.eq] = True
            self.state = "attached"
            self.events.append({"time": float(self.data.time), "event": "attached"})


class PandaHybridEnv(SingleArmEnv):
    """Panda + hybrid tool on the card table. `seed` seeds the card placement sequence.

    The pad faces sideways from the tool axis. With the pad down, reset puts the
    tool point at (0.45, 0, 0.23) m with the tool axis pointing back toward the
    base (-x); pointing it away from the base is outside the arm's reach.
    """
    reset_position = np.array([.45, 0., .23])
    reset_rotation = np.diag([-1., 1., -1.])  # tool-site orientation: pad normal (z) down

    def __init__(self, seed=42, camera_size=224, control_freq=20, horizon=1000,
                 camera_names=("agentview", "gripper0_wrist_cam", "gripper0_pad_cam")):
        self.rng = np.random.default_rng(seed)
        self.vacuum = None
        self.physics_observer = None  # optional callable(env), run after every physics step
        configure_renderer()
        super().__init__(robots="Panda", mount_types=None, gripper_types="HybridR4",
                         controller_configs=load_controller_config(default_controller="OSC_POSE"),
                         initialization_noise=None, has_renderer=False,
                         has_offscreen_renderer=True, use_camera_obs=True,
                         camera_names=list(camera_names),
                         camera_heights=camera_size, camera_widths=camera_size,
                         control_freq=control_freq, horizon=horizon, ignore_done=True, hard_reset=False)
        native_step = self.sim.step

        def step_with_vacuum():
            native_step()
            if self.vacuum is not None:
                self.vacuum.update()
            if self.physics_observer is not None:
                self.physics_observer(self)

        self.sim.step = step_with_vacuum

    def _load_model(self):
        super()._load_model()
        self.robots[0].robot_model.set_base_xpos(np.zeros(3))
        scene = ET.parse(ROOT / "assets/scene.xml").getroot()
        arena = EmptyArena()
        arena.worldbody.clear()
        arena.asset.clear()
        for item in scene.find("asset"):
            item = deepcopy(item)
            if item.get("file"):
                item.set("file", str(ROOT / "assets" / item.get("file")))
            arena.asset.append(item)
        defaults = scene.find("default/geom").attrib
        for item in scene.find("worldbody"):
            item = deepcopy(item)
            for geom in [item] if item.tag == "geom" else item.iter("geom"):
                for key, value in defaults.items():
                    geom.attrib.setdefault(key, value)
                geom.set("group", "1")  # robosuite displays group 1; collision is unchanged
            if item.get("name") == "card":
                # robosuite infers inertia only from group 0 geoms, so give the card's box inertia explicitly.
                geom = item.find("geom")
                half = np.fromstring(geom.get("size"), sep=" ")
                mass = float(geom.get("mass"))
                inertia = mass / 3 * (np.sum(half * half) - half * half)
                ET.SubElement(item, "inertial", pos="0 0 0", mass=str(mass), diaginertia=" ".join(map(str, inertia)))
            arena.worldbody.append(item)
        self.model = ManipulationTask(mujoco_arena=arena, mujoco_robots=[self.robots[0].robot_model])
        for tag in ["option", "visual"]:
            existing = self.model.root.find(tag)
            if existing is not None:
                self.model.root.remove(existing)
            self.model.root.append(deepcopy(scene.find(tag)))
        ET.SubElement(self.model.equality, "weld", name="suction_weld", active="false",
                      body1=self.robots[0].gripper.correct_naming("eef"), body2="card",
                      solref="0.006 1", solimp="0.95 0.99 0.001", torquescale="0.02")

    def _setup_references(self):
        super()._setup_references()
        self.card_id = self.sim.model.body_name2id("card")
        self.card_geom_id = self.sim.model.geom_name2id("card_geom")
        self.table_geom_id = self.sim.model.geom_name2id("table")

    def _setup_observables(self):
        observables = super()._setup_observables()

        @sensor(modality="vacuum")
        def vacuum_on(obs_cache):
            return np.array([float(self.vacuum is not None and self.vacuum.suction)])

        @sensor(modality="vacuum")
        def vacuum_attached(obs_cache):
            return np.array([float(self.vacuum is not None and self.vacuum.attached)])

        for function in [vacuum_on, vacuum_attached]:
            observables[function.__name__] = Observable(name=function.__name__, sensor=function,
                                                        sampling_rate=self.control_freq)
        return observables

    def _reset_internal(self):
        super()._reset_internal()
        yaw = self.rng.uniform(-np.pi, np.pi)
        self.sim.data.set_joint_qpos("card_free", [self.rng.uniform(.40, .52), self.rng.uniform(-.10, .10), .00025,
                                                   np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        self._reset_arm()
        self.vacuum = VacuumPad(self)

    def _reset_arm(self):
        """Damped least-squares IK to the fixed reset pose. No card pose enters it."""
        robot = self.robots[0]
        model, data = self.sim.model._model, self.sim.data._data
        qidx, vidx = robot._ref_joint_pos_indexes, robot._ref_joint_vel_indexes
        joint_ids = [self.sim.model.joint_name2id(name) for name in robot.robot_model.joints]
        jp = np.zeros((3, model.nv))
        jr = np.zeros_like(jp)
        for _ in range(250):
            mujoco.mj_forward(model, data)
            rotation = data.site_xmat[robot.eef_site_id].reshape(3, 3)
            error = np.r_[self.reset_position - data.site_xpos[robot.eef_site_id],
                          Rotation.from_matrix(self.reset_rotation @ rotation.T).as_rotvec()]
            if np.linalg.norm(error) < 1e-6:
                break
            mujoco.mj_jacSite(model, data, jp, jr, robot.eef_site_id)
            jac = np.vstack([jp[:, vidx], jr[:, vidx]])
            delta = jac.T @ np.linalg.solve(jac @ jac.T + np.eye(6) * .0001, error)
            data.qpos[qidx] = np.clip(data.qpos[qidx] + np.clip(delta, -.1, .1),
                                      model.jnt_range[joint_ids, 0], model.jnt_range[joint_ids, 1])
        if np.linalg.norm(error) >= 1e-4:
            raise RuntimeError(f"Panda reset IK failed: {error}")
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        robot.controller.update_initial_joints(data.qpos[qidx].copy())
        robot.controller.update(force=True)
        robot.controller.reset_goal()

    def _pre_action(self, action, policy_step=False):
        action = np.asarray(action)
        if action.shape != (7,) or not np.isfinite(action).all():
            raise ValueError("Expected finite [dx, dy, dz, rx, ry, rz, tool] action")
        self.vacuum.set_suction(action[6] > 0)
        super()._pre_action(action, policy_step)

    def card_clearance(self):
        """Height of the card's lowest point above the table top (m)."""
        rotation = self.sim.data.xmat[self.card_id].reshape(3, 3)
        return float(self.sim.data.xpos[self.card_id][2] - np.abs(rotation[2]) @ CARD_HALF_SIZE_M)

    def reward(self, action=None):
        return 0.0  # Define the task reward here.

    def _check_success(self):
        return False  # Define the task success criterion here.
