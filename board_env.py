"""Board-game table for the hybrid tool: a card, a discard zone, a 3x3 board and three pawns.

Layout (world frame, metres; the robot base is at the origin, the external camera looks back
at it from +x, so in that camera's image "top" is towards the robot and "left" is -y):

- Card lane (y < -0.15): the card starts here, anywhere in a 12 x 9 cm region, any yaw.
- Discard zone: a 12 cm white square centred at (0.40, +0.20).
- Board: 3x3 squares of 6 cm centred at (0.55, 0). Pawns start anywhere in the middle band
  (on the board or in the staging area between it and the robot).

The lanes exist because of the tool: with the pad down, the wrist trails the pad by 6-25 cm in
+x at 26 mm above the table, so nothing tall may stand behind a card. The pad-down pose is
reachable to x = 0.48 m and the jaws-down pose from x = 0.36 m outward; both were measured.

Every scene contains every object, so only the instruction selects the task. Object poses are
available to scripted experts and evaluators through the accessors here and are never observed.
"""
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from hybrid_env import CARD_HALF_SIZE_M, PandaHybridEnv

CAMERAS = ("agentview", "gripper0_wrist_cam", "gripper0_pad_cam")
SQUARE_M = 0.06
BOARD_CENTER = np.array([0.55, 0.0])
ROWS, COLUMNS = ("top", "middle", "bottom"), ("left", "center", "right")
SQUARES = {("center" if (row, column) == ("middle", "center") else f"{row} {column}"):
           BOARD_CENTER + SQUARE_M * np.array([i - 1, j - 1])
           for i, row in enumerate(ROWS) for j, column in enumerate(COLUMNS)}
DISCARD_CENTER = np.array([0.40, 0.20])
DISCARD_HALF_M = 0.06
CARD_REGION = {"x": (0.34, 0.46), "y": (-0.25, -0.16)}
PAWN_REGION = {"x": (0.37, 0.63), "y": (-0.08, 0.08)}
PAWN_SEPARATION_M = 0.06
PAWN_RADIUS_M, PAWN_HALF_HEIGHT_M, PAWN_MASS_KG = 0.011, 0.014, 0.008
PAWNS = {"red": "0.85 0.10 0.10 1", "blue": "0.10 0.25 0.85 1", "green": "0.10 0.60 0.20 1"}
PAWN_CONTACT = {"solref": "0.004 1", "solimp": "0.99 0.999 0.001"}
IMPRATIO = 10  # firmer friction for the jaw grip; MuJoCo's default of 1 lets held objects creep
DECAL_HALF_THICKNESS_M = 0.00004  # below the card's underside (0.1 mm), so decals never touch anything


class BoardEnv(PandaHybridEnv):
    """`reset_to(seed)` gives the same scene for the same seed, independent of history."""

    def __init__(self, seed=0, camera_names=CAMERAS, extra_pawns=None, **kwargs):
        # `extra_pawns` ({name: rgba}) adds pawns that are never a task's target (evaluation probes only).
        self.extra_pawns = dict(extra_pawns or {})
        super().__init__(seed=seed, camera_names=camera_names, **kwargs)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        option = self.model.root.find("option")
        option.set("impratio", str(IMPRATIO))
        # Several contact points per convex pair: without this a pawn standing on its flat end
        # has a single contact and rocks at about 10 mm/s instead of resting.
        ET.SubElement(option, "flag", multiccd="enable")

        def decal(name, center, half, rgba):
            ET.SubElement(world, "geom", name=name, type="box", group="1", contype="0", conaffinity="0",
                          pos=f"{center[0]} {center[1]} {DECAL_HALF_THICKNESS_M}",
                          size=f"{half} {half} {DECAL_HALF_THICKNESS_M}", rgba=rgba)

        decal("discard_zone", DISCARD_CENTER, DISCARD_HALF_M, "0.92 0.92 0.92 1")
        for index, (name, center) in enumerate(SQUARES.items()):
            decal("square_" + name.replace(" ", "_"), center, SQUARE_M / 2,
                  "0.80 0.70 0.50 1" if index % 2 == 0 else "0.20 0.14 0.10 1")
        card_geom = self.model.worldbody.find(".//geom[@name='card_geom']")
        radius, half, mass = PAWN_RADIUS_M, PAWN_HALF_HEIGHT_M, PAWN_MASS_KG
        lateral = mass * (3 * radius**2 + (2 * half)**2) / 12
        for index, (color, rgba) in enumerate({**PAWNS, **self.extra_pawns}.items()):
            body = ET.SubElement(world, "body", name=f"pawn_{color}", pos=f"0.5 {0.1 * index} {half}")
            ET.SubElement(body, "freejoint", name=f"pawn_{color}_free")
            # A light pawn between force-limited jaws needs a stiffer contact than the scene default,
            # or the pads sink millimetres into it and squeeze it out. `priority` makes these
            # parameters apply to every contact the pawn makes.
            ET.SubElement(body, "geom", name=f"pawn_{color}_geom", type="cylinder", size=f"{radius} {half}",
                          rgba=rgba, group="1", condim="4", mass=str(mass), priority="1",
                          friction=card_geom.get("friction"), margin=card_geom.get("margin"), **PAWN_CONTACT)
            # robosuite infers inertia only from group 0 geoms.
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass),
                          diaginertia=f"{lateral} {lateral} {mass * radius**2 / 2}")

    def _setup_references(self):
        super()._setup_references()
        self.pawn_ids = {color: self.sim.model.body_name2id(f"pawn_{color}") for color in PAWNS}
        self.extra_pawn_ids = {color: self.sim.model.body_name2id(f"pawn_{color}") for color in self.extra_pawns}
        self.pawn_geom_ids = {color: self.sim.model.geom_name2id(f"pawn_{color}_geom") for color in PAWNS}
        gripper = self.robots[0].gripper
        self.jaw_site_id = self.sim.model.site_name2id(gripper.correct_naming("jaw_site"))
        self.jaw_pad_geom_ids = [self.sim.model.geom_name2id(gripper.correct_naming(f"{side}_pad_collision"))
                                 for side in ("left", "right")]
        self.tool_geom_ids = {i for i in range(self.sim.model.ngeom)
                              if self.sim.model.geom_id2name(i) and self.sim.model.geom_id2name(i).startswith("gripper0_")}

    def _reset_internal(self):
        super()._reset_internal()  # also consumes the base card draw, keeping rng use fixed per reset
        rng = self.rng
        yaw = rng.uniform(-np.pi, np.pi)
        self.sim.data.set_joint_qpos("card_free", [rng.uniform(*CARD_REGION["x"]), rng.uniform(*CARD_REGION["y"]),
                                                   .00025, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
        placed = []
        for color in PAWNS:
            while True:
                xy = np.array([rng.uniform(*PAWN_REGION["x"]), rng.uniform(*PAWN_REGION["y"])])
                if all(np.linalg.norm(xy - other) >= PAWN_SEPARATION_M for other in placed):
                    break
            placed.append(xy)
            self.sim.data.set_joint_qpos(f"pawn_{color}_free", [*xy, PAWN_HALF_HEIGHT_M + .0002, 1, 0, 0, 0])
            self.sim.data.set_joint_qvel(f"pawn_{color}_free", np.zeros(6))
        self.sim.forward()

    def reset_to(self, seed):
        self.rng = np.random.default_rng(seed)
        return self.reset()

    # Simulator state, for scripted experts and evaluators only. --------------------------------

    def card_position(self):
        return self.sim.data.body_xpos[self.card_id].copy()

    def card_tilt_degrees(self):
        return float(np.degrees(np.arccos(np.clip(abs(self.sim.data.body_xmat[self.card_id].reshape(3, 3)[2, 2]), 0, 1))))

    def pawn_position(self, color):
        return self.sim.data.body_xpos[self.pawn_ids[color]].copy()

    def obstacle_positions(self, exclude=None):
        """Centres (xy) of every pawn on the table except `exclude`, including extra pawns."""
        ids = {**self.pawn_ids, **self.extra_pawn_ids}
        return [self.sim.data.body_xpos[body][:2].copy() for color, body in ids.items() if color != exclude]

    def pawn_clearance(self, color):
        """Height of the pawn's lowest point above the table (m)."""
        rotation = self.sim.data.body_xmat[self.pawn_ids[color]].reshape(3, 3)
        axis_z = abs(rotation[2, 2])
        return float(self.sim.data.body_xpos[self.pawn_ids[color]][2] - PAWN_HALF_HEIGHT_M * axis_z
                     - PAWN_RADIUS_M * np.sqrt(max(0., 1 - axis_z**2)))

    def pawn_tilt_degrees(self, color):
        return float(np.degrees(np.arccos(np.clip(self.sim.data.body_xmat[self.pawn_ids[color]].reshape(3, 3)[2, 2], -1, 1))))

    def _speed(self, body_id):
        velocity = np.zeros(6)
        mujoco.mj_objectVelocity(self.sim.model._model, self.sim.data._data, mujoco.mjtObj.mjOBJ_BODY, body_id, velocity, 0)
        return float(np.linalg.norm(velocity[3:]))

    def pawn_speed(self, color):
        return self._speed(self.pawn_ids[color])

    def card_speed(self):
        return self._speed(self.card_id)

    def jaw_position(self):
        """Point between the finger pads."""
        return self.sim.data.site_xpos[self.jaw_site_id].copy()

    def _contacts(self):
        data = self.sim.data._data
        return [(int(c.geom1), int(c.geom2)) for c in data.contact[:data.ncon] if c.dist < 1e-4]

    def pawn_grasped(self, color):
        """Both finger pads touch the pawn."""
        pawn, touching = self.pawn_geom_ids[color], set()
        for a, b in self._contacts():
            if pawn in (a, b):
                touching.add(b if a == pawn else a)
        return all(pad in touching for pad in self.jaw_pad_geom_ids)

    def tool_touches(self, geom_id):
        return any((a == geom_id and b in self.tool_geom_ids) or (b == geom_id and a in self.tool_geom_ids)
                   for a, b in self._contacts())

    def square_of(self, xy, margin=0.):
        """Name of the board square containing xy with `margin` to spare on every side, or None."""
        for name, center in SQUARES.items():
            if np.all(np.abs(np.asarray(xy)[:2] - center) <= SQUARE_M / 2 - margin):
                return name
        return None


assert CARD_REGION["x"][1] + np.hypot(*CARD_HALF_SIZE_M[:2]) < 0.52  # the card stays within pad-down reach
