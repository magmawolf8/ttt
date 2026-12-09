"""Chess-and-cards table for the hybrid tool: an 8x8 board, up to 32 pieces, two trays and a card row.

Layout (world frame, metres; the robot base is at the origin and faces +x; +y is its left):

- Board: 8x8 squares of 4 cm from x = 0.41 to 0.73, y = -0.16 to 0.16. Rank 1 is nearest the
  robot, file a on its left (+y), as for a player sitting where the robot is. Grasps were
  measured reliable from 0.42 to 0.72 m from the base, which fixes the square size.
- Trays: one row of eight cells beside each edge of the board (y = +-0.21), for pieces that
  are off the board.
- Card row: five places in front of the board (x = 0.33): the deck, slots 1 to 3 and the
  discard pile. Cards are handled with the pad down and the tool turned 90 degrees, so the
  wrist trails along the row instead of over the pieces.

Pieces are cylinders (22 mm across, 28 mm tall): the hue gives the type, light or dark gives
the side. Cards are coloured rectangles. Every seed gives a different scene: how many pieces
(2 to 32), which ones, where they stand, what is already on the trays, and where the cards are.

Object poses are available to scripted experts and evaluators through the accessors here and
are never observed by a policy.
"""
import colorsys
from copy import deepcopy
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

from hybrid_env import PandaHybridEnv, VacuumPad

CAMERAS = ("agentview", "gripper0_wrist_cam", "gripper0_pad_cam")
PITCH_M, BOARD_NEAR_X = 0.04, 0.41
FILES = "abcdefgh"
SQUARES = {f"{file}{rank}": np.array([BOARD_NEAR_X + PITCH_M * (rank - .5), PITCH_M * (3.5 - column)])
           for rank in range(1, 9) for column, file in enumerate(FILES)}
TRAY_Y = 0.21
TRAY = [np.array([BOARD_NEAR_X + PITCH_M * (row + .5), side * TRAY_Y]) for side in (1, -1) for row in range(8)]
CARD_ROW_X = 0.33
CARD_SITES = {"deck": np.array([CARD_ROW_X, .20]), "slot 1": np.array([CARD_ROW_X, .10]), "slot 2": np.array([CARD_ROW_X, 0.]),
              "slot 3": np.array([CARD_ROW_X, -.10]), "discard pile": np.array([CARD_ROW_X, -.20])}
SLOTS, PILES = ("slot 1", "slot 2", "slot 3"), ("deck", "discard pile")
SITE_RADIUS_M = 0.03          # a card belongs to the place whose centre is this close to its own

PIECE_RADIUS_M, PIECE_HALF_HEIGHT_M, PIECE_MASS_KG = 0.011, 0.014, 0.008
PIECE_CONTACT = {"solref": "0.004 1", "solimp": "0.99 0.999 0.001"}
CARD_CONTACT = {"solref": "0.004 1", "solimp": "0.99 0.999 0.0001", "priority": "1"}   # a loose pile must not sink into itself
# Cards are 1 mm thick, not a playing card's 0.3 mm: at the simulator's 2 ms step a thinner card
# pressed or dropped onto a pile can pass through the card below it.
CARD_HALF_SIZE_M, CARD_MASS_KG = np.array([.0315, .044, .0005]), 0.0018
CARD_THICKNESS_M = 2 * CARD_HALF_SIZE_M[2]
IMPRATIO = 10                 # firmer friction for the jaw grip; MuJoCo's default of 1 lets held objects creep
DECAL_HALF_THICKNESS_M = 0.00004
OFFSET_M = 0.004              # pieces start up to this far from the centre of their square

TYPES = {"pawn": 120, "rook": 0, "knight": 180, "bishop": 225, "queen": 300, "king": 50}   # hue in degrees
BACK_RANK = ("rook", "knight", "bishop", "queen", "king", "bishop", "knight", "rook")
HOME = {}
for _column, _file in enumerate(FILES):
    HOME[f"white_{BACK_RANK[_column]}_{_file}"] = f"{_file}1"
    HOME[f"white_pawn_{_file}"] = f"{_file}2"
    HOME[f"black_pawn_{_file}"] = f"{_file}7"
    HOME[f"black_{BACK_RANK[_column]}_{_file}"] = f"{_file}8"
PIECES = tuple(HOME)
CARDS = {"red": (.85, .10, .10), "blue": (.10, .25, .85), "green": (.10, .60, .20), "yellow": (.95, .80, .10),
         "purple": (.55, .15, .70), "orange": (.95, .45, .05)}
PARK_Z = -2.0                 # objects not in the scene wait below the floor, weightless and without contacts
# The external camera stays where it was for the 3x3 board, re-aimed and narrowed to frame the board,
# trays and card row: a square is 15-18 pixels wide in the 224-pixel image.
CAMERA = {"pos": (1.108613, 0., .710350), "target": (.545, 0., .0), "fovy": 35.}


def kind(piece):
    """'white_rook_a' -> 'white rook'."""
    return " ".join(piece.split("_")[:2])


def piece_rgba(piece):
    side, type_name = piece.split("_")[:2]
    hue = TYPES[type_name] / 360
    rgb = colorsys.hsv_to_rgb(hue, .40, 1.) if side == "white" else colorsys.hsv_to_rgb(hue, 1., .42)
    return " ".join(f"{value:.3f}" for value in rgb) + " 1"


def sample_scene(rng, pieces=None, cards=None, home=None, on_tray=None):
    """A scene for this rng: {piece: ("square", name, offset) | ("tray", cell)} and {card: (place, level, offset, yaw)}.

    `pieces` (2-32) is the crowding dial; `home` the chance that a piece stands on its
    starting square (0: scattered, 1: an opening-like position); `on_tray` how many are on
    the trays. Anything not given is drawn.
    """
    count = int(rng.integers(2, 33)) if pieces is None else int(pieces)
    home = rng.random() if home is None else home
    names = [str(name) for name in rng.permutation(PIECES)[:count]]
    on_tray = int(rng.integers(0, min(5, count - 1) + 1)) if on_tray is None else int(on_tray)
    layout, free = {}, set(SQUARES)
    for cell, name in zip(rng.permutation(len(TRAY))[:on_tray], names[:on_tray]):
        layout[name] = ("tray", int(cell), np.zeros(2))
    standing = names[on_tray:]
    at_home = [name for name in standing if rng.random() < home]
    for name in at_home:
        free.discard(HOME[name])
    for name in standing:
        if name in at_home:
            square = HOME[name]
        else:
            square = str(rng.choice(sorted(free)))
            free.discard(square)
        angle, distance = rng.uniform(-np.pi, np.pi), OFFSET_M * np.sqrt(rng.random())
        layout[name] = ("square", square, distance * np.array([np.cos(angle), np.sin(angle)]))
    count = int(rng.choice(7, p=[.06, .08, .14, .18, .18, .18, .18])) if cards is None else int(cards)
    in_play = [str(name) for name in rng.permutation(list(CARDS))[:count]]
    in_slots = int(rng.integers(0, min(3, count) + 1))
    card_layout, levels = {}, {"deck": 0, "discard pile": 0}
    for slot, name in zip(rng.permutation(SLOTS)[:in_slots], in_play[:in_slots]):
        card_layout[name] = (str(slot), 0, rng.uniform(-.005, .005, 2), rng.uniform(-.14, .14))
    for name in in_play[in_slots:]:
        pile = "deck" if rng.random() < .6 else "discard pile"
        card_layout[name] = (pile, levels[pile], rng.uniform(-.003, .003, 2), rng.uniform(-.06, .06))
        levels[pile] += 1
    return layout, card_layout


class MultiVacuum(VacuumPad):
    """The same suction rule as VacuumPad, applied to the topmost card the pad is touching."""

    def __init__(self, env):
        super().__init__(env)
        self.cards = {name: (env.card_ids[name], env.card_geom_ids[name]) for name in CARDS}
        self.geom_to_card = {geom: name for name, (_, geom) in self.cards.items()}
        self.held = None   # name of the card the weld points at

    def attachment_eligibility(self):
        contact = self.data.contact
        if not len(contact.dist):
            return False
        geoms = contact.geom
        mine = (geoms == self.pad_geom).any(axis=1) & (contact.dist < .00015)
        touching = [self.geom_to_card[geom] for geom in geoms[mine].ravel() if geom in self.geom_to_card]
        if not touching:
            self.held = None
            return False
        top = max(touching, key=lambda name: self.data.xpos[self.cards[name][0]][2])
        if top != self.held:
            self.dwell = 0.
            self.held = top
            self.card, self.card_geom = self.cards[top]
            self.model.eq_obj2id[self.eq] = self.card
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
        return bool(inside and aligned and slow and local[2] > 0)

    @property
    def attached_card(self):
        return self.held if self.attached else None


class ChessEnv(PandaHybridEnv):
    """`reset_to(seed)` gives the same scene for the same seed, independent of history."""

    def __init__(self, seed=0, camera_names=CAMERAS, **kwargs):
        self.scene_options = {}
        self.layout, self.card_layout = {}, {}
        super().__init__(seed=seed, camera_names=camera_names, **kwargs)

    def _load_model(self):
        super()._load_model()
        world = self.model.worldbody
        option = self.model.root.find("option")
        option.set("impratio", str(IMPRATIO))
        # Several contact points per convex pair: without this a piece standing on its flat end
        # has a single contact and rocks at about 10 mm/s instead of resting.
        ET.SubElement(option, "flag", multiccd="enable")
        world.find(".//geom[@name='table']").set("rgba", "0.30 0.24 0.18 1")
        ET.SubElement(self.model.asset, "material", name="matte", specular="0", shininess="0")   # no glare on the board

        def decal(name, center, half, rgba):
            ET.SubElement(world, "geom", name=name, type="box", group="1", contype="0", conaffinity="0", material="matte",
                          pos=f"{center[0]} {center[1]} {DECAL_HALF_THICKNESS_M}",
                          size=f"{half[0]} {half[1]} {DECAL_HALF_THICKNESS_M}", rgba=rgba)

        for name, center in SQUARES.items():
            dark = (FILES.index(name[0]) + int(name[1])) % 2 == 1   # a1 is dark
            decal(f"square_{name}", center, (PITCH_M / 2,) * 2, "0.36 0.36 0.36 1" if dark else "0.60 0.60 0.58 1")
        for side in (1, -1):
            decal(f"tray_{'left' if side > 0 else 'right'}", (BOARD_NEAR_X + 4 * PITCH_M, side * TRAY_Y), (4 * PITCH_M, PITCH_M / 2),
                  "0.16 0.20 0.26 1")
        for name, center in CARD_SITES.items():
            rgba = {"deck": "0.08 0.08 0.08 1", "discard pile": "0.95 0.95 0.95 1"}.get(name, "0.55 0.50 0.42 1")
            decal("site_" + name.replace(" ", "_"), center, (CARD_HALF_SIZE_M[0] + .005, CARD_HALF_SIZE_M[1] + .004), rgba)
        camera = world.find(".//camera[@name='agentview']")
        position, target = np.array(CAMERA["pos"]), np.array(CAMERA["target"])
        forward = (target - position) / np.linalg.norm(target - position)
        right = np.cross(forward, [0, 0, 1.])
        right /= np.linalg.norm(right)
        camera.attrib.pop("quat", None)
        camera.set("pos", " ".join(map(str, position)))
        camera.set("xyaxes", " ".join(map(str, [*right, *np.cross(right, forward)])))
        camera.set("fovy", str(CAMERA["fovy"]))
        card = world.find(".//body[@name='card']")
        card_geom = card.find("geom")
        radius, half, mass = PIECE_RADIUS_M, PIECE_HALF_HEIGHT_M, PIECE_MASS_KG
        lateral = mass * (3 * radius**2 + (2 * half)**2) / 12
        for index, name in enumerate(PIECES):
            body = ET.SubElement(world, "body", name=f"piece_{name}", pos=f"{.2 + .03 * index} 0.45 {half}", gravcomp="1")
            ET.SubElement(body, "freejoint", name=f"piece_{name}_free")
            # A light piece between force-limited jaws needs a stiffer contact than the scene default,
            # or the pads sink millimetres into it and squeeze it out. `priority` makes these
            # parameters apply to every contact the piece makes.
            ET.SubElement(body, "geom", name=f"piece_{name}_geom", type="cylinder", size=f"{radius} {half}",
                          rgba=piece_rgba(name), material="matte", group="1", condim="4", mass=str(mass), priority="1",
                          friction=card_geom.get("friction"), margin=card_geom.get("margin"), **PIECE_CONTACT)
            # robosuite infers inertia only from group 0 geoms.
            ET.SubElement(body, "inertial", pos="0 0 0", mass=str(mass),
                          diaginertia=f"{lateral} {lateral} {mass * radius**2 / 2}")
        # The base scene's one card becomes the first of six, each a plain colour.
        card.set("gravcomp", "1")
        card_geom.set("material", "matte")
        card_geom.set("size", " ".join(map(str, CARD_HALF_SIZE_M)))
        inertia = CARD_MASS_KG / 3 * (np.sum(CARD_HALF_SIZE_M**2) - CARD_HALF_SIZE_M**2)
        card.find("inertial").set("diaginertia", " ".join(map(str, inertia)))
        for key, value in CARD_CONTACT.items():
            card_geom.set(key, value)
        for index, (name, rgb) in enumerate(CARDS.items()):
            if index:
                clone = deepcopy(card)
                clone.set("name", f"card_{name}")
                clone.find("freejoint").set("name", f"card_{name}_free")
                clone.find("geom").set("name", f"card_{name}_geom")
                clone.set("pos", f"{.2 + .08 * index} -0.45 0.0002")
                world.append(clone)
        self._card_names = {name: ("card" if index == 0 else f"card_{name}") for index, name in enumerate(CARDS)}
        for name, rgb in CARDS.items():
            body = world.find(f".//body[@name='{self._card_names[name]}']")
            body.find("geom").set("rgba", " ".join(map(str, rgb)) + " 1")

    def _setup_references(self):
        super()._setup_references()
        model = self.sim.model
        self.piece_ids = {name: model.body_name2id(f"piece_{name}") for name in PIECES}
        self.piece_geom_ids = {name: model.geom_name2id(f"piece_{name}_geom") for name in PIECES}
        self.card_ids = {name: model.body_name2id(body) for name, body in self._card_names.items()}
        self.card_geom_ids = {name: model.geom_name2id(body + "_geom") for name, body in self._card_names.items()}
        self.card_joints = {name: body + "_free" for name, body in self._card_names.items()}
        gripper = self.robots[0].gripper
        self.jaw_site_id = model.site_name2id(gripper.correct_naming("jaw_site"))
        self.jaw_pad_geom_ids = [model.geom_name2id(gripper.correct_naming(f"{side}_pad_collision")) for side in ("left", "right")]
        self.tool_geom_ids = np.array([i for i in range(model.ngeom)
                                       if model.geom_id2name(i) and model.geom_id2name(i).startswith("gripper0_")])
        raw = model._model
        self._object_geoms = {**{name: self.piece_geom_ids[name] for name in PIECES},
                              **{f"card:{name}": self.card_geom_ids[name] for name in CARDS}}
        self._object_bodies = {**{name: self.piece_ids[name] for name in PIECES},
                               **{f"card:{name}": self.card_ids[name] for name in CARDS}}
        if not hasattr(self, "_contact_bits"):   # robosuite calls this on every reset; keep the compiled values
            self._contact_bits = {key: (int(raw.geom_contype[geom]), int(raw.geom_conaffinity[geom]))
                                  for key, geom in self._object_geoms.items()}

    def _place(self, key, joint, pose):
        """Put an object in the scene, or (pose None) park it below the floor."""
        raw = self.sim.model._model
        geom, body = self._object_geoms[key], self._object_bodies[key]
        if pose is None:
            index = list(self._object_geoms).index(key)
            pose = [.1 * (index % 8), .1 * (index // 8), PARK_Z, 1, 0, 0, 0]
            raw.geom_contype[geom] = raw.geom_conaffinity[geom] = 0
            raw.body_gravcomp[body] = 1
        else:
            raw.geom_contype[geom], raw.geom_conaffinity[geom] = self._contact_bits[key]
            raw.body_gravcomp[body] = 0
        self.sim.data.set_joint_qpos(joint, pose)
        self.sim.data.set_joint_qvel(joint, np.zeros(6))

    def _reset_internal(self):
        super()._reset_internal()
        self.layout, self.card_layout = sample_scene(self.rng, **self.scene_options)
        for name in PIECES:
            pose = None
            if name in self.layout:
                where, place, offset = self.layout[name]
                xy = (SQUARES[place] if where == "square" else TRAY[place]) + offset
                pose = [*xy, PIECE_HALF_HEIGHT_M + .0002, 1, 0, 0, 0]
            self._place(name, f"piece_{name}_free", pose)
        for name in CARDS:
            pose = None
            if name in self.card_layout:
                place, level, offset, yaw = self.card_layout[name]
                xy = CARD_SITES[place] + offset
                pose = [*xy, CARD_THICKNESS_M * (level + .5) + .0001, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
            self._place(f"card:{name}", self.card_joints[name], pose)
        self.sim.forward()
        self.vacuum = MultiVacuum(self)

    def reset_to(self, seed, **scene_options):
        """Scene for this seed. Options (see sample_scene) pin parts of it, e.g. pieces=32."""
        self.rng = np.random.default_rng(seed)
        self.scene_options = scene_options
        return self.reset()

    # Simulator state, for scripted experts and evaluators only. --------------------------------

    def pieces(self):
        """Names of the pieces in this scene."""
        return list(self.layout)

    def cards(self):
        return list(self.card_layout)

    def piece_position(self, name):
        return self.sim.data.body_xpos[self.piece_ids[name]].copy()

    def piece_tilt_degrees(self, name):
        return float(np.degrees(np.arccos(np.clip(self.sim.data.body_xmat[self.piece_ids[name]].reshape(3, 3)[2, 2], -1, 1))))

    def piece_clearance(self, name):
        """Height of the piece's lowest point above the table (m)."""
        rotation = self.sim.data.body_xmat[self.piece_ids[name]].reshape(3, 3)
        axis_z = abs(rotation[2, 2])
        return float(self.sim.data.body_xpos[self.piece_ids[name]][2] - PIECE_HALF_HEIGHT_M * axis_z
                     - PIECE_RADIUS_M * np.sqrt(max(0., 1 - axis_z**2)))

    def piece_upright(self, name):
        return self.piece_tilt_degrees(name) < 10 and self.piece_clearance(name) < .002

    def obstacles(self, exclude=None):
        """Centres (xy) of every piece in the scene except `exclude`."""
        return np.array([self.sim.data.body_xpos[self.piece_ids[name]][:2] for name in self.layout if name != exclude]).reshape(-1, 2)

    def jaw_position(self):
        """Point between the finger pads."""
        return self.sim.data.site_xpos[self.jaw_site_id].copy()

    def _touching(self, geom_id):
        """Geoms in contact with `geom_id`."""
        contact = self.sim.data._data.contact
        if not len(contact.dist):
            return np.zeros(0, dtype=int)
        geoms = contact.geom[contact.dist < 1e-4]
        return np.r_[geoms[geoms[:, 0] == geom_id, 1], geoms[geoms[:, 1] == geom_id, 0]]

    def piece_grasped(self, name):
        """Both finger pads touch the piece."""
        touching = self._touching(self.piece_geom_ids[name])
        return all(pad in touching for pad in self.jaw_pad_geom_ids)

    def tool_touches(self, geom_id):
        return bool(np.isin(self._touching(geom_id), self.tool_geom_ids).any())

    def tool_touches_piece(self, name):
        return self.tool_touches(self.piece_geom_ids[name])

    @staticmethod
    def square_of(xy, margin=0.):
        """Name of the square containing xy with `margin` to spare on every side, or None."""
        column, rank = (.16 - xy[1]) / PITCH_M, (xy[0] - BOARD_NEAR_X) / PITCH_M
        if not (0 <= column < 8 and 0 <= rank < 8):
            return None
        name = f"{FILES[int(column)]}{int(rank) + 1}"
        return name if np.all(np.abs(np.asarray(xy)[:2] - SQUARES[name]) <= PITCH_M / 2 - margin) else None

    @staticmethod
    def tray_cell_of(xy, margin=0.):
        for index, center in enumerate(TRAY):
            if np.all(np.abs(np.asarray(xy)[:2] - center) <= PITCH_M / 2 - margin):
                return index
        return None

    def board(self):
        """{square: piece} for every piece whose centre is on the board."""
        squares = {}
        for name in self.layout:
            square = self.square_of(self.piece_position(name)[:2])
            if square:
                squares[square] = name
        return squares

    def tray(self):
        """{cell index: piece} for every piece whose centre is on a tray."""
        cells = {}
        for name in self.layout:
            cell = self.tray_cell_of(self.piece_position(name)[:2])
            if cell is not None:
                cells[cell] = name
        return cells

    def card_position(self, name):
        return self.sim.data.body_xpos[self.card_ids[name]].copy()

    def card_tilt_degrees(self, name):
        return float(np.degrees(np.arccos(np.clip(abs(self.sim.data.body_xmat[self.card_ids[name]].reshape(3, 3)[2, 2]), 0, 1))))

    def card_yaw(self, name):
        rotation = self.sim.data.body_xmat[self.card_ids[name]].reshape(3, 3)
        return float(np.arctan2(rotation[1, 0], rotation[0, 0]))

    def card_place(self, name):
        """The place (deck, slot, discard pile) whose centre the card's centre is near, or None."""
        xy = self.card_position(name)[:2]
        for place, center in CARD_SITES.items():
            if np.linalg.norm(xy - center) <= SITE_RADIUS_M:
                return place
        return None

    def pile(self, place):
        """Cards lying at a place, bottom first."""
        cards = [name for name in self.card_layout if self.card_place(name) == place]
        return sorted(cards, key=lambda name: self.card_position(name)[2])

    def top_card(self, place):
        cards = self.pile(place)
        return cards[-1] if cards else None
