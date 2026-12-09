"""Generalization probes: evaluation conditions that differ from the training data in one way.

Each probe is run on the same scene seeds as the unchanged baseline (`none`), so the difference
in success is the effect of that one change. Probes that change the physical scene are also run
with the scripted expert, to show the changed scenes are still solvable.

  paraphrase     the instruction reworded; scene unchanged
  novel_color    the instructed pawn is repainted yellow and asked for as "yellow"
  distractor     a fourth, yellow pawn stands among the others; it is never the target
  pawn_outside   pawns start beside the board (+y), outside the band they were trained in
  card_outside   the card starts further out (-y) than the region it was trained in
  dim_light      the scene lit at about half brightness
  table_tint     a slate-grey table instead of the brown one
  camera_shift   the external camera moved 4 cm sideways and 3 cm up
  random_start   the tool starts in a random pose: pad down, jaws down, or in between
"""
from dataclasses import dataclass, field

import numpy as np

from board_env import PAWN_HALF_HEIGHT_M, PAWN_SEPARATION_M, PAWNS
from tasks import TASKS

YELLOW = (0.95, 0.80, 0.10, 1.0)
PARAPHRASES = {
    "pick_card": "lift the card off the table",
    "place_card": "move the card onto the white discard area",
    "pick_piece": "grab the {color} piece",
    "move_piece": "place the {color} piece on the {square} square",
}
CARD_TASKS, PAWN_TASKS = ("pick_card", "place_card"), ("pick_piece", "move_piece")
SEQUENCES = (("move_piece", "move_piece"), ("place_card", "move_piece"), ("move_piece", "place_card"))


def _originals(env):
    """Appearance values of the freshly built model; the model persists across resets."""
    if not hasattr(env, "probe_originals"):
        model = env.sim.model._model  # noqa: SLF001
        env.probe_originals = {"geom_rgba": model.geom_rgba.copy(), "light_diffuse": model.light_diffuse.copy(),
                               "headlight_diffuse": model.vis.headlight.diffuse.copy(),
                               "headlight_ambient": model.vis.headlight.ambient.copy(),
                               "cam_pos": model.cam_pos.copy()}
    return env.probe_originals


def restore_look(env):
    model, original = env.sim.model._model, _originals(env)  # noqa: SLF001
    model.geom_rgba[:] = original["geom_rgba"]
    model.light_diffuse[:] = original["light_diffuse"]
    model.vis.headlight.diffuse[:] = original["headlight_diffuse"]
    model.vis.headlight.ambient[:] = original["headlight_ambient"]
    model.cam_pos[:] = original["cam_pos"]


def _place_pawns(env, rng, colors, x_range, y_range, fixed=()):
    placed = [np.asarray(xy) for xy in fixed]
    for color in colors:
        for _ in range(1000):
            xy = np.array([rng.uniform(*x_range), rng.uniform(*y_range)])
            if all(np.linalg.norm(xy - other) >= PAWN_SEPARATION_M for other in placed):
                break
        else:
            raise RuntimeError("No room for the pawn")
        placed.append(xy)
        env.sim.data.set_joint_qpos(f"pawn_{color}_free", [*xy, PAWN_HALF_HEIGHT_M + .0002, 1, 0, 0, 0])
        env.sim.data.set_joint_qvel(f"pawn_{color}_free", np.zeros(6))


def _distractor(env, rng):
    from board_env import PAWN_REGION
    _place_pawns(env, rng, ["yellow"], PAWN_REGION["x"], PAWN_REGION["y"],
                 fixed=[env.pawn_position(color)[:2] for color in PAWNS])


def _pawn_outside(env, rng):
    _place_pawns(env, rng, list(PAWNS), (0.37, 0.61), (0.09, 0.125))


def _card_outside(env, rng):
    yaw = rng.uniform(-np.pi, np.pi)
    env.sim.data.set_joint_qpos("card_free", [rng.uniform(0.34, 0.42), rng.uniform(-0.30, -0.26), .00025,
                                              np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    env.sim.data.set_joint_qvel("card_free", np.zeros(6))


def _dim_light(env):
    model, original = env.sim.model._model, _originals(env)  # noqa: SLF001
    model.light_diffuse[:] = .5 * original["light_diffuse"]
    model.vis.headlight.diffuse[:] = .6 * original["headlight_diffuse"]
    model.vis.headlight.ambient[:] = .6 * original["headlight_ambient"]


def _table_tint(env):
    env.sim.model._model.geom_rgba[env.sim.model.geom_name2id("table")] = (0.30, 0.33, 0.38, 1.0)  # noqa: SLF001


def _camera_shift(env):
    model = env.sim.model._model  # noqa: SLF001
    camera = env.sim.model.camera_name2id("agentview")
    model.cam_pos[camera] = _originals(env)["cam_pos"][camera] + np.array([0., 0.04, 0.03])


def _paint_target_yellow(env, task):
    env.sim.model._model.geom_rgba[env.pawn_geom_ids[task.color]] = YELLOW  # noqa: SLF001
    return task.prompt.replace(task.color, "yellow")


@dataclass(frozen=True)
class Probe:
    name: str
    tasks: tuple = TASKS
    env_kwargs: dict = field(default_factory=dict)
    scene: object = None     # (env, rng): move objects, right after the reset
    look: object = None      # (env): change appearance
    retarget: object = None  # (env, task) -> instruction: change something that depends on the task
    reword: object = None    # (task) -> instruction
    physical: bool = False   # the expert must cope with it too, so it gets an expert reference run
    start: bool = False      # begin from a random tool pose (pad down, jaws down or in between)

    def prepare(self, env, seed):
        """Call after every reset, before the settle steps."""
        restore_look(env)
        if self.scene:
            self.scene(env, np.random.default_rng([seed, 104729]))
            env.sim.forward()
        if self.look:
            self.look(env)

    def instruction(self, env, task):
        """The instruction given to the policy; may also change the scene to match it."""
        if self.retarget:
            return self.retarget(env, task)
        return self.reword(task) if self.reword else task.prompt


PROBES = {probe.name: probe for probe in (
    Probe("none"),
    Probe("paraphrase", reword=lambda task: PARAPHRASES[task.name].format(color=task.color, square=task.square)),
    Probe("novel_color", tasks=PAWN_TASKS, retarget=_paint_target_yellow),
    Probe("distractor", env_kwargs={"extra_pawns": {"yellow": " ".join(map(str, YELLOW))}}, scene=_distractor, physical=True),
    Probe("pawn_outside", tasks=PAWN_TASKS, scene=_pawn_outside, physical=True),
    Probe("card_outside", tasks=CARD_TASKS, scene=_card_outside, physical=True),
    Probe("dim_light", look=_dim_light),
    Probe("table_tint", look=_table_tint),
    Probe("camera_shift", look=_camera_shift),
    Probe("random_start", start=True, physical=True),
)}
