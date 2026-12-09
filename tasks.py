"""The four board-game tasks: instruction, time limit and a staged evaluator for each.

Evaluators read simulator state. They score an episode; nothing here is observed by a policy.
Stages latch in order, so a failed episode still reports how far it got.
"""
from dataclasses import asdict, dataclass

import numpy as np

from board_env import DISCARD_CENTER, PAWN_RADIUS_M, PAWNS, SQUARE_M, SQUARES

TASKS = ("pick_card", "place_card", "pick_piece", "move_piece")
LIFT_CLEARANCE_M = 0.05      # milestone criterion: lowest point at least 50 mm above the table
HOLD_S = 2.0                 # ... continuously for 2 s
PLACE_TOLERANCE_M = 0.02     # card centre to discard-zone centre
REST_S = 1.0                 # a placed object must stay put, released, this long
REST_TOLERANCE_M = 0.002     # ... within this distance of where it settled. (Displacement, not velocity:
                             # resting contacts of the 0.3 mm card show periodic velocity spikes of ~2 cm/s.)
DISTURBANCE_LIMIT_M = 0.02   # other pawns may not be pushed further than this
CARRY_CLEARANCE_M = 0.01     # "carried, not pushed"
SQUARE_CLEARANCE_M = 0.052   # a target square is free if no pawn centre is this close (Chebyshev)


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    time_limit_s: float
    color: str | None = None
    square: str | None = None

    def to_json(self):
        return asdict(self)


def make_task(name, color=None, square=None):
    if name == "pick_card":
        return Task(name, "pick up the card", 20.)
    if name == "place_card":
        return Task(name, "put the card on the discard zone", 30.)
    if name == "pick_piece":
        return Task(name, f"pick up the {color} pawn", 20., color)
    if name == "move_piece":
        return Task(name, f"move the {color} pawn to the {square} square", 30., color, square)
    raise ValueError(f"Unknown task: {name}")


def free_squares(env, color):
    """Squares with room for a pawn and the opening jaws, not already holding `color`."""
    centers = env.obstacle_positions()
    return [name for name, center in SQUARES.items()
            if all(np.max(np.abs(xy - center)) >= SQUARE_CLEARANCE_M for xy in centers)]


def sample_task(name, env, rng):
    """Choose the pawn and square for this scene. Call after reset."""
    if name in ("pick_card", "place_card"):
        return make_task(name)
    color = str(rng.choice(list(PAWNS)))
    if name == "pick_piece":
        return make_task(name, color)
    candidates = free_squares(env, color)
    if not candidates:
        return None  # no free square in this scene; the caller skips the seed
    return make_task(name, color, str(rng.choice(candidates)))


class Evaluator:
    """Call `step(env)` after every control step; `result()` gives the staged outcome."""

    def __init__(self, env, task):
        self.task, self.dt = task, env.control_timestep
        self.stages = {stage: False for stage in STAGES[task.name]}
        self.timer = self.best_timer = 0.
        self.steps = 0
        self.success_step = None
        self.initial_pawns = {color: env.pawn_position(color) for color in PAWNS}
        self.initial_card = env.card_position()
        self.max_other_displacement = 0.
        self.wrong_object = False
        self.max_clearance = 0.
        self.anchor = None
        self.final_square = self.final_error_m = None

    def _settled(self, position):
        """True while the object stays within REST_TOLERANCE_M of the point where it came to rest."""
        if self.anchor is None or np.linalg.norm(position - self.anchor) > REST_TOLERANCE_M:
            self.anchor = position.copy()
            return False
        return True

    def _run(self, condition, seconds):
        self.timer = self.timer + self.dt if condition else 0.
        self.best_timer = max(self.best_timer, self.timer)
        return self.timer >= seconds - 1e-9

    def step(self, env):
        self.steps += 1
        task, stages = self.task, self.stages
        others = [color for color in PAWNS if color != task.color]
        self.max_other_displacement = max([self.max_other_displacement] + [
            float(np.linalg.norm(env.pawn_position(c)[:2] - self.initial_pawns[c][:2])) for c in others])
        self.wrong_object |= any(env.pawn_clearance(c) > CARRY_CLEARANCE_M for c in others)
        undisturbed = self.max_other_displacement < DISTURBANCE_LIMIT_M and not self.wrong_object
        if task.name in ("pick_card", "place_card"):
            attached, clearance = env.vacuum.attached, env.card_clearance()
            self.max_clearance = max(self.max_clearance, clearance)
            stages["contact"] |= env.tool_touches(env.card_geom_id) or attached
            stages["sealed"] |= attached
            if task.name == "pick_card":
                stages["lifted"] |= attached and clearance >= LIFT_CLEARANCE_M
                done = self._run(attached and clearance >= LIFT_CLEARANCE_M, HOLD_S)
            else:
                stages["lifted"] |= attached and clearance >= CARRY_CLEARANCE_M
                error = float(np.linalg.norm(env.card_position()[:2] - DISCARD_CENTER))
                stages["over_zone"] |= stages["lifted"] and attached and error < PLACE_TOLERANCE_M
                done = self._run(stages["lifted"] and not attached and not env.vacuum.suction
                                 and error < PLACE_TOLERANCE_M and clearance < .002 and env.card_tilt_degrees() < 5
                                 and self._settled(env.card_position()), REST_S)
        else:
            color = task.color
            self.wrong_object |= env.vacuum.attached
            grasped, clearance = env.pawn_grasped(color), env.pawn_clearance(color)
            self.max_clearance = max(self.max_clearance, clearance)
            stages["contact"] |= env.tool_touches(env.pawn_geom_ids[color])
            stages["grasped"] |= grasped
            if task.name == "pick_piece":
                stages["lifted"] |= grasped and clearance >= LIFT_CLEARANCE_M
                done = self._run(grasped and clearance >= LIFT_CLEARANCE_M, HOLD_S)
            else:
                stages["lifted"] |= grasped and clearance >= CARRY_CLEARANCE_M
                xy = env.pawn_position(color)[:2]
                inside = env.square_of(xy, margin=PAWN_RADIUS_M) == task.square
                self.final_square = env.square_of(xy)  # where the pawn is now, for diagnosis
                self.final_error_m = float(np.linalg.norm(xy - SQUARES[task.square]))
                stages["over_square"] |= stages["lifted"] and grasped and inside
                done = self._run(stages["lifted"] and inside and clearance < .002
                                 and env.pawn_tilt_degrees(color) < 10 and not env.tool_touches(env.pawn_geom_ids[color])
                                 and self._settled(env.pawn_position(color)), REST_S)
        if done and undisturbed and not stages["success"]:
            stages["success"] = True
            self.success_step = self.steps
        return stages["success"]

    def result(self):
        failure = None
        if not self.stages["success"]:
            missing = next(stage for stage, reached in self.stages.items() if not reached)
            failure = "disturbed_other_objects" if (missing == "success" and (
                self.wrong_object or self.max_other_displacement >= DISTURBANCE_LIMIT_M)) else f"no_{missing}"
            if missing == "success" and failure == "no_success":
                failure = "dropped_or_not_held" if self.task.name.startswith("pick") else "not_placed_at_rest"
        return {"success": self.stages["success"], "stages": dict(self.stages), "failure": failure,
                "steps": self.steps, "success_time_s": None if self.success_step is None else self.success_step * self.dt,
                "best_condition_time_s": self.best_timer, "max_clearance_m": self.max_clearance,
                "max_other_pawn_displacement_m": self.max_other_displacement, "wrong_object_moved": self.wrong_object,
                "final_square": self.final_square, "final_error_m": self.final_error_m}


STAGES = {
    "pick_card": ("contact", "sealed", "lifted", "success"),
    "place_card": ("contact", "sealed", "lifted", "over_zone", "success"),
    "pick_piece": ("contact", "grasped", "lifted", "success"),
    "move_piece": ("contact", "grasped", "lifted", "over_square", "success"),
}
assert SQUARE_CLEARANCE_M > SQUARE_M / 2 + PAWN_RADIUS_M
