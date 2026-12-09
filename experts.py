"""Scripted experts for the four tasks. They read simulator state to produce action labels.

Each expert is a generator yielding (action, phase). A phase of None marks set-up motion that
is executed but never recorded. Experts are closed-loop servos on the current state, so the
action they yield is the correction for wherever the tool actually is; the collector may add
noise to what it executes while keeping these labels.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from board_env import DISCARD_CENTER, PAWN_HALF_HEIGHT_M, SQUARES

POSITION_SCALE_M, ROTATION_SCALE_RAD = 0.05, 0.5   # robosuite OSC_POSE: one action unit per control step
PAD_DOWN = np.diag([-1., 1., -1.])                 # tool-site frame at reset: pad normal down, tool axis to -x
JAWS_DOWN = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])  # tool axis down, pad facing +x, jaws along y
GRASP_HEIGHT_M = 0.016                             # jaw-site height above the table when gripping a pawn
FINGER_REACH_M = 0.029                             # finger centre from the jaw axis centre when open


def jaws_down(yaw):
    return Rotation.from_euler("z", yaw).as_matrix() @ JAWS_DOWN


class Servo:
    def __init__(self, env, point, rotation, speed):
        self.env, self.point, self.rotation, self.speed = env, point, rotation, speed

    def position(self):
        return self.env.vacuum.position if self.point == "pad" else self.env.jaw_position()

    def errors(self, target):
        rotation = Rotation.from_matrix(self.rotation @ self.env.vacuum.rotation.T).as_rotvec()
        return np.asarray(target) - self.position(), rotation

    def action(self, target, tool, speed=None, floor=0.):
        """Proportional step towards `target`, at most `speed` and (if there is any error) at least `floor`."""
        translation, rotation = self.errors(target)
        translation, rotation = translation / POSITION_SCALE_M, rotation / ROTATION_SCALE_RAD
        for vector, limit in [(translation, speed or self.speed), (rotation, .3)]:
            norm = np.linalg.norm(vector)
            if norm > limit:
                vector *= limit / norm
        norm = np.linalg.norm(translation)
        if 0 < norm < floor:
            translation *= floor / norm
        return np.r_[translation, rotation, 1. if tool else -1.].astype(np.float32)

    def move(self, target, tool, phase, tolerance=.006, max_steps=160, speed=None, angle_tolerance=.05, floor=0.):
        """Servo until within tolerance. `target` may be a callable, to track a moving object."""
        for _ in range(max_steps):
            goal = target() if callable(target) else target
            translation, rotation = self.errors(goal)
            if np.linalg.norm(translation) < tolerance and np.linalg.norm(rotation) < angle_tolerance:
                return
            yield self.action(goal, tool, speed, floor), phase

    def reorient(self, tool, bounds, min_height=.16, threshold=.3):
        """If the tool is far from this servo's orientation, turn at a safe height before anything else.

        Needed when a task starts in the other tool pose (e.g. right after a pawn task): turning
        while descending would sweep the tool through the table or the pieces. `bounds` is the
        xy region where this servo's orientation is reachable; the turn happens inside it.
        """
        if np.linalg.norm(self.errors(self.position())[1]) <= threshold:
            return
        start = self.position().copy()
        target = [np.clip(start[0], *bounds[0]), np.clip(start[1], *bounds[1]), max(start[2], min_height)]
        for _ in range(80):
            translation, rotation = self.errors(target)
            if np.linalg.norm(rotation) <= threshold / 2 and np.linalg.norm(translation) < .03:
                return
            yield self.action(target, tool), "reorient"

    def hold(self, tool, phase, steps):
        target = self.position().copy()
        for _ in range(steps):
            yield self.action(target, tool), phase


SAFE_HEIGHT_M = 0.16


def slerp(a, b, t):
    """Rotation matrix a fraction t of the way from a to b."""
    step = Rotation.from_matrix(b @ a.T).as_rotvec()
    return Rotation.from_rotvec(t * step).as_matrix() @ a


def perturb_start(env, rng, starts="pad"):
    """Unrecorded: move the tool to a random start pose.

    "pad": pad down, as at reset, at a random position. "any": pad down, jaws down at a random
    yaw, or anywhere between the two, so that a task can begin from the pose another task ends in.
    """
    kind = "pad" if starts == "pad" else str(rng.choice(["pad", "jaw", "between"], p=[.3, .4, .3]))
    if kind == "pad":
        servo = Servo(env, "pad", PAD_DOWN, .8)
        target = [rng.uniform(.36, .50), rng.uniform(-.20, .20), rng.uniform(.15, .27)]
        yield from servo.move(target, False, None, tolerance=.01, max_steps=40)
        return
    yaw = rng.uniform(-.7, .7)
    if kind == "jaw":
        servo = Servo(env, "jaw", jaws_down(yaw), .8)
        target = [rng.uniform(.40, .60), rng.uniform(-.15, .15), rng.uniform(.08, .22)]
    else:
        servo = Servo(env, "pad", slerp(PAD_DOWN, jaws_down(yaw), rng.uniform(.2, .8)), .8)
        target = [rng.uniform(.38, .52), rng.uniform(-.18, .18), rng.uniform(.14, .25)]
    # Turn above everything first, then come down to the start height.
    yield from servo.move([target[0], target[1], max(target[2], SAFE_HEIGHT_M)], False, None, tolerance=.015, max_steps=50, angle_tolerance=.08)
    yield from servo.move(target, False, None, tolerance=.01, max_steps=30, angle_tolerance=.08)


def wander_from(servo, rng, radius, heights, bounds):
    """A random point near the tool, for ending a task somewhere other than straight above the object."""
    position = servo.position()
    angle, distance = rng.uniform(-np.pi, np.pi), radius * np.sqrt(rng.random())
    xy = position[:2] + distance * np.array([np.cos(angle), np.sin(angle)])
    return [np.clip(xy[0], *bounds[0]), np.clip(xy[1], *bounds[1]), rng.uniform(*heights)]


PAD_BOUNDS = ((.34, .50), (-.27, .27))   # where the pad point may end a task (pad down)
JAW_BOUNDS = ((.38, .62), (-.15, .20))   # ... and the jaw point (jaws down)
TURN_TO_PAD_BOUNDS = ((.36, .44), (-.20, .20))  # pad down is out of reach further from the robot
CLEAR_HEIGHT_M = 0.06                    # straight up to here before moving sideways, to clear the pieces


def suction_pick(env, rng, servo, lift_height, lift_end=None):
    """Approach, descend until the pad seals, lift. Returns through StopIteration whether it sealed.

    `lift_end()` gives a point to carry the card to after it has cleared the table.
    """
    vacuum, offset = env.vacuum, rng.uniform(-.006, .006, 2)

    def above(height):
        return lambda: np.r_[env.card_position()[:2] + offset, height]

    for attempt in range(2):
        yield from servo.move(above(rng.uniform(.04, .07)), False, "approach", tolerance=.008)
        step = rng.uniform(.008, .012)
        for _ in range(140):
            if vacuum.attached:
                break
            position = servo.position()
            target = np.r_[env.card_position()[:2] + offset, max(-.004, position[2] - step)]
            yield servo.action(target, True, speed=.35), "descend" if position[2] > .009 else "contact"
        if vacuum.attached:
            break
        offset[:] = 0
        yield from servo.move(above(.03), False, "retry", tolerance=.008)
    if not vacuum.attached:
        return False
    position = servo.position()
    yield from servo.move([position[0], position[1], lift_height], True, "lift", tolerance=.006)
    if lift_end is not None:
        yield from servo.move(lift_end(), True, "lift", tolerance=.006, max_steps=80)
    return True


def pick_card(env, task, rng):
    servo = Servo(env, "pad", PAD_DOWN, rng.uniform(.5, .9))
    yield from servo.reorient(False, TURN_TO_PAD_BOUNDS)
    # The lift ends at a random point, so "holding the card" is not tied to one pose.
    if (yield from suction_pick(env, rng, servo, CLEAR_HEIGHT_M,
                                lambda: wander_from(servo, rng, .05, (.08, .20), PAD_BOUNDS))):
        yield from servo.hold(True, "hold", int(rng.integers(50, 61)))


def place_card(env, task, rng):
    servo = Servo(env, "pad", PAD_DOWN, rng.uniform(.5, .9))
    yield from servo.reorient(False, TURN_TO_PAD_BOUNDS)
    if not (yield from suction_pick(env, rng, servo, rng.uniform(.07, .11))):
        return
    aim = DISCARD_CENTER + rng.uniform(-.008, .008, 2)

    def pad_target(height):
        # Put the card's centre, not the pad, on the aim point.
        return lambda: np.r_[aim + servo.position()[:2] - env.card_position()[:2], height]

    yield from servo.move(pad_target(servo.position()[2]), True, "carry", tolerance=.006)
    yield from servo.move(pad_target(.005), True, "lower", tolerance=.003, speed=.4, max_steps=80)
    yield from servo.hold(False, "release", int(rng.integers(6, 10)))
    yield from retreat(servo, rng, PAD_BOUNDS)


def retreat(servo, rng, bounds):
    """Straight up clear of the pieces, then to a random resting point, then stay there."""
    position = servo.position()
    yield from servo.move([position[0], position[1], CLEAR_HEIGHT_M], False, "retreat", tolerance=.01)
    yield from servo.move(wander_from(servo, rng, .08, (.07, .20), bounds), False, "retreat", tolerance=.008, max_steps=80)
    yield from servo.hold(False, "done", 30)  # long enough for the evaluator to see the object at rest


def jaw_yaw(env, color, place_xy=None):
    """Yaw of the jaw axis that keeps the open fingers clear of the other pawns."""
    others = env.obstacle_positions(exclude=color)
    best = None
    for yaw in np.radians([0, 20, -20, 40, -40]):
        axis = np.array([-np.sin(yaw), np.cos(yaw)])
        centres = [env.pawn_position(color)[:2]] + ([np.asarray(place_xy)] if place_xy is not None else [])
        clearance = min(np.linalg.norm(centre + sign * FINGER_REACH_M * axis - other)
                        for centre in centres for sign in (-1, 1) for other in others)
        if clearance >= .03:
            return yaw
        if best is None or clearance > best[0]:
            best = (clearance, yaw)
    return best[1]


def jaw_pick(env, color, rng, servo, lift_height, lift_end=None):
    def over(height):
        return lambda: np.r_[env.pawn_position(color)[:2], height]

    yield from servo.move(over(rng.uniform(.07, .10)), False, "approach", tolerance=.008, max_steps=200)
    yield from servo.move(over(GRASP_HEIGHT_M), False, "descend", tolerance=.0015, speed=.4, max_steps=120,
                          angle_tolerance=.03)
    for step in range(24):
        if step >= 8 and env.pawn_grasped(color):
            break
        yield servo.action(over(GRASP_HEIGHT_M)(), True), "grasp"  # keep centred on the pawn while closing
    if not env.pawn_grasped(color):
        return False
    position = servo.position()
    yield from servo.move([position[0], position[1], lift_height], True, "lift", tolerance=.006)
    if lift_end is not None:
        yield from servo.move(lift_end(), True, "lift", tolerance=.006, max_steps=80)
    return True


def pick_piece(env, task, rng):
    servo = Servo(env, "jaw", jaws_down(jaw_yaw(env, task.color)), rng.uniform(.5, .9))
    yield from servo.reorient(False, JAW_BOUNDS) if servo.position()[2] < .12 else ()
    if (yield from jaw_pick(env, task.color, rng, servo, .085,
                            lambda: wander_from(servo, rng, .05, (.085, .18), JAW_BOUNDS))):
        yield from servo.hold(True, "hold", int(rng.integers(50, 61)))


def move_piece(env, task, rng):
    aim = SQUARES[task.square] + rng.uniform(-.006, .006, 2)
    servo = Servo(env, "jaw", jaws_down(jaw_yaw(env, task.color, aim)), rng.uniform(.5, .9))
    yield from servo.reorient(False, JAW_BOUNDS) if servo.position()[2] < .12 else ()
    if not (yield from jaw_pick(env, task.color, rng, servo, rng.uniform(.075, .10))):
        return

    def jaw_target(height):
        # Put the pawn's centre, not the jaw site, on the aim point.
        return lambda: np.r_[aim + servo.position()[:2] - env.pawn_position(task.color)[:2], height]

    yield from servo.move(jaw_target(servo.position()[2]), True, "carry", tolerance=.006)

    def lowered():
        # Stop with the pawn's underside 2 mm above the table, wherever it sits in the jaws.
        underside = env.pawn_position(task.color)[2] - PAWN_HALF_HEIGHT_M
        return np.r_[jaw_target(0)()[:2], servo.position()[2] - underside + .002]

    yield from servo.move(lowered, True, "lower", tolerance=.003, speed=.4, max_steps=80)
    yield from servo.hold(False, "release", int(rng.integers(8, 12)))
    yield from retreat(servo, rng, JAW_BOUNDS)


EXPERTS = {"pick_card": pick_card, "place_card": place_card, "pick_piece": pick_piece, "move_piece": move_piece}


def expert_for(env, task, rng, perturb=False, starts="pad"):
    if perturb:
        yield from perturb_start(env, rng, starts)
    yield from EXPERTS[task.name](env, task, rng)
