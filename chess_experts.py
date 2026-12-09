"""Scripted experts for the chess-and-cards table. They read simulator state to produce action labels.

An expert is a generator yielding (action, phase). A phase of None marks set-up motion that is
executed but never recorded. Experts are closed-loop servos on the current state, so the action
they yield is the correction for wherever the tool actually is; the collector may add noise to
what it executes while keeping these labels.

Given the scene, what the expert does is fixed: the jaw angle is the smallest turn that clears
the neighbouring pieces, a piece leaving the board goes to the nearest free tray cell, and a
missed grasp or seal is tried again. Only small aim offsets, speeds and resting points vary.
"""
import numpy as np
from scipy.spatial.transform import Rotation

from chess_env import CARD_SITES, CARD_THICKNESS_M, PIECE_HALF_HEIGHT_M, PIECE_RADIUS_M, SQUARES, TRAY
from chess_tasks import free_tray_cells
from experts import GRASP_HEIGHT_M, PAD_DOWN, Servo, jaws_down

FINGER_CENTER_M, FINGER_HALF_M = 0.029, 0.004    # an open finger and its pad: 25-33 mm along the jaw axis, 8 mm across
# Jaw turns in order of preference. The diagonals come first: on a board of 4 cm squares the
# free space beside a piece is diagonal far more often than straight (-45 degrees fits both ends
# of 94% of moves, 0 degrees of 54%), so the jaws keep one angle and choosing is rare. With
# 0 first, half of all moves needed a turn that depended on the neighbours at both ends, and
# the policy came straight down onto a neighbour instead.
YAWS = np.radians((-45, 45, -30, 30, 0, -60, 60, -15, 15, -75, 75, 90))
ENOUGH_CLEARANCE_M = 0.008
CARD_POSE = Rotation.from_euler("z", np.pi / 2).as_matrix() @ PAD_DOWN   # pad down, wrist trailing along the card row
SAFE_HEIGHT_M = 0.16                              # the tool changes pose at least this high
CLEAR_HEIGHT_M = 0.08                             # straight up to here before moving sideways: fingertips 4 cm above the pieces
JAW_BOUNDS = ((.44, .70), (-.20, .20))            # where the jaw point may turn or rest (jaws down)
PAD_BOUNDS = ((.30, .37), (-.20, .20))            # ... and the pad point (card pose)
# The last millimetres of a piece's descent and of setting it down. A proportional servo
# commands these in steps of a fraction of a millimetre and then waits to be within 1.5 mm,
# which a policy cannot reproduce: it stops a few millimetres short, never sees the state in
# which the expert closes or lets go, and drifts. So these moves keep a smallest step (an
# action of 0.1 moves the tool about 1.3 mm) and end at a tolerance the cameras can show.
FINE_FLOOR, FINE_TOLERANCE_M = 0.1, 0.0025


def finger_clearance(center, yaw, others):
    """Gap between the open fingers at `center` and the nearest other piece (negative: they overlap)."""
    if not len(others):
        return np.inf
    axis, across = np.array([-np.sin(yaw), np.cos(yaw)]), np.array([np.cos(yaw), np.sin(yaw)])
    worst = np.inf
    for sign in (-1, 1):
        offset = others - (np.asarray(center) + sign * FINGER_CENTER_M * axis)
        gap = np.hypot(np.maximum(np.abs(offset @ axis) - FINGER_HALF_M, 0), np.maximum(np.abs(offset @ across) - FINGER_HALF_M, 0))
        worst = min(worst, float(gap.min()) - PIECE_RADIUS_M)
    return worst


def choose_yaw(env, name, place_xy):
    """The first of YAWS that clears every other piece at both ends of the move, else the clearest."""
    others = env.obstacles(exclude=name)
    best = None
    for yaw in YAWS:
        clearance = min(finger_clearance(env.piece_position(name)[:2], yaw, others), finger_clearance(place_xy, yaw, others))
        if clearance >= ENOUGH_CLEARANCE_M:
            return yaw
        if best is None or clearance > best[0]:
            best = (clearance, yaw)
    return best[1]


def turn(servo, bounds):
    """If the tool is far from this servo's orientation, turn above everything before anything else."""
    if np.linalg.norm(servo.errors(servo.position())[1]) <= .3:
        return
    start = servo.position()
    target = [np.clip(start[0], *bounds[0]), np.clip(start[1], *bounds[1]), max(start[2], SAFE_HEIGHT_M)]
    for _ in range(100):
        translation, rotation = servo.errors(target)
        if np.linalg.norm(rotation) <= .15 and np.linalg.norm(translation) < .03:
            return
        yield servo.action(target, False), "reorient"


def settle(servo, target, tool, phase, tolerance=.0015, max_steps=24):
    """Hold on `target` until the tool has stayed there for four steps.

    After a move the arm overshoots by several millimetres for about half a second; closing or
    releasing during that would grasp off-centre or set the object down while it is moving.
    """
    calm = 0
    for _ in range(max_steps):
        goal = target() if callable(target) else target
        yield servo.action(goal, tool, speed=.3), phase
        calm = calm + 1 if np.linalg.norm(goal - servo.position()) < tolerance else 0
        if calm >= 4:
            return


def straight_up(servo, tool=False):
    position = servo.position()
    yield from servo.move([position[0], position[1], max(position[2], CLEAR_HEIGHT_M)], tool, "retreat", tolerance=.008)


def rest(servo, rng, bounds):
    """To a random resting point, then stay there long enough for the evaluator to see everything at rest."""
    position = servo.position()
    angle, distance = rng.uniform(-np.pi, np.pi), .08 * np.sqrt(rng.random())
    xy = position[:2] + distance * np.array([np.cos(angle), np.sin(angle)])
    target = [np.clip(xy[0], *bounds[0]), np.clip(xy[1], *bounds[1]), rng.uniform(CLEAR_HEIGHT_M, .20)]
    yield from servo.move(target, False, "retreat", tolerance=.008, max_steps=80)
    yield from servo.hold(False, "done", 30)


def tray_aim(env, name):
    """Centre of the free tray cell nearest the piece."""
    position = env.piece_position(name)[:2]
    cells = free_tray_cells(env)
    return TRAY[min(cells, key=lambda index: np.linalg.norm(TRAY[index] - position))] if cells else None


def missed_grasp(env, rng, servo, yaw, name):
    """Unrecorded (phase None): close the jaws on nothing beside the piece, as a policy does after
    drifting off it, and half the time lift away as if carrying it. The recorded episode then
    starts from that state, so the data shows how to notice an empty grasp and try again.
    Does nothing where there is no room to do it without touching a piece.
    """
    axis, across = np.array([-np.sin(yaw), np.cos(yaw)]), np.array([np.cos(yaw), np.sin(yaw)])
    pieces = np.array([env.piece_position(other)[:2] for other in env.pieces()])
    for _ in range(8):
        center = env.piece_position(name)[:2] + rng.choice([-1, 1]) * rng.uniform(.018, .024) * across + rng.uniform(-.008, .008) * axis
        offset = pieces - center
        # Nothing may stand where the fingers come down or between them as they close.
        if np.all((np.abs(offset @ across) >= PIECE_RADIUS_M + FINGER_HALF_M + .002) | (np.abs(offset @ axis) >= .05)):
            break
    else:
        return False
    for action, _ in turn(servo, JAW_BOUNDS):
        yield action, None
    for height, tolerance, speed in ((rng.uniform(CLEAR_HEIGHT_M, .11), .008, None), (GRASP_HEIGHT_M + .025, .004, .4), (GRASP_HEIGHT_M, .003, .15)):
        yield from servo.move(np.r_[center, height], False, None, tolerance=tolerance, speed=speed, max_steps=200, floor=FINE_FLOOR)
    yield from servo.hold(True, None, 10)
    if rng.random() < .5:
        yield from servo.move(np.r_[center, rng.uniform(.085, .11)], True, None, tolerance=.006)
    return True


def move_piece(env, rng, name, destination, speed, mishaps=0.):
    """Jaws: grasp the piece, carry it above the others, stand it on the destination. Returns the servo, or None on failure.

    With probability `mishaps` the move begins with an unrecorded missed grasp (see missed_grasp).
    """
    where, target = destination
    aim = SQUARES[target] if where == "square" else tray_aim(env, name)
    if aim is None:
        return None
    aim = aim + rng.uniform(-.003, .003, 2)
    yaw = choose_yaw(env, name, aim)
    servo = Servo(env, "jaw", jaws_down(yaw), speed)
    if mishaps and rng.random() < mishaps and (yield from missed_grasp(env, rng, servo, yaw, name)):
        yield from servo.hold(False, "release", 6)
        yield from straight_up(servo)
    yield from turn(servo, JAW_BOUNDS)

    def over(height):
        return lambda: np.r_[env.piece_position(name)[:2], height]

    grasped = False
    for attempt in range(2):
        yield from servo.move(over(rng.uniform(CLEAR_HEIGHT_M, .11)), False, "approach", tolerance=.008, max_steps=200)
        yield from servo.move(over(GRASP_HEIGHT_M + .025), False, "descend", tolerance=.004, speed=.4, max_steps=120, angle_tolerance=.03)
        yield from servo.move(over(GRASP_HEIGHT_M), False, "descend", tolerance=FINE_TOLERANCE_M, speed=.15, max_steps=60,
                              angle_tolerance=.03, floor=FINE_FLOOR)
        for step in range(24):
            if step >= 8 and env.piece_grasped(name):
                break
            yield servo.action(over(GRASP_HEIGHT_M)(), True), "grasp"   # keep centred on the piece while closing
        grasped = env.piece_grasped(name)
        if grasped or env.piece_tilt_degrees(name) > 45:   # held, or knocked over: no second try
            break
        yield from servo.hold(False, "release", 6)
        yield from straight_up(servo)
    if not grasped:
        yield from servo.hold(False, "release", 6)
        yield from straight_up(servo)
        return None
    position = servo.position()
    yield from servo.move([position[0], position[1], rng.uniform(.085, .11)], True, "lift", tolerance=.006)

    def above(height):
        # Put the piece's centre, not the jaw point, on the aim.
        return lambda: np.r_[aim + servo.position()[:2] - env.piece_position(name)[:2], height]

    yield from servo.move(above(servo.position()[2]), True, "carry", tolerance=.004)

    def lowered():
        # Stop with the piece's underside 2 mm above the table, wherever it sits in the jaws.
        underside = env.piece_position(name)[2] - PIECE_HALF_HEIGHT_M
        return np.r_[above(0)()[:2], servo.position()[2] - underside + .002]

    yield from servo.move(lambda: lowered() + [0, 0, .02], True, "lower", tolerance=.004, speed=.4, max_steps=80)
    yield from servo.move(lowered, True, "lower", tolerance=FINE_TOLERANCE_M, speed=.15, max_steps=60, floor=FINE_FLOOR)
    yield from servo.hold(False, "release", int(rng.integers(8, 12)))
    yield from straight_up(servo)
    return servo


def move_card(env, rng, name, destination, speed):
    """Vacuum: seal on the card, lift it, lay it on its place (on top of whatever is there)."""
    place = destination[1]
    servo = Servo(env, "pad", CARD_POSE, speed)
    yield from turn(servo, PAD_BOUNDS)
    vacuum, offset = env.vacuum, rng.uniform(-.006, .006, 2)

    def over(height):
        return lambda: np.r_[env.card_position(name)[:2] + offset, height]

    for attempt in range(2):
        yield from servo.move(over(rng.uniform(.04, .07)), False, "approach", tolerance=.008, max_steps=200)
        step = rng.uniform(.008, .012)
        for _ in range(140):
            if vacuum.attached:
                break
            position = servo.position()
            target = np.r_[env.card_position(name)[:2] + offset, max(-.004, position[2] - step)]
            yield servo.action(target, True, speed=.35), "descend" if position[2] > .012 else "contact"
        if vacuum.attached_card == name:
            break
        offset[:] = 0
        yield from servo.hold(False, "release", 4)
        yield from servo.move(over(.04), False, "retry", tolerance=.008)
    if vacuum.attached_card != name:
        yield from servo.hold(False, "release", 4)
        yield from straight_up(servo)
        return None
    position = servo.position()
    yield from servo.move([position[0], position[1], rng.uniform(.07, .11)], True, "lift", tolerance=.006)
    aim = CARD_SITES[place] + rng.uniform(-.004, .004, 2)
    height = CARD_THICKNESS_M * len([card for card in env.pile(place) if card != name])

    def above(z):
        # Put the card's centre, not the pad, on the aim.
        return lambda: np.r_[aim + servo.position()[:2] - env.card_position(name)[:2], z]

    yield from servo.move(above(servo.position()[2]), True, "carry", tolerance=.006)

    def lowered():
        # Stop with the card's underside 1 mm above what it will lie on: dropped from higher, a
        # card this thin can land under the top card of a pile.
        underside = env.card_position(name)[2] - CARD_THICKNESS_M / 2
        return np.r_[above(0)()[:2], servo.position()[2] - underside + height + .001]

    yield from servo.move(lambda: lowered() + [0, 0, .02], True, "lower", tolerance=.004, speed=.4, max_steps=80)
    yield from servo.move(lowered, True, "lower", tolerance=.0015, speed=.15, max_steps=60)
    yield from settle(servo, lowered, True, "lower")
    yield from servo.hold(False, "release", int(rng.integers(6, 10)))
    yield from straight_up(servo)
    return servo


def perturb_start(env, rng):
    """Unrecorded: move the tool to a random start pose, as if another task had just ended.

    Jaws down at a random angle over the board, the card pose over the card row, or stopped
    part-way through a change from one to the other.
    """
    yaw = rng.uniform(-np.pi / 2, np.pi / 2)
    poses = {"jaw": (Servo(env, "jaw", jaws_down(yaw), .8), JAW_BOUNDS), "card": (Servo(env, "pad", CARD_POSE, .8), PAD_BOUNDS)}
    choice = str(rng.choice(["jaw", "card", "jaw to card", "card to jaw"], p=[.4, .3, .15, .15]))
    servo, bounds = poses[choice.split(" ")[0]]
    target = [rng.uniform(*bounds[0]), rng.uniform(*bounds[1]), rng.uniform(CLEAR_HEIGHT_M, .22)]
    # Turn above everything first, then come down to the start height.
    yield from servo.move([target[0], target[1], max(target[2], SAFE_HEIGHT_M)], False, None, tolerance=.015, max_steps=60, angle_tolerance=.08)
    if " to " not in choice:
        yield from servo.move(target, False, None, tolerance=.01, max_steps=30, angle_tolerance=.08)
        return
    servo, bounds = poses[choice.split(" ")[-1]]
    target = [rng.uniform(*bounds[0]), rng.uniform(*bounds[1]), rng.uniform(SAFE_HEIGHT_M, .24)]
    stop = int(rng.integers(3, 25))
    for count, (action, _) in enumerate(servo.move(target, False, None, tolerance=.015, max_steps=60, angle_tolerance=.08)):
        if count >= stop:
            break
        yield action, None


def expert_for(env, task, rng, perturb=False, mishaps=0.):
    """The expert for `task`. `mishaps`: share of piece moves that begin with an unrecorded missed grasp."""
    if perturb:
        yield from perturb_start(env, rng)
    speed = rng.uniform(.5, .9)
    servo = None
    for index, (obj, destination) in enumerate(task.steps):
        if obj.startswith("card:"):
            servo = yield from move_card(env, rng, obj[5:], destination, speed)
            bounds = PAD_BOUNDS
        else:
            # Only a task's first move: a staged mishap is unrecorded, so it has to come before any recorded frame.
            servo = yield from move_piece(env, rng, obj, destination, speed, mishaps if index == 0 else 0.)
            bounds = JAW_BOUNDS
        if servo is None:
            return
    yield from rest(servo, rng, bounds)
