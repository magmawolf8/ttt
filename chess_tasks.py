"""Tasks on the chess-and-cards table: instruction, time limit, the moves that make it up, and scoring.

A task is one instruction and one or two object moves:

  move         a piece to an empty square
  remove       a piece off the board, onto a tray
  place        a piece from a tray onto an empty square
  capture      the captured piece to a tray, then the capturing piece to its square (two moves)
  deal         the top card of the deck to an empty slot
  discard      a card to the discard pile
  move_card    a card to an empty slot
  return_card  a card to the top of the deck

Tasks are sampled from the scene as it is now, so a chain of them plays on from wherever the
last one left the table. Evaluators read simulator state; nothing here is observed by a policy.

Held out of training (see `sample_task`'s `split`), to test whether a policy follows the
instruction or a habit:
  squares   five squares that nothing is ever put on
  knight    knights are never removed from the board or captured
  green     the green card is never discarded
  reworded  one wording of each instruction
"""
from dataclasses import asdict, dataclass

import numpy as np

from chess_env import CARD_SITES, CARD_THICKNESS_M, PIECE_RADIUS_M, PITCH_M, SLOTS, SQUARES, TRAY, kind

TASKS = ("move", "remove", "place", "capture", "deal", "discard", "move_card", "return_card")
PIECE_TASKS, CARD_TASKS = TASKS[:4], TASKS[4:]
SPLITS = ("train", "squares", "knight", "green", "reworded")
HELD_OUT_SQUARES = ("b3", "e6", "g4", "c7", "f1")
HELD_OUT_TYPE, HELD_OUT_CARD = "knight", "green"

TIME_LIMIT_S = 40.            # per object moved; the expert takes about 11 s
REST_S = 1.0                  # everything a task moved must stay put, released, this long
REST_TOLERANCE_M = 0.002
CARD_TOLERANCE_M = 0.02       # card centre to the centre of its place
PIECE_DISTURBANCE_M = 0.01    # other pieces may not be pushed further than this, or knocked over
CARD_DISTURBANCE_M = 0.015
CARRY_CLEARANCE_M = 0.01      # "carried, not pushed"
FREE_RADIUS_M = 0.03          # a tray cell is free if no piece centre is this close

TEMPLATES = {   # the last wording of each task is held out of training
    "move": ("move the {kind} from {src} to {dst}", "move the {kind} on {src} to {dst}", "move the piece on {src} to {dst}",
             "move the {kind} to {dst}", "pick up the piece at {src} and set it down on {dst}"),
    "remove": ("take the {kind} on {src} off the board", "remove the {kind} on {src} from the board",
               "put the piece on {src} on the tray", "take the {kind} off the board", "set the {kind} at {src} aside on the tray"),
    "place": ("put the {kind} from the tray on {dst}", "move the {kind} from the tray to {dst}",
              "bring the {kind} back onto the board at {dst}", "take the {kind} off the tray and stand it on {dst}"),
    "capture": ("capture the {victim} on {dst} with the {kind} on {src}", "the {kind} on {src} takes the {victim} on {dst}",
                "take the piece on {dst} with the piece on {src}", "use the {kind} at {src} to capture the piece on {dst}"),
    "deal": ("deal a card to {dst}", "put the top card of the deck on {dst}", "draw a card from the deck and place it on {dst}",
             "take one card off the deck and lay it on {dst}"),
    "discard": ("discard the {color} card", "put the {color} card on the discard pile", "discard the card on {src}",
                "move the {color} card over to the discard pile"),
    "move_card": ("move the {color} card to {dst}", "put the {color} card on {dst}", "move the card on {src} to {dst}",
                  "lay the {color} card down on {dst}"),
    "return_card": ("put the {color} card back on the deck", "return the {color} card to the deck",
                    "put the card on {src} on top of the deck", "place the {color} card on top of the deck"),
}
NEEDS_UNIQUE = {("move", 3), ("remove", 3)}       # wordings that name a piece without saying where it is
NEEDS_SLOT_SOURCE = {("discard", 2), ("move_card", 2), ("return_card", 2)}


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    time_limit_s: float
    steps: tuple          # ((object, (destination kind, destination)), ...): pieces by name, cards as "card:<colour>"
    split: str = "train"

    def to_json(self):
        return asdict(self)

    @staticmethod
    def from_json(data):
        return Task(**{**data, "steps": tuple((obj, tuple(destination)) for obj, destination in data["steps"])})


def standing(env):
    """{piece: square} for upright pieces on the board."""
    return {name: square for square, name in env.board().items() if env.piece_upright(name)}


def free_tray_cells(env):
    centers = env.obstacles()
    return [index for index, cell in enumerate(TRAY)
            if not len(centers) or np.min(np.linalg.norm(centers - cell, axis=1)) >= FREE_RADIUS_M]


def accessible_cards(env):
    """{card: place} for cards the pad can take: alone on a slot, or on top of a pile."""
    cards = {}
    for place in CARD_SITES:
        top = env.top_card(place)
        if top is not None and env.card_tilt_degrees(top) < 5:
            cards[top] = place
    return cards


def _wording(name, rng, split, allowed):
    """Index of a wording for this task: a training one, or the held-out one for the `reworded` split."""
    last = len(TEMPLATES[name]) - 1
    if split == "reworded":
        return last
    return int(rng.choice([index for index in range(last) if allowed(index)]))


def sample_task(name, env, rng, split="train"):
    """An instance of task `name` for the scene as it is now, or None if it offers none."""
    if name in PIECE_TASKS:
        return _piece_task(name, env, rng, split)
    return _card_task(name, env, rng, split)


def _piece_task(name, env, rng, split):
    on_board, tray = standing(env), env.tray()
    occupied = set(env.board())
    kinds = [kind(piece) for piece in env.pieces()]
    held_out = split == "squares"
    targets = [square for square in SQUARES if square not in occupied and (square in HELD_OUT_SQUARES) == held_out]
    knight = lambda piece: piece.split("_")[1] == HELD_OUT_TYPE   # noqa: E731
    if name in ("remove", "capture") and not free_tray_cells(env):
        return None
    if name == "move":
        if not on_board or not targets:
            return None
        piece = str(rng.choice(sorted(on_board)))
        source, target = on_board[piece], str(rng.choice(targets))
        steps = ((piece, ("square", target)),)
    elif name == "remove":
        pieces = sorted(piece for piece in on_board if knight(piece) == (split == "knight"))
        if not pieces:
            return None
        piece = str(rng.choice(pieces))
        source, target = on_board[piece], None
        steps = ((piece, ("tray", None)),)
    elif name == "place":
        waiting = sorted(piece for piece in tray.values() if env.piece_upright(piece)
                         and sum(kind(other) == kind(piece) for other in tray.values()) == 1)
        if not waiting or not targets:
            return None
        piece = str(rng.choice(waiting))
        source, target = None, str(rng.choice(targets))
        steps = ((piece, ("square", target)),)
    else:  # capture: the captured piece's square must not be a held-out one unless that is the split under test
        pairs = [(attacker, victim) for attacker in sorted(on_board) for victim in sorted(on_board)
                 if attacker.split("_")[0] != victim.split("_")[0] and not knight(victim)
                 and (on_board[victim] in HELD_OUT_SQUARES) == held_out]
        if not pairs:
            return None
        piece, victim = pairs[rng.integers(len(pairs))]
        source, target = on_board[piece], on_board[victim]
        steps = ((victim, ("tray", None)), (piece, ("square", target)))
    unique = kinds.count(kind(piece)) == 1
    wording = _wording(name, rng, split, lambda index: unique or (name, index) not in NEEDS_UNIQUE)
    prompt = TEMPLATES[name][wording].format(kind=kind(piece), src=source, dst=target,
                                             victim=kind(steps[0][0]) if name == "capture" else None)
    return Task(name, prompt, 2 * TIME_LIMIT_S if name == "capture" else TIME_LIMIT_S, steps, split)


def _card_task(name, env, rng, split):
    cards = accessible_cards(env)
    empty_slots = [slot for slot in SLOTS if not env.pile(slot)]
    if name == "deal":
        sources, targets = [card for card, place in cards.items() if place == "deck"], empty_slots
    elif name == "discard":
        sources = [card for card, place in cards.items() if place != "discard pile" and (card == HELD_OUT_CARD) == (split == "green")]
        targets = ["discard pile"]
    elif name == "move_card":
        sources, targets = [card for card, place in cards.items() if place != "deck"], empty_slots
    else:
        sources, targets = [card for card, place in cards.items() if place != "deck"], ["deck"]
    if not sources or not targets:
        return None
    card = str(rng.choice(sorted(sources)))
    target = str(rng.choice([place for place in targets if place != cards[card]] or targets))
    if target == cards[card]:
        return None
    wording = _wording(name, rng, split, lambda index: cards[card] in SLOTS or (name, index) not in NEEDS_SLOT_SOURCE)
    prompt = TEMPLATES[name][wording].format(color=card, src=cards[card], dst=target)
    return Task(name, prompt, TIME_LIMIT_S, ((f"card:{card}", ("site", target)),), split)


def tray_inside(xy):
    """Whether a piece centred at xy stands wholly on a tray."""
    slack = PITCH_M / 2 - PIECE_RADIUS_M
    return bool(abs(abs(xy[1]) - abs(TRAY[0][1])) <= slack and TRAY[0][0] - PITCH_M / 2 + PIECE_RADIUS_M <= xy[0]
                <= TRAY[7][0] + PITCH_M / 2 - PIECE_RADIUS_M)


STAGES = ("contact", "held", "lifted", "over", "placed")


class Evaluator:
    """Call `step(env)` after every control step; `result()` gives the staged outcome.

    Success: every moved object is where the instruction says, released and at rest for
    REST_S, and nothing else was lifted, pushed further than the disturbance limits or
    knocked over. Stages latch in order for each move, so a failure reports how far it got.
    """

    def __init__(self, env, task):
        self.task, self.dt = task, env.control_timestep
        self.stages = {f"{stage}{index + 1 if len(task.steps) > 1 else ''}": False
                       for index in range(len(task.steps)) for stage in STAGES}
        self.stages["success"] = False
        self.timer = self.best_timer = 0.
        self.steps = 0
        self.success_step = None
        self.moved = {obj for obj, _ in task.steps}
        self.initial_pieces = {name: env.piece_position(name) for name in env.pieces() if name not in self.moved}
        self.initial_cards = {name: env.card_position(name) for name in env.cards() if f"card:{name}" not in self.moved}
        self.max_piece_displacement = self.max_card_displacement = 0.
        self.wrong_object = self.knocked_over = False
        self.first_disturbance = None   # which other object was disturbed first, how and at which step
        self.anchor = None
        self.errors = [None] * len(task.steps)

    def _goal(self, env, obj, destination):
        """(held, lifted, over the destination, in place and released, distance to the destination's centre)."""
        where, target = destination
        if obj.startswith("card:"):
            name = obj[5:]
            position = env.card_position(name)
            held = env.vacuum.attached_card == name
            base = CARD_THICKNESS_M * (len(env.pile(target)) - (env.card_place(name) == target))
            lifted = held and position[2] >= CARRY_CLEARANCE_M
            error = float(np.linalg.norm(position[:2] - CARD_SITES[target]))
            near = error < CARD_TOLERANCE_M
            placed = (near and not held and not env.vacuum.suction and env.card_tilt_degrees(name) < 5
                      and env.top_card(target) == name and position[2] < base + CARD_THICKNESS_M + .002)
            return held, lifted, near, placed, error, position
        position = env.piece_position(obj)
        held = env.piece_grasped(obj)
        lifted = held and env.piece_clearance(obj) >= CARRY_CLEARANCE_M
        if where == "square":
            inside = env.square_of(position[:2], margin=PIECE_RADIUS_M) == target
            error = float(np.linalg.norm(position[:2] - SQUARES[target]))
        else:
            inside = tray_inside(position[:2])
            error = float(abs(abs(position[1]) - abs(TRAY[0][1])))
        placed = inside and env.piece_upright(obj) and not env.tool_touches_piece(obj)
        return held, lifted, inside, placed, error, position

    def step(self, env):
        self.steps += 1
        stages, all_placed, positions = self.stages, True, []
        for index, (obj, destination) in enumerate(self.task.steps):
            suffix = str(index + 1) if len(self.task.steps) > 1 else ""
            held, lifted, over, placed, error, position = self._goal(env, obj, destination)
            geom = env.card_geom_ids[obj[5:]] if obj.startswith("card:") else env.piece_geom_ids[obj]
            stages["contact" + suffix] |= held or env.tool_touches(geom)
            stages["held" + suffix] |= held
            stages["lifted" + suffix] |= lifted
            stages["over" + suffix] |= stages["lifted" + suffix] and held and over
            stages["placed" + suffix] |= stages["lifted" + suffix] and placed
            all_placed &= stages["lifted" + suffix] and placed
            self.errors[index] = error
            positions.append(position)
        for name, start in self.initial_pieces.items():
            pushed = float(np.linalg.norm(env.piece_position(name)[:2] - start[:2]))
            lifted, tilted = env.piece_clearance(name) > CARRY_CLEARANCE_M, env.piece_tilt_degrees(name) > 10
            self.max_piece_displacement = max(self.max_piece_displacement, pushed)
            self.wrong_object |= lifted
            self.knocked_over |= tilted
            if self.first_disturbance is None and (lifted or tilted or pushed >= PIECE_DISTURBANCE_M):
                self.first_disturbance = {"object": name, "kind": "lifted" if lifted else "knocked_over" if tilted else "pushed",
                                          "step": self.steps}
        for name, start in self.initial_cards.items():
            pushed = float(np.linalg.norm(env.card_position(name)[:2] - start[:2]))
            self.max_card_displacement = max(self.max_card_displacement, pushed)
            self.wrong_object |= env.vacuum.attached_card == name
            if self.first_disturbance is None and (env.vacuum.attached_card == name or pushed >= CARD_DISTURBANCE_M):
                self.first_disturbance = {"object": f"card:{name}", "kind": "lifted" if env.vacuum.attached_card == name else "pushed",
                                          "step": self.steps}
        positions = np.concatenate(positions)
        if self.anchor is None or np.abs(positions - self.anchor).max() > REST_TOLERANCE_M:
            self.anchor, settled = positions.copy(), False
        else:
            settled = True
        self.timer = self.timer + self.dt if (all_placed and settled) else 0.
        self.best_timer = max(self.best_timer, self.timer)
        if self.timer >= REST_S - 1e-9 and not self.disturbed() and not stages["success"]:
            stages["success"] = True
            self.success_step = self.steps
        return stages["success"]

    def disturbed(self):
        return (self.wrong_object or self.knocked_over or self.max_piece_displacement >= PIECE_DISTURBANCE_M
                or self.max_card_displacement >= CARD_DISTURBANCE_M)

    def result(self):
        failure = None
        if not self.stages["success"]:
            missing = next(stage for stage, reached in self.stages.items() if not reached)
            failure = "not_left_in_place" if missing == "success" else f"no_{missing}"
            if self.disturbed():   # cannot be undone, so it is the cause whatever stage was reached
                failure = "disturbed_other_objects"
        return {"success": bool(self.stages["success"]), "stages": {stage: bool(reached) for stage, reached in self.stages.items()},
                "failure": failure, "steps": self.steps,
                "success_time_s": None if self.success_step is None else self.success_step * self.dt,
                "final_error_m": [None if error is None else float(error) for error in self.errors],
                "max_other_piece_displacement_m": float(self.max_piece_displacement),
                "max_other_card_displacement_m": float(self.max_card_displacement), "wrong_object_moved": bool(self.wrong_object),
                "knocked_over": bool(self.knocked_over), "first_disturbance": self.first_disturbance}
