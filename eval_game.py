"""Two tests beyond the trained tasks, for a policy server or the scripted expert.

game     A tic-tac-toe-style game with no reset: put the three pawns in a row (three moves),
         discard the card, then four more pawn moves. Eight instructions; the game stops at the
         first one that fails. Reports how many games survive each instruction.

compose  An instruction never seen in training that recombines trained parts: "put the <colour>
         pawn on the discard zone" (training has pawns going to board squares and the card going
         to the discard zone). Reports what the policy did with it. There is no scripted expert
         for this one.

Scenes use seeds from 70000: disjoint from every other split.
"""
import argparse
import json
import multiprocessing
from collections import Counter
from pathlib import Path

import numpy as np

GAME_STEPS = 8
LINES = ([[(i, j) for j in range(3)] for i in range(3)] + [[(i, j) for i in range(3)] for j in range(3)]
         + [[(i, i) for i in range(3)], [(i, 2 - i) for i in range(3)]])   # rows, columns, diagonals
MOVED_M = 0.03


def square_name(i, j):
    from board_env import COLUMNS, ROWS
    return "center" if (i, j) == (1, 1) else f"{ROWS[i]} {COLUMNS[j]}"


def game_plan(env, rng):
    """The first three moves: a line whose squares are all free, and which pawn goes where."""
    from board_env import PAWNS
    from tasks import free_squares
    free = set(free_squares(env, None))
    lines = [[square_name(i, j) for i, j in line] for line in LINES]
    lines = [line for line in lines if all(square in free for square in line)]
    if not lines:
        return None
    line = lines[rng.integers(len(lines))]
    colors = list(rng.permutation(list(PAWNS)))
    return [(str(color), square) for color, square in zip(colors, line)]


def next_task(env, rng, index, plan, previous):
    """Instruction `index` of a game (None if the scene offers no valid one)."""
    from board_env import PAWNS
    from tasks import free_squares, make_task
    if index < 3:
        return make_task("move_piece", *plan[index])
    if index == 3:
        return make_task("place_card")
    colors = [color for color in PAWNS if color != previous]
    color = str(colors[rng.integers(len(colors))])
    squares = [square for square in free_squares(env, color) if env.square_of(env.pawn_position(color)[:2]) != square]
    return make_task("move_piece", color, str(squares[rng.integers(len(squares))])) if squares else None


def play_game(env, seed, infer, replan_steps=5):
    from experts import expert_for
    from policy_io import policy_observation
    from rollout import begin
    from tasks import Evaluator
    obs, _, expert_rng, _ = begin(env, seed, "move_piece")
    rng = np.random.default_rng([seed, 31337])
    plan = game_plan(env, rng)
    if plan is None:
        return None
    parts, previous = [], None
    for index in range(GAME_STEPS):
        task = next_task(env, rng, index, plan, previous)
        if task is None:
            break
        previous = task.color
        evaluator = Evaluator(env, task)
        limit, steps = round(task.time_limit_s / env.control_timestep), 0
        if infer is None:
            for action, _ in expert_for(env, task, expert_rng):
                if steps >= limit:
                    break
                obs, *_ = env.step(action)
                steps += 1
                evaluator.step(env)
        else:
            while steps < limit and not evaluator.stages["success"]:
                for action in np.asarray(infer(policy_observation(obs, task.prompt)))[:min(replan_steps, limit - steps)]:
                    obs, *_ = env.step(np.clip(action, -1, 1))
                    steps += 1
                    if evaluator.step(env):
                        break
        result = evaluator.result()
        parts.append({"instruction": task.prompt, "task": task.name, "success": bool(result["success"]),
                      "failure": result["failure"], "steps": result["steps"]})
        if not result["success"]:
            break
    completed = sum(part["success"] for part in parts)
    return {"seed": int(seed), "kind": "game", "completed": completed, "parts": parts,
            "failure": None if parts[-1]["success"] else f"{parts[-1]['task']}: {parts[-1]['failure']}"}


def compose(env, seed, infer, replan_steps=5, seconds=30.):
    """"put the <colour> pawn on the discard zone": what happens to the pawn, the card and the others."""
    from board_env import DISCARD_CENTER, DISCARD_HALF_M, PAWNS
    from policy_io import policy_observation
    from rollout import begin
    from tasks import REST_S, REST_TOLERANCE_M
    obs, task, _, _ = begin(env, seed, "pick_piece")
    color = task.color
    instruction = f"put the {color} pawn on the discard zone"
    start = {name: env.pawn_position(name)[:2] for name in PAWNS}
    card_start = env.card_position()[:2]
    lifted = sealed = False
    anchor, timer, steps, done = None, 0., 0, False
    limit = round(seconds / env.control_timestep)

    def on_zone(xy):
        return bool(np.all(np.abs(xy - DISCARD_CENTER) <= DISCARD_HALF_M))

    while steps < limit and not done:
        for action in np.asarray(infer(policy_observation(obs, instruction)))[:min(replan_steps, limit - steps)]:
            obs, *_ = env.step(np.clip(action, -1, 1))
            steps += 1
            position = env.pawn_position(color)
            lifted |= env.pawn_grasped(color) and env.pawn_clearance(color) > .01
            sealed |= bool(env.vacuum.attached)
            resting = (on_zone(position[:2]) and env.pawn_clearance(color) < .002 and env.pawn_tilt_degrees(color) < 10
                       and not env.tool_touches(env.pawn_geom_ids[color]))
            if anchor is None or np.linalg.norm(position - anchor) > REST_TOLERANCE_M:
                anchor = position.copy()
            timer = timer + env.control_timestep if resting else 0.
            if timer >= REST_S:
                done = True
                break
    pawn, card = env.pawn_position(color)[:2], env.card_position()[:2]
    others = [name for name in PAWNS if name != color and np.linalg.norm(env.pawn_position(name)[:2] - start[name]) > MOVED_M]
    if done:
        outcome = "pawn put on the discard zone (as instructed)"
    elif on_zone(card) and np.linalg.norm(card - card_start) > MOVED_M:
        outcome = "put the card on the discard zone instead"
    elif np.linalg.norm(pawn - start[color]) > MOVED_M and env.square_of(pawn) is not None:
        outcome = "moved the instructed pawn to a board square"
    elif np.linalg.norm(pawn - start[color]) > MOVED_M:
        outcome = "moved the instructed pawn somewhere else" + (" (on the zone, not standing or still held)" if on_zone(pawn) else "")
    elif sealed or np.linalg.norm(card - card_start) > MOVED_M:
        outcome = "handled the card, did not deliver it"
    elif others:
        outcome = "moved a different pawn"
    elif lifted:
        outcome = "lifted the instructed pawn and put it back"
    else:
        outcome = "moved nothing"
    return {"seed": int(seed), "kind": "compose", "instruction": instruction, "success": bool(done), "outcome": outcome,
            "lifted_instructed_pawn": bool(lifted), "sealed_card": bool(sealed), "other_pawns_moved": others, "steps": steps}


def work(arguments):
    args, jobs = arguments
    from board_env import BoardEnv
    infer = None
    if args.policy == "remote":
        from eval_policy import connect
        client = connect(args.host, args.port)
        infer = lambda observation: client.infer(observation)["actions"]  # noqa: E731
    env, results = BoardEnv(0), []
    try:
        for kind, seed in jobs:
            result = play_game(env, seed, infer) if kind == "game" else compose(env, seed, infer)
            if result is not None:
                results.append(result)
                print(json.dumps({key: result.get(key) for key in ("kind", "seed", "completed", "failure", "outcome")}), flush=True)
    finally:
        env.close()
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", choices=["remote", "expert"], default="remote")
    parser.add_argument("--tests", nargs="+", choices=["game", "compose"], default=["game", "compose"])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--seed-start", type=int, default=70000)
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--label", default="")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tests = [test for test in args.tests if not (test == "compose" and args.policy == "expert")]
    jobs = [(kind, seed) for kind in tests for seed in range(args.seed_start, args.seed_start + args.episodes)]
    with multiprocessing.get_context("spawn").Pool(args.workers) as pool:
        results = sum(pool.map(work, [(args, jobs[worker::args.workers]) for worker in range(args.workers)]), [])
    results.sort(key=lambda result: (result["kind"], result["seed"]))
    report = {"policy": args.policy, "label": args.label, "results": results}
    name = args.label or args.policy
    games = [result for result in results if result["kind"] == "game"]
    if games:
        survival = [sum(game["completed"] >= step for game in games) for step in range(1, GAME_STEPS + 1)]
        report["game"] = {"games": len(games), "survived_instruction": survival,
                          "failures": dict(Counter(game["failure"] for game in games if game["failure"]))}
        print(f"GAME {name}: {len(games)} games; still going after instruction 1..{GAME_STEPS}: {survival}")
        print(f"GAME {name}: three in a row {survival[2]}/{len(games)}, all {GAME_STEPS} instructions {survival[-1]}/{len(games)}; "
              f"first failures {report['game']['failures']}")
    composed = [result for result in results if result["kind"] == "compose"]
    if composed:
        report["compose"] = {"trials": len(composed), "outcomes": dict(Counter(result["outcome"] for result in composed))}
        print(f"COMPOSE {name}: {len(composed)} trials; {report['compose']['outcomes']}")
    (args.output_dir / "results.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
