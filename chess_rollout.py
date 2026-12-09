"""Run chains of tasks on the chess-and-cards table: the scripted expert (optionally recorded) or any policy.

A chain is one scene and one to eight instructions with no reset between them, so every
instruction after the first starts from wherever the last one left the table and the tool.
Everything about a chain follows from its scene seed: the scene, the kinds of task, each
task's instance, the expert's small variations, the execution noise and the start pose.
"""
import numpy as np

from chess_experts import expert_for, perturb_start
from experts import JAWS_DOWN
from chess_tasks import TASKS, Evaluator, sample_task
from policy_io import policy_observation

SETTLE_STEPS = 4            # tool open, no motion, before every chain
QUIET_PHASES = ("contact", "grasp", "release", "hold", "done", "reorient")
FINE_PHASES = ("descend", "lower")          # the policy must learn to correct small errors here, so these keep half the noise
NOISE_SIGMA, QUIET_SCALE, FINE_SCALE = (.04, .14), .2, .5   # execution noise in action units, and its share near contact
OPEN = [0.] * 6 + [-1.]
TASK_WEIGHTS = {"move": .26, "remove": .10, "place": .10, "capture": .16, "deal": .10, "discard": .09, "move_card": .10, "return_card": .09}
MAX_CHAIN = 8
TRACE_EVERY = 4             # steps between recorded tool positions in policy rollouts
FINGERPRINT_SEED = 12345


def begin(env, seed, **scene):
    """Reset to the seed's scene (see ChessEnv.reset_to for `scene`) and let it settle."""
    obs = env.reset_to(seed, **scene)
    for _ in range(SETTLE_STEPS):
        obs, *_ = env.step(OPEN)
    return obs


def chain_plan(seed, max_length=MAX_CHAIN, length=None):
    """The kinds of task for this seed's chain: one to `max_length` of them, or exactly `length`."""
    rng = np.random.default_rng([seed, 2718])
    length = int(rng.integers(1, max_length + 1)) if length is None else length
    return [str(name) for name in rng.choice(list(TASK_WEIGHTS), size=length, p=list(TASK_WEIGHTS.values()))]


def variation(seed, clean_fraction=.3, start_fraction=.85):
    """Whether this seed's chain gets execution noise, and whether it begins from a random tool pose."""
    rng = np.random.default_rng([seed, 31337])
    return {"noise": bool(rng.random() >= clean_fraction), "perturb": bool(rng.random() < start_fraction)}


def task_for(env, seed, index, name, split="train", fallback=False):
    """Instance of task `name` for position `index` of the seed's chain, in the scene as it is now.

    The instance depends only on (seed, index, name) and the scene. With `fallback`, another
    kind of task is used when the scene offers no instance of `name`. None if there is none.
    """
    rng = np.random.default_rng([seed, 7919, index])
    names = [name] + ([str(other) for other in rng.permutation(TASKS) if other != name] if fallback else [])
    for candidate in names:
        task = sample_task(candidate, env, np.random.default_rng([seed, 7919, index, TASKS.index(candidate)]), split)
        if task is not None:
            return task
    return None


def move_to_start(env, seed):
    """Unrecorded move to the seed's random start pose. Returns the executed actions and the last observation."""
    executed, obs = [], None
    for action, _ in perturb_start(env, np.random.default_rng([seed, 15485863])):
        obs, *_ = env.step(action)
        executed.append(np.asarray(action, dtype=np.float32))
    return executed, obs


def run_expert_chain(env, seed, names=None, record=False, noise=False, perturb=False, split="train", fallback=True, scene=None, mishaps=0.):
    """The scripted expert on this seed's chain: a list of (result, episode), one per task."""
    return list(iter_expert_chain(env, seed, names, record, noise, perturb, split, fallback, scene, mishaps))


def iter_expert_chain(env, seed, names=None, record=False, noise=False, perturb=False, split="train", fallback=True, scene=None,
                      mishaps=0.):
    """Yields (result, episode) for each task of this seed's chain as it ends, stopping at the first failure.

    With `noise`, correlated noise is added to the executed motion while the recorded label
    stays the expert's own action for the state it was in (DART-style), so the data contains
    recoveries from small deviations. `perturb` adds an unrecorded move to a random start pose.
    `mishaps` is the share of piece moves that begin with an unrecorded missed grasp, so the
    recorded episode starts with the jaws closed on nothing next to the piece.

    An episode's `setup_executed` holds everything executed since the reset before its first
    recorded frame (earlier tasks included), so any episode can be replayed from its seed.
    """
    obs = begin(env, seed, **(scene or {}))
    names = chain_plan(seed) if names is None else names
    rng = np.random.default_rng([seed, 104729])
    sigma = rng.uniform(*NOISE_SIGMA) if noise else 0.
    wander = np.zeros(6)
    history = []
    if perturb:
        history, obs = move_to_start(env, seed)
    for index, name in enumerate(names):
        task = task_for(env, seed, index, name, split, fallback)
        if task is None:
            break
        evaluator = Evaluator(env, task)
        limit = round(task.time_limit_s / env.control_timestep)
        frames = {key: [] for key in ("image", "wrist_image", "pad_image", "state", "actions", "executed")}
        phases, setup, staged = [], list(history), 0
        for action, phase in expert_for(env, task, rng, mishaps=mishaps):
            if len(phases) >= limit:
                break
            if phase is None and not phases:   # a staged mishap before the first recorded frame: run it, do not record it
                obs, *_ = env.step(action)
                history.append(action)
                setup.append(action)
                staged += 1
                evaluator.step(env)
                continue
            scale = np.r_[np.ones(3), .3 * np.ones(3)] * (QUIET_SCALE if phase in QUIET_PHASES else FINE_SCALE if phase in FINE_PHASES else 1.)
            wander = .8 * wander + .6 * sigma * rng.standard_normal(6)
            executed = np.clip(action + np.r_[wander * scale, 0.], -1, 1).astype(np.float32)
            if record:
                inputs = policy_observation(obs, task.prompt)
                for key in ("image", "wrist_image", "pad_image", "state"):
                    frames[key].append(inputs[f"observation/{key}"])
                frames["actions"].append(action)
                frames["executed"].append(executed)
            phases.append(phase)
            obs, *_ = env.step(executed)
            history.append(executed)
            evaluator.step(env)
        result = {"seed": int(seed), "task": task.to_json(), "task_name": task.name, **evaluator.result(), "noise_sigma": float(sigma),
                  "perturbed_start": bool(perturb), "frames": len(phases), "staged_mishap_steps": staged, "segment": index, "chain": list(names),
                  "pieces": len(env.pieces()), "cards": len(env.cards())}
        episode = None
        if record:
            episode = {key: np.asarray(value) for key, value in frames.items()}
            episode["setup_executed"] = np.asarray(setup, dtype=np.float32).reshape(-1, 7)
            episode["phases"] = np.asarray(phases)
            episode["prompt"] = np.asarray(task.prompt)
        yield result, episode
        if not result["success"]:
            break


def jaw_turn_degrees(env):
    """The tool's turn about the vertical from the jaws-down pose (the expert's `yaw`), in whole degrees."""
    turn = env.vacuum.rotation @ JAWS_DOWN.T
    return round(float(np.degrees(np.arctan2(turn[1, 0], turn[0, 0]))))


def run_policy_chain(env, seed, names, infer, replan_steps=5, perturb=False, split="train", fallback=False, scene=None, on_step=None):
    """Closed loop: `infer(observation) -> (N, 7)` actions, the first `replan_steps` executed.

    Each task runs until it succeeds, its time limit passes, or the policy disturbs another
    object (which cannot be undone); the chain stops at the first failure. Returns the
    per-task results (empty if the scene offers no instance of the first task). Each result
    also holds where the pieces stood when the task began (`pieces_at_start_mm`, xy) and the
    path of the point between the jaws (`tool_path_mm`: x, y, z, tool command > 0, and the
    jaws' turn about the vertical in degrees).
    """
    obs = begin(env, seed, **(scene or {}))
    if perturb:
        obs = move_to_start(env, seed)[1] or obs
    parts, total = [], 0
    for index, name in enumerate(names):
        task = task_for(env, seed, index, name, split, fallback)
        if task is None:
            break
        evaluator = Evaluator(env, task)
        limit, steps, done = round(task.time_limit_s / env.control_timestep), 0, False
        # Where everything stood and where the tool then went, to tell a wrong target from an imprecise one.
        start = {name: [round(1000 * float(value)) for value in env.piece_position(name)[:2]] for name in env.pieces()}
        path = []
        while steps < limit and not done:
            actions = np.asarray(infer(policy_observation(obs, task.prompt)))
            if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
                raise ValueError(f"Policy returned invalid actions with shape {actions.shape}")
            for action in actions[:min(replan_steps, limit - steps)]:
                obs, *_ = env.step(np.clip(action, -1, 1))
                if steps % TRACE_EVERY == 0:
                    path.append([round(1000 * float(value)) for value in env.jaw_position()] + [int(action[6] > 0), jaw_turn_degrees(env)])
                steps += 1
                total += 1
                done = evaluator.step(env) or evaluator.disturbed()
                if on_step is not None:
                    on_step(obs, total, task)
                if done:
                    break
        parts.append({"seed": int(seed), "task": task.to_json(), "task_name": task.name, **evaluator.result(), "segment": index,
                      "perturbed_start": bool(perturb), "pieces": len(env.pieces()), "cards": len(env.cards()),
                      "pieces_at_start_mm": start, "tool_path_mm": path})
        if not parts[-1]["success"]:
            break
    return parts


def reference_frames(env):
    """The three policy images of one fixed scene, to verify two machines render the same pixels."""
    inputs = policy_observation(begin(env, FINGERPRINT_SEED, pieces=32, home=1., on_tray=0, cards=6), "")
    return {key: inputs[f"observation/{key}"] for key in ("image", "wrist_image", "pad_image")}


def compare_reference(env, path):
    """Mean absolute pixel difference (0-255) per camera between this machine's render and a saved one."""
    current = reference_frames(env)
    with np.load(path) as saved:
        return {key: float(np.abs(current[key].astype(np.int16) - saved[key].astype(np.int16)).mean()) for key in current}
