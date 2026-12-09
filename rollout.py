"""Run one episode: a scripted expert (optionally recorded) or any policy, scored by the evaluator."""
import numpy as np

from experts import expert_for, perturb_start
from policy_io import policy_observation
from tasks import Evaluator, sample_task

SETTLE_STEPS = 4            # tool open, no motion, before every episode
QUIET_PHASES = ("descend", "contact", "lower", "grasp", "release", "hold", "done", "reorient")
OPEN = [0.] * 6 + [-1.]


def begin(env, seed, task_name, probe=None):
    """Reset to the seed's scene and choose the seed's task instance (None if the scene has no valid one).

    Returns the observation, the task, the task rng and the instruction for the policy. A
    `probe` (see probes.py) may change the scene, its appearance or the instruction.
    """
    obs = env.reset_to(seed)
    if probe is not None:
        probe.prepare(env, seed)
    for _ in range(SETTLE_STEPS):
        obs, *_ = env.step(OPEN)
    if probe is not None and probe.start:
        for action, _ in perturb_start(env, np.random.default_rng([seed, 15485863]), "any"):
            obs, *_ = env.step(action)
    rng = np.random.default_rng([seed, 7919])
    task = sample_task(task_name, env, rng)
    if task is None or probe is None:
        return obs, task, rng, None if task is None else task.prompt
    instruction = probe.instruction(env, task)
    if probe.retarget:
        obs, *_ = env.step(OPEN)  # render the change made for this task
    return obs, task, rng, instruction


def run_expert(env, seed, task_name, record=False, noise=False, perturb=False, probe=None, starts="pad"):
    """One task per scene. Returns None if the seed has no valid task instance, else (result, episode)."""
    chain = run_expert_chain(env, seed, [task_name], record, noise, perturb, probe, starts)
    return chain[0] if chain else None


def run_expert_chain(env, seed, task_names, record=False, noise=False, perturb=False, probe=None, starts="pad"):
    """Several tasks in one scene with no reset between them; one (result, episode) per task.

    Each task starts where the previous one ended, so the data shows a new instruction arriving
    in an end-of-task pose. The chain stops at the first failure or when a task has no valid
    instance. Returns an empty list if the first task has none.

    With `noise`, correlated noise is added to the executed motion while the recorded label
    stays the expert's own action for the state it was in (DART-style), so the data contains
    recoveries from small deviations. `perturb` adds an unrecorded move to a random start pose
    (`starts`: see experts.perturb_start) before the first task.

    An episode's `setup_executed` holds everything executed since the reset before its first
    recorded frame (earlier tasks included), so any episode can be replayed from its seed.
    """
    obs, task, rng, _ = begin(env, seed, task_names[0], probe)
    sigma = rng.uniform(.05, .2) if noise else 0.
    wander = np.zeros(6)
    history, chain = [], []
    for index, name in enumerate(task_names):
        if index:
            task = sample_task(name, env, rng)
        if task is None:
            break
        evaluator = None
        limit = round(task.time_limit_s / env.control_timestep)
        frames = {key: [] for key in ("image", "wrist_image", "pad_image", "state", "actions", "executed")}
        phases, setup = [], list(history)
        for action, phase in expert_for(env, task, rng, perturb and index == 0, starts):
            scale = np.r_[np.ones(3), .3 * np.ones(3)] * (.25 if phase in QUIET_PHASES else 1.)
            wander = .8 * wander + .6 * sigma * rng.standard_normal(6)
            executed = np.clip(action + np.r_[wander * scale, 0.], -1, 1).astype(np.float32)
            if phase is None:
                setup.append(executed)
            else:
                if evaluator is None:
                    evaluator = Evaluator(env, task)  # scored from where the recorded motion starts
                if len(phases) >= limit:
                    break
                if record:
                    inputs = policy_observation(obs, task.prompt)
                    for key in ("image", "wrist_image", "pad_image", "state"):
                        frames[key].append(inputs[f"observation/{key}"])
                    frames["actions"].append(action)
                    frames["executed"].append(executed)
                phases.append(phase)
            obs, *_ = env.step(executed)
            history.append(executed)
            if phase is not None:
                evaluator.step(env)
        evaluator = evaluator or Evaluator(env, task)
        result = {"seed": int(seed), "task": task.to_json(), **evaluator.result(), "noise_sigma": float(sigma),
                  "perturbed_start": bool(perturb), "frames": len(phases), "segment": index, "chain": list(task_names)}
        episode = None
        if record:
            episode = {key: np.asarray(value) for key, value in frames.items()}
            episode["setup_executed"] = np.asarray(setup, dtype=np.float32).reshape(-1, 7)
            episode["phases"] = np.asarray(phases)
            episode["prompt"] = np.asarray(task.prompt)
        chain.append((result, episode))
        if not result["success"]:
            break
    return chain


def run_policy(env, seed, task_name, infer, replan_steps=5, prompt=None, on_step=None, score_tasks=(), probe=None):
    """Closed loop: `infer(observation) -> (N, 7)` actions, the first `replan_steps` executed.

    `prompt` overrides the instruction given to the policy (for prompt-swap controls); the
    episode is still scored against the seed's own task, plus any extra `score_tasks`.
    Stops at the first success of the instructed task or at its time limit.
    """
    obs, task, _, instruction = begin(env, seed, task_name, probe)
    if task is None:
        return None
    evaluators = {"task": Evaluator(env, task), **{t.prompt: Evaluator(env, t) for t in score_tasks}}
    instructed = prompt or instruction
    watched = evaluators.get(instructed, evaluators["task"]) if prompt else evaluators["task"]
    limit = round(task.time_limit_s / env.control_timestep)
    steps, done = 0, False
    while steps < limit and not done:
        actions = np.asarray(infer(policy_observation(obs, instructed)))
        if actions.ndim != 2 or actions.shape[1] != 7 or not np.isfinite(actions).all():
            raise ValueError(f"Policy returned invalid actions with shape {actions.shape}")
        for action in actions[:min(replan_steps, limit - steps)]:
            obs, *_ = env.step(np.clip(action, -1, 1))
            steps += 1
            for evaluator in evaluators.values():
                evaluator.step(env)
            if on_step is not None:
                on_step(obs, steps)
            if watched.stages["success"]:
                done = True
                break
    result = {"seed": int(seed), "task": task.to_json(), "instructed_prompt": instructed, **evaluators["task"].result()}
    if score_tasks:
        result["other_tasks"] = {name: e.result() for name, e in evaluators.items() if name != "task"}
    return result


def run_sequence(env, seed, task_names, infer=None, replan_steps=5, on_step=None):
    """Several tasks in one episode with no reset between them: each starts where the last ended.

    With `infer` the policy acts, otherwise the scripted expert. Each task gets its own time
    limit and evaluator; pawn tasks after the first use a pawn not yet used. The sequence stops
    at the first failure. Returns None if a task has no valid instance.
    """
    obs, task, rng, _ = begin(env, seed, task_names[0])
    parts, used = [], set()
    for index, name in enumerate(task_names):
        if index:
            for _ in range(50):
                task = sample_task(name, env, rng)
                if task is None or task.color is None or task.color not in used:
                    break
            else:
                task = None
        if task is None:
            return None
        used.add(task.color)
        evaluator = Evaluator(env, task)
        limit = round(task.time_limit_s / env.control_timestep)
        steps = 0
        if infer is None:
            for action, _ in expert_for(env, task, rng):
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
                    evaluator.step(env)
                    if on_step is not None:
                        on_step(obs, sum(part["steps"] for part in parts) + steps)
                    if evaluator.stages["success"]:
                        break
        parts.append({"task": task.to_json(), **evaluator.result()})
        if not parts[-1]["success"]:
            break
    return {"seed": int(seed), "sequence": list(task_names), "parts": parts,
            "completed": sum(part["success"] for part in parts), "success": len(parts) == len(task_names) and parts[-1]["success"],
            "failure": None if parts[-1]["success"] else f"task {len(parts)} ({parts[-1]['task']['name']}): {parts[-1]['failure']}"}


def wilson(successes, trials, z=1.96):
    """95% Wilson score interval for a success proportion."""
    if trials == 0:
        return (0., 1.)
    p, denominator = successes / trials, 1 + z * z / trials
    centre = (p + z * z / (2 * trials)) / denominator
    half = z * np.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
    return (max(0., centre - half), min(1., centre + half))


FINGERPRINT_SEED = 12345


def reference_frames(env):
    """The three policy images of one fixed scene, to verify two machines render the same pixels."""
    obs, *_ = begin(env, FINGERPRINT_SEED, "pick_card")
    inputs = policy_observation(obs, "")
    return {key: inputs[f"observation/{key}"] for key in ("image", "wrist_image", "pad_image")}


def renderer_name(env):
    """OpenGL vendor / renderer string of the offscreen context, e.g. an NVIDIA GPU or Mesa llvmpipe."""
    try:
        from OpenGL import GL
        env.sim._render_context_offscreen.gl_ctx.make_current()  # noqa: SLF001
        return " / ".join(GL.glGetString(name).decode() for name in (GL.GL_VENDOR, GL.GL_RENDERER))
    except Exception as error:  # noqa: BLE001 - diagnostic only
        return f"unknown ({type(error).__name__}: {error})"


def compare_reference(env, path):
    """Mean absolute pixel difference (0-255) per camera between this machine's render and a saved one."""
    current = reference_frames(env)
    with np.load(path) as saved:
        return {key: float(np.abs(current[key].astype(np.int16) - saved[key].astype(np.int16)).mean()) for key in current}
