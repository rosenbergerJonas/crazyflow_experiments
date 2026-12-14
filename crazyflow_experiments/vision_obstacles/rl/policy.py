"""Runs, checkpoints and trained policies of the RL runs on the vision task.

Every training call gets a run ID, the next free number among the runs of its actor type and the
name it was started with, e.g. `003_heading`. The checkpoints of seed s are
`saves/vision_obstacles/rl/<actor>/<run>/s<s>.ckpt` and `s<s>_best.ckpt`, written by safe_reach's
`save_checkpoint` with the configuration, run ID, wandb run and git commit; the training history and
evaluations go to `results/vision_obstacles/rl/<actor>/<run>/`. State and vision runs are numbered
and stored apart.

The settings of a training sweep (`sweep_train.py`) are found as `<sweep>/<setting>`. The sweep's
results folder `results/vision_obstacles/rl/sweeps/<sweep>/` lists their runs in `runs.toml` as
`<actor>/<run>`: a published sweep trains every setting as a numbered run, an unpublished one into
the run `sweeps/<sweep>/<setting>` of its actor.

A trained state policy can label actions for another policy as an expert, see `make_expert`, and
teach the DAgger training of `vision/train.py`, see `make_teacher` and `dagger.py`.
"""

from __future__ import annotations

import fcntl
import pickle
import re
from typing import TYPE_CHECKING, Callable

import jax
import toml

from crazyflow_experiments.vision_obstacles.rl import MODEL_DIR, RECORDINGS_DIR
from crazyflow_experiments.vision_obstacles.rl.agent import create_agent
from crazyflow_experiments.vision_obstacles.rl.config import Config, override
from crazyflow_experiments.vision_obstacles.rl.envs import state_obs

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from jax import Array

    from crazyflow_experiments.core.agents.ppo_agent import Agent
    from crazyflow_experiments.core.envs.wrappers import ActionHistory
    from crazyflow_experiments.vision.train import Labeler

RUN_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
RUN_ID = re.compile(rf"(\d{{3,}})_({RUN_NAME})")


# region Runs
def new_run(actor: str, name: str) -> str:
    """Claim the next run number of the actor type under a file lock and create the run folder."""
    if not re.fullmatch(RUN_NAME, name):
        raise ValueError(f"Run names consist of letters, digits, '_', '.' and '-', got {name!r}")
    folder = MODEL_DIR / actor
    folder.mkdir(parents=True, exist_ok=True)
    with open(folder / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # Released when the file closes
        numbers = [int(match.group(1)) for match in _run_ids(actor)]
        run = f"{max(numbers, default=0) + 1:03d}_{name}"
        (folder / run).mkdir()
    return run


def find_run(actor: str, run: int | str) -> str:
    """Resolve a run of the actor type by its number, e.g. 3 or "003", ID or `<sweep>/<setting>`."""
    if "/" in str(run):
        return _find_sweep_run(actor, str(run))
    if str(run).isdigit():
        matches = [m.group(0) for m in _run_ids(actor) if int(m.group(1)) == int(run)]
    else:
        matches = [m.group(0) for m in _run_ids(actor) if m.group(0) == run]
    if len(matches) != 1:
        raise FileNotFoundError(f"{len(matches)} runs {run!r} in {MODEL_DIR / actor}: {matches}")
    return matches[0]


def run_dir(actor: str, run: str) -> Path:
    """Checkpoint folder of a run."""
    return MODEL_DIR / actor / run


def checkpoint_path(
    actor: str, run: str, seed: int, best: bool = False, step: int | None = None
) -> Path:
    """Checkpoint of one seed of a run: the final one, the best one, or the one at `step`.

    The intermediate checkpoints of `checkpoints.interval` are named by their environment steps,
    e.g. `s0_10M.ckpt`.
    """
    if step is not None:
        return run_dir(actor, run) / f"s{seed}_{step / 1e6:g}M.ckpt"
    return run_dir(actor, run) / f"s{seed}{'_best' if best else ''}.ckpt"


def results_dir(actor: str, run: str) -> Path:
    """Folder of a run's training history and evaluations, created on first use."""
    path = RECORDINGS_DIR / actor / run
    path.mkdir(parents=True, exist_ok=True)
    return path


def sweep_dir(sweep: str) -> Path:
    """Results folder of a training sweep, e.g. `results/vision_obstacles/rl/sweeps/weights/`."""
    return RECORDINGS_DIR / "sweeps" / sweep


def _find_sweep_run(actor: str, run: str) -> str:
    """Run ID of `<sweep>/<setting>` or of `sweeps/<sweep>/<setting>`, a run of the actor type."""
    parts = run.removeprefix("sweeps/").split("/")
    if len(parts) != 2:
        raise ValueError(f"A sweep run is given as <sweep>/<setting>, got {run!r}")
    sweep, setting = parts
    path = sweep_dir(sweep) / "runs.toml"
    table = toml.load(path) if path.is_file() else {}
    if setting not in table:
        raise FileNotFoundError(f"No setting {setting!r} in {path}")
    owner, _, run_id = table[setting].partition("/")
    if owner != actor:
        raise ValueError(f"{sweep}/{setting} is a run of the {owner} actor, not of {actor}")
    return run_id


def _run_ids(actor: str) -> list[re.Match]:
    folder = MODEL_DIR / actor
    if not folder.is_dir():
        return []
    return [m for p in folder.iterdir() if p.is_dir() and (m := RUN_ID.fullmatch(p.name))]


# region Policies
def load_policy(
    run: int | str,
    seed: int = 0,
    best: bool = False,
    actor: str = "state",
    overrides: Mapping | None = None,
    step: int | None = None,
) -> tuple[Config, Agent, dict]:
    """Load a trained policy with the configuration it was trained with.

    Args:
        run: Number or ID of the run.
        seed: Training seed.
        best: The checkpoint of the best evaluation instead of the final one.
        actor: Actor type of the run.
        overrides: Dotted keys that change the training configuration, e.g. for an evaluation.
        step: The intermediate checkpoint at this many environment steps instead, e.g. 10_000_000.

    Returns:
        The configuration, the agent with the trained parameters and the checkpoint.
    """
    path = checkpoint_path(actor, find_run(actor, run), seed, best, step)
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    config = override(checkpoint["config"], overrides)
    agent = create_agent(jax.random.key(0), config)
    agent = agent.replace(
        actor_states=agent.actor_states.replace(params=checkpoint["actor"]),
        critic_states=agent.critic_states.replace(params=checkpoint["critic"]),
    )
    return config, agent, checkpoint


def make_expert(
    run: int | str, seed: int = 0, best: bool = True
) -> tuple[Config, Callable[[dict[str, Array], Array], Array]]:
    """A trained state policy as an expert that labels the action of any simulated state.

    Args:
        run: Number or ID of the state run.
        seed: Training seed.
        best: The checkpoint of the best evaluation instead of the final one.

    Returns:
        The configuration and a function of a state dict (`pos`, `quat`, `vel`, `ang_vel`, `goal`,
        as `VisionObstacleEnv` reports it in `info["final"]`) and the last command in [-1, 1] that
        returns the deterministic action in [-1, 1] of the vision task's action space.
    """
    config, agent, _ = load_policy(run, seed, best, actor="state")
    params = agent.actor_states.params

    def expert(state: dict[str, Array], last_action: Array) -> Array:
        return agent.mean_action(params, state_obs(state, last_action))

    return config, jax.jit(expert)


def make_teacher(run: int | str, seed: int = 0, best: bool = False) -> Labeler:
    """A trained state policy as the labeler of the DAgger training of `vision/train.py`.

    It labels from the true state below the wrappers and the last command flown, the newest of the
    observation's command history, which is zero after a reset as in the state task. Its labels are
    not rate limited as the analytic expert's are, since the state policy was trained without that.

    Args:
        run: Number or ID of the state run.
        seed: Training seed.
        best: The checkpoint of the best evaluation instead of the final one.
    """
    _, expert = make_expert(run, seed, best)

    def label(env: ActionHistory, obs: dict[str, Array], previous: Array, fresh: Array) -> Array:
        world = env.unwrapped
        states = world.data.states
        state = {k: getattr(states, k)[:, 0, :] for k in ("pos", "quat", "vel", "ang_vel")}
        last = obs["actions"][:, : previous.shape[-1]]  # Newest first
        return expert(state | {"goal": world.goal_pos}, last)

    return label
