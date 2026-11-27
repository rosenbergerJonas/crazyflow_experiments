"""Checkpoints of trained safe reach policies.

A checkpoint holds the parameters of actor and critic together with the complete configuration of
the run, so loading it rebuilds exactly the environment the policy was trained in. It also records
where it comes from: run ID, seed, training step, wandb run and git commit, and the metrics of its
evaluation.
"""

from __future__ import annotations

import pickle
import subprocess
from typing import TYPE_CHECKING, Any

import jax

from crazyflow_experiments.safe_reach.config import Config, override, upgrade
from crazyflow_experiments.safe_reach.ppo import make_agent
from crazyflow_experiments.safe_reach.runs import checkpoint_path, find_run
from crazyflow_experiments.utils.paths import REPO_ROOT

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import flax.struct as struct

    from crazyflow_experiments.core.agents.ppo_agent import Agent


def git_state() -> dict[str, Any]:
    """Commit of the checked out code and whether tracked files differ from it."""

    def git(*args: str) -> str:
        result = subprocess.run(
            ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True
        )
        return result.stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain", "-uno"))}


def save_checkpoint(path: Path, agent: Agent, config: Config, **meta: Any) -> None:
    """Write the agent's parameters with the configuration and metadata of the run.

    Args:
        path: File to write.
        agent: The trained agent.
        config: Configuration of the run.
        **meta: Further entries, e.g. run ID, seed, step, metrics and wandb run.
    """
    checkpoint = {
        "actor": agent.actor_states.params,
        "critic": agent.critic_states.params,
        "config": config.to_dict(),
        "git": git_state(),
        **meta,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(jax.device_get(checkpoint), f)


def load_checkpoint(
    run: int | str,
    seed: int = 0,
    best: bool = False,
    overrides: dict | None = None,
    overlays: str | Sequence[str] = (),
) -> tuple[Config, dict]:
    """Load a checkpoint and the configuration it was trained with.

    Args:
        run: Number or ID of the run.
        seed: Training seed of the checkpoint.
        best: Load the checkpoint of the best evaluation instead of the final one.
        overrides: Dotted keys that change the training configuration, e.g. to evaluate the policy
            among more obstacles. Without them, the policy runs in its training environment.
        overlays: Overlays merged over the training configuration before the overrides, e.g.
            "filter_o3" to fly the policy with that filter.

    Returns:
        The configuration and the checkpoint.
    """
    path = checkpoint_path(find_run(run), seed, best)
    if not path.is_file():
        raise FileNotFoundError(f"No checkpoint at {path}")
    with open(path, "rb") as f:
        checkpoint = pickle.load(f)
    trained = Config.from_dict(upgrade(checkpoint["config"]))  # Keys added since are filled in
    return override(trained, overrides, overlays), checkpoint


def restore_agent(checkpoint: dict, config: Config, env: struct.PyTreeNode) -> Agent:
    """Rebuild the agent of a checkpoint for the observation and action spaces of `env`."""
    obs_dim = env.single_observation_space.shape[0]
    act_dim = env.single_action_space.shape[0]
    agent = make_agent(jax.random.key(0), obs_dim, act_dim, config)
    return agent.replace(
        actor_states=agent.actor_states.replace(params=checkpoint["actor"]),
        critic_states=agent.critic_states.replace(params=checkpoint["critic"]),
    )
