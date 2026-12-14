"""Train policies of the vision task with PPO.

The algorithm is safe_reach's (`safe_reach/ppo.py`): compiled chunks of `train.log_interval`
iterations, logged per iteration to wandb and to `results/vision_obstacles/rl/<actor>/<run>/
train_s<seed>.parquet`. Every `train.eval_interval` steps the deterministic policy flies the first
episode of `train.eval_episodes` worlds with the episode seed 0, the start and goal draws of the
DAgger baseline's evaluation, scored as `vision/train.py` scores it, and the checkpoint with the
best evaluation is kept next to the final one, and with `checkpoints.interval` one every that many
steps. With `checkpoints.init` every seed starts from the weights of that run's seed instead of
fresh ones, for fine-tuning; the optimizers start fresh. The evaluation also reports the angle
between the camera axis and the flight direction above `reward.heading.speed_low`, the return of
the first episode with its reward terms, and the speed.

The actor type picks the agent of `agent.py`. The vision actor (overlay `vision`) adds its state
head's errors to the losses (`losses/state_*`) and the gradient norms of the policy loss and the
state loss on the image encoder (`losses/grad_shared_policy`, `losses/grad_shared_aux`).

Every actor type has its own wandb project, `vision-obstacles-rl-<actor>`, as it has its own run
numbers and folders. A run is logged as `<run>_s<seed>` in the group `<run>`.

Run with
    pixi run -e vision python crazyflow_experiments/vision_obstacles/rl/train.py --name <name>
        [--overlays <overlay or [overlays]>] [--seeds <seed or [seeds]>] [--<config key> <value>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import functools
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fire
import jax
import jax.numpy as jp
import numpy as np
import toml
import wandb

from crazyflow_experiments.safe_reach.policy import save_checkpoint
from crazyflow_experiments.safe_reach.ppo import make_train_chunk
from crazyflow_experiments.safe_reach.train import iteration_logs, write_history
from crazyflow_experiments.utils.paths import RESULTS_DIR
from crazyflow_experiments.vision import train as vision_train
from crazyflow_experiments.vision_obstacles.rl.agent import create_agent
from crazyflow_experiments.vision_obstacles.rl.config import Config, load_config
from crazyflow_experiments.vision_obstacles.rl.envs import STATE_DIM, heading_error, make_env
from crazyflow_experiments.vision_obstacles.rl.policy import (
    checkpoint_path,
    load_policy,
    new_run,
    results_dir,
    run_dir,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    import flax.struct as struct

    from crazyflow_experiments.core.agents.ppo_agent import Agent

logger = logging.getLogger(__name__)

WANDB_PROJECT = "vision-obstacles-rl-{actor}"
EVAL_SEED = 0  # The episodes of the DAgger baseline's evaluation (results/notes, M0)
FREQ = 50  # Control frequency of the vision task in Hz


# region Evaluation
def evaluate(
    env: struct.PyTreeNode, agent: Agent, params: dict, config: Config, seed: int = EVAL_SEED
) -> dict:
    """Fly the deterministic policy and score the first episode of every world.

    Args:
        env: Environment with one world per episode.
        agent: Agent of the policy.
        params: Parameters of the actor.
        config: Configuration of the run.
        seed: Episode seed, the start and goal draws; training evaluates on `EVAL_SEED`.

    Returns:
        The metrics of `vision/train.py:score`; the heading angle in deg (mean and 90th
        percentile) over the steps of the first episodes above `reward.heading.speed_low`; the
        undiscounted return of the first episode and its sum per reward term, averaged over the
        worlds; the mean and the mean peak speed of the first episodes in m/s.
    """
    steps = round(config.env.episode_time * FREQ)
    rollout, heading, horizontal, reward, terms = jax.device_get(
        _rollout(env, agent, params, steps, seed)
    )
    summary = vision_train.score(rollout, config.env.goal_radius)
    summary.pop("label error")  # No expert labels here
    done = rollout.terminated | rollout.truncated
    end = np.where(done.any(axis=0), np.argmax(done, axis=0), done.shape[0] - 1)
    first = np.arange(done.shape[0])[:, None] <= end  # Steps of the first episode
    # Where the heading term starts, below it the flight direction is not defined well enough
    angles = np.degrees(heading[first & (horizontal > config.reward.heading.speed_low)])
    summary["heading mean"] = float(angles.mean()) if angles.size else float("nan")
    summary["heading p90"] = float(np.percentile(angles, 90)) if angles.size else float("nan")
    summary["return"] = float((reward * first).sum(axis=0).mean())
    summary |= {f"reward/{k}": float((v * first).sum(axis=0).mean()) for k, v in terms.items()}
    summary["speed mean"] = float(rollout.speed[first].mean())
    summary["speed peak"] = float(np.where(first, rollout.speed, 0.0).max(axis=0).mean())
    return summary


@functools.partial(jax.jit, static_argnames=("steps", "seed"))
def _rollout(env: struct.PyTreeNode, agent: Agent, params: dict, steps: int, seed: int) -> tuple:
    """Deterministic rollout from an episode seed, recording what the scoring needs."""

    def step(carry: tuple, _: None) -> tuple:
        env, obs = carry
        inner = env.unwrapped
        pos, vel = inner.data.states.pos[:, 0, :], inner.data.states.vel[:, 0, :]
        distance = jp.linalg.norm(pos - inner.goal_pos, axis=-1)  # Before the step, as in score
        speed = jp.linalg.norm(vel, axis=-1)
        action = agent.mean_action(params, obs)
        env, (obs, reward, terminated, truncated, info) = env.step(env, action)
        final = info["final"]
        record = vision_train.Rollout(
            jp.zeros_like(distance), info["success"], terminated, truncated, distance, speed
        )
        heading = heading_error(final["quat"], final["vel"])
        horizontal = jp.linalg.norm(final["vel"][:, :2], axis=-1)
        return (env, obs), (record, heading, horizontal, reward, info["reward_terms"])

    env, (obs, _) = env.reset(env, seed=seed)
    _, records = jax.lax.scan(step, (env, obs), length=steps)
    return records


def better(summary: dict, best: dict | None) -> bool:
    """Whether an evaluation beats the best one so far: more successes, then fewer crashes."""
    if best is None:
        return True
    return (summary["success"], -summary["crashed"]) > (best["success"], -best["crashed"])


# region Training
def start_from(agent: Agent, config: Config, seed: int) -> Agent:
    """Give the fresh agent the actor and critic weights of `checkpoints.init`, of the same seed.

    The optimizers keep their fresh state, so the learning rate follows this run's schedule.

    Raises:
        ValueError: If the checkpoint's networks differ from this run's.
    """
    step = config.checkpoints.init_step or None
    _, parent, _ = load_policy(config.checkpoints.init, seed, actor=config.actor, step=step)

    def shapes(a: Agent) -> Any:
        return jax.tree.map(jp.shape, (a.actor_states.params, a.critic_states.params))

    if shapes(parent) != shapes(agent):
        raise ValueError(f"checkpoints.init {config.checkpoints.init} has other networks")
    return agent.replace(
        actor_states=agent.actor_states.replace(params=parent.actor_states.params),
        critic_states=agent.critic_states.replace(params=parent.critic_states.params),
    )


def train_seed(
    config: Config,
    run: str,
    seed: int,
    env: struct.PyTreeNode,
    eval_env: struct.PyTreeNode,
    template: Agent,
    train_chunk: Any,
    wandb_run: Any,
) -> dict:
    """Train the policy of one seed and save its final and best checkpoint.

    Returns:
        The summary of the last evaluation.
    """
    train, actor = config.train, config.actor
    key, init_key = jax.random.split(jax.random.key(seed))
    agent = template.reinit(init_key, STATE_DIM)
    if config.checkpoints.init:
        agent = start_from(agent, config, seed)
    env, (obs, _) = env.reset(env, seed=seed)
    # Committing the start state to the device keeps the second chunk from compiling again
    env, agent, obs, episode_return, key = jax.device_put(
        (env, agent, obs, jp.zeros(train.num_envs), key), jax.devices(train.device)[0]
    )
    meta = {"run": run, "seed": seed}  # The actor type is in the config, "actor" holds the params
    if wandb_run is not None:
        meta["wandb"] = {"id": wandb_run.id, "url": wandb_run.url}
    updates_per_chunk = train.log_interval * config.ppo.update_epochs * config.ppo.num_minibatches
    best, summary, history = None, None, []
    begin = time.perf_counter()

    for chunk in range(train.num_chunks):
        start = time.perf_counter()
        carry, metrics = train_chunk(env, agent, obs, episode_return, key)
        env, agent, obs, episode_return, key = carry
        metrics = jax.device_get(metrics)
        duration = time.perf_counter() - start
        logs = iteration_logs(metrics, config, chunk * updates_per_chunk)
        step = (chunk + 1) * train.chunk_steps
        for i, log in enumerate(logs):
            # What safe_reach calls a crash on the ground is leaving the flyable box here
            log = {k.replace("crash_ground", "crash_bounds"): v for k, v in log.items()}
            wall = start - begin + duration * (i + 1) / len(logs)
            row_step = chunk * train.chunk_steps + (i + 1) * train.batch_size
            history.append({"step": row_step, "time": wall} | log)
        if wandb_run is not None:
            for row in history[-len(logs) :]:
                values = {k: v for k, v in row.items() if k not in ("step", "time")}
                wandb_run.log(values, step=row["step"])
            wandb_run.log({"charts/steps_per_second": train.chunk_steps / duration}, step=step)
        last = history[-1]
        logger.info(
            f"seed {seed} step {step:>11,d}  return {last.get('episode/return', np.nan):7.1f}  "
            f"crash {last.get('episode/crash', np.nan):6.1%}  "
            f"reached {last.get('episode/reached', np.nan):6.1%}  "
            f"{train.chunk_steps / duration:,.0f} steps/s"
        )

        interval = config.checkpoints.interval
        if interval and step // interval > (step - train.chunk_steps) // interval:
            kept = step // interval * interval  # Named by the multiple of the interval it passed
            path = checkpoint_path(actor, run, seed, step=kept)
            save_checkpoint(path, agent, config, step=step, **meta)

        if (chunk + 1) % train.eval_every and chunk + 1 < train.num_chunks:
            continue
        summary = evaluate(eval_env, agent, agent.actor_states.params, config)
        history[-1] |= {f"eval/{k}": v for k, v in summary.items()}
        if wandb_run is not None:
            wandb_run.log({f"eval/{k}": v for k, v in summary.items()}, step=step)
        logger.info(
            f"seed {seed} eval: success {summary['success']:.1%}, crash {summary['crashed']:.1%}, "
            f"steps to success {summary['steps to success']:.0f}, "
            f"heading {summary['heading mean']:.0f} deg"
        )
        if better(summary, best):
            best = summary
            path = checkpoint_path(actor, run, seed, best=True)
            save_checkpoint(path, agent, config, step=step, metrics=summary, **meta)

    write_history(history, results_dir(actor, run) / f"train_s{seed}.parquet")
    path = checkpoint_path(actor, run, seed)
    save_checkpoint(path, agent, config, step=step, metrics=summary, **meta)
    return summary


def main(
    name: str = "base",
    overlays: str | Sequence[str] = (),
    seeds: int | Sequence[int] = (0,),
    wandb_enabled: bool = True,
    run: str | None = None,
    wandb_offline: bool = False,
    wandb_dir: str | Path | None = None,
    tags: Sequence[str] = (),
    **overrides: Any,
) -> str:
    """Train one policy per seed under a new run ID.

    Args:
        name: Name of the run, appended to its number.
        overlays: Overlays from `configs/` or TOML paths, merged over `config.toml` in order.
        seeds: Seed or seeds to train.
        wandb_enabled: Log to wandb.
        run: Train into this existing run folder of the actor type instead of claiming a new run
            ID, as a training sweep does with the folders it created.
        wandb_offline: Write the wandb runs to disk only, for `wandb sync` later.
        wandb_dir: Folder of the local wandb files, `results/` by default.
        tags: wandb tags besides the overlays.
        **overrides: Dotted config keys, e.g. `--reward.heading.weight 0.1`.

    Returns:
        The run ID.
    """
    overlays = (overlays,) if isinstance(overlays, str) else tuple(overlays)
    seeds = (seeds,) if isinstance(seeds, int) else tuple(seeds)
    config = load_config(overlays, overrides)
    if run is None:
        run = new_run(config.actor, name)
    elif not run_dir(config.actor, run).is_dir():
        raise FileNotFoundError(f"No run folder {run_dir(config.actor, run)}")
    with open(run_dir(config.actor, run) / "config.toml", "w") as f:
        toml.dump(config.to_dict(), f)
    logger.info(f"Run {config.actor}/{run}, seeds {list(seeds)}, {config.train.num_chunks} chunks")

    train = config.train
    env = make_env(config, train.num_envs)
    eval_env = make_env(config, train.eval_episodes)
    template = create_agent(jax.random.key(0), config, env.single_action_space.shape[0])
    train_chunk = make_train_chunk(config)

    label = run.removeprefix("sweeps/").replace("/", "_")  # Sweep runs have no number
    wandb_dir = RESULTS_DIR if wandb_dir is None else wandb_dir
    for seed in seeds:
        wandb_run = None
        if wandb_enabled:
            Path(wandb_dir).mkdir(parents=True, exist_ok=True)
            wandb_run = wandb.init(
                project=WANDB_PROJECT.format(actor=config.actor),
                name=f"{label}_s{seed}",
                group=label,
                tags=[*overlays, *tags],
                config=config.flat() | {"run": run, "seed": seed, "overlays": list(overlays)},
                dir=wandb_dir,
                mode="offline" if wandb_offline else None,  # An explicit mode beats WANDB_MODE
            )
            logger.info(f"wandb run {wandb_run.name}: {wandb_run.url}")
        train_seed(config, run, seed, env, eval_env, template, train_chunk, wandb_run)
        if wandb_run is not None:
            wandb_run.finish()
    return run


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fire.Fire(main)
