"""Train safe reach policies with PPO.

A call trains one policy per seed under a new run ID, e.g. `017_dual_aggr` (see `runs.py`). The
training runs in compiled chunks of `train.log_interval` iterations. After every chunk the metrics
of its iterations are logged, one point per iteration: every reward term, the outcome of the
episodes that ended, the activity of a safety filter, the losses and the action standard
deviations. Every `train.eval_interval`
steps the deterministic policy flies a fixed set of episodes without the intervention of a safety
filter, since the policies are meant to be safe on their own, and the checkpoint with the best
evaluation is kept next to the final one. All seeds reuse the compiled functions.

Every iteration's metrics and the evaluations are also written per seed to
`results/safe_reach/<run>/train_s<seed>.parquet`, with the training step and the wall time, so the
course of a training can be read without wandb.

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/train.py --name <name>
        [--overlays <overlay or [overlays]>] [--seeds <seed or [seeds]>] [--<config key> <value>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import fire
import jax
import jax.numpy as jp
import numpy as np
import polars as pl
import toml
import wandb

from crazyflow_experiments.safe_reach import MODEL_DIR
from crazyflow_experiments.safe_reach.config import Config, load_config, override
from crazyflow_experiments.safe_reach.envs import make_env
from crazyflow_experiments.safe_reach.evaluate import evaluate
from crazyflow_experiments.safe_reach.policy import save_checkpoint
from crazyflow_experiments.safe_reach.ppo import (
    ACTION_NAMES,
    learning_rate,
    make_agent,
    make_train_chunk,
)
from crazyflow_experiments.safe_reach.runs import checkpoint_path, new_run, results_dir
from crazyflow_experiments.utils.paths import RESULTS_DIR

if TYPE_CHECKING:
    from collections.abc import Sequence

    import flax.struct as struct

    from crazyflow_experiments.core.agents.ppo_agent import Agent

logger = logging.getLogger(__name__)

WANDB_PROJECT = "safe-reach"
EVAL_SEED = 1_000_000  # Episode seed of the evaluations during training, apart from evaluate.py's
# Policies are meant to fly without a filter. A passive filter passes the policy's command
# unchanged and only reports what it would do, so the reward terms stay those of training.
EVAL_OVERRIDES = {"filter.intervene": False}


def iteration_logs(metrics: dict, config: Config, first_update: int) -> list[dict[str, float]]:
    """Turn the stacked metrics of a chunk into one log dict per iteration.

    Episode statistics are averages over the episodes that ended in the iteration and are left out
    of iterations without any.

    Args:
        metrics: Metrics of the chunk, each with the iteration as first axis.
        config: Configuration of the run.
        first_update: Gradient steps done before the chunk, for the learning rates.
    """
    ppo = config.ppo
    updates_per_iteration = ppo.update_epochs * ppo.num_minibatches
    logs = []
    for i in range(config.train.log_interval):
        m = jax.tree.map(lambda x, i=i: np.asarray(x[i]), metrics)
        log = {f"reward/{name}": float(v) for name, v in m["reward_terms"].items()}
        log["reward/total"] = sum(log.values())
        episodes = m["episodes"]
        count = int(episodes["count"])
        log["episode/count"] = count
        if count:
            for name in ("return", "crash_obstacle", "crash_ground", "reached", "length"):
                log[f"episode/{name}"] = float(episodes[name]) / count
            log["episode/crash"] = log["episode/crash_obstacle"] + log["episode/crash_ground"]
            log["episode/min_clearance"] = float(episodes["min_clearance"]) / count
        if reached := int(episodes["reached"]):
            log["episode/reach_time"] = float(episodes["reach_time"]) / reached
        log |= {f"filter/{name}": float(v) for name, v in m["filter"].items()}
        log |= {f"losses/{name}": float(v) for name, v in m["losses"].items()}
        log |= {f"policy/std_{n}": float(s) for n, s in zip(ACTION_NAMES, m["action_std"])}
        update = first_update + (i + 1) * updates_per_iteration
        log["policy/actor_lr"] = learning_rate(ppo.actor_lr, update, config)
        log["policy/critic_lr"] = learning_rate(ppo.critic_lr, update, config)
        logs.append(log)
    return logs


def better(summary: dict, best: dict | None) -> bool:
    """Whether an evaluation beats the best one so far: higher reach rate, then fewer crashes."""
    if best is None:
        return True
    score = (summary["reach_rate"], -summary["crash_rate"])
    return score > (best["reach_rate"], -best["crash_rate"])


def train_seed(
    config: Config,
    run: str,
    seed: int,
    env: struct.PyTreeNode,
    eval_env: struct.PyTreeNode,
    template: Agent,
    train_chunk: Callable,
    wandb_run: Any,
) -> dict:
    """Train the policy of one seed and save its final and best checkpoint.

    Args:
        config: Configuration of the run.
        run: Run ID.
        seed: Seed of the parameter initialization, the action sampling and the training episodes.
        env: Training environment.
        eval_env: Evaluation environment with a passive filter, one world per evaluation episode.
        template: Agent whose networks and optimizers are reused with fresh parameters.
        train_chunk: The compiled training chunk.
        wandb_run: The wandb run to log to, or None.

    Returns:
        The summary of the last evaluation.
    """
    train = config.train
    key, init_key = jax.random.split(jax.random.key(seed))
    agent = template.reinit(init_key, env.single_observation_space.shape[0])
    env, (obs, _) = env.reset(env, seed=seed)
    # Arrays created without a device are uncommitted, while the chunk returns arrays committed to
    # the device. Committing the start state keeps the second chunk from compiling again.
    env, agent, obs, episode_return, key = jax.device_put(
        (env, agent, obs, jp.zeros(train.num_envs), key), jax.devices(train.device)[0]
    )
    meta = {"run": run, "seed": seed}
    if wandb_run is not None:
        meta["wandb"] = {"id": wandb_run.id, "url": wandb_run.url}
    updates_per_chunk = train.log_interval * config.ppo.update_epochs * config.ppo.num_minibatches
    best, summary = None, None
    history = []  # One row per iteration, the evaluations in the row of their step
    begin = time.perf_counter()

    for chunk in range(train.num_chunks):
        start = time.perf_counter()
        carry, metrics = train_chunk(env, agent, obs, episode_return, key)
        env, agent, obs, episode_return, key = carry
        metrics = jax.device_get(metrics)
        duration = time.perf_counter() - start
        steps_per_second = train.chunk_steps / duration
        logs = iteration_logs(metrics, config, chunk * updates_per_chunk)
        step = (chunk + 1) * train.chunk_steps
        for i, log in enumerate(logs):
            # The iterations of a chunk run as one, so their wall times are spread evenly over it
            wall = start - begin + duration * (i + 1) / len(logs)
            history.append(
                {"step": chunk * train.chunk_steps + (i + 1) * train.batch_size, "time": wall} | log
            )
        if wandb_run is not None:
            for row in history[-len(logs) :]:
                wandb_run.log(
                    {k: v for k, v in row.items() if k not in ("step", "time")}, step=row["step"]
                )
            wandb_run.log({"charts/steps_per_second": steps_per_second}, step=step)
        last = logs[-1]
        logger.info(
            f"seed {seed} step {step:>11,d}  return {last.get('episode/return', np.nan):7.1f}  "
            f"crash {last.get('episode/crash', np.nan):6.1%}  "
            f"reached {last.get('episode/reached', np.nan):6.1%}  {steps_per_second:,.0f} steps/s"
        )

        if (chunk + 1) % train.eval_every and chunk + 1 < train.num_chunks:
            continue
        summaries, _ = evaluate(eval_env, agent, agent.actor_states.params, EVAL_SEED)
        summary = summaries["all"]
        history[-1] |= {f"eval/{k}": v for k, v in summary.items()}
        if wandb_run is not None:
            wandb_run.log({f"eval/{k}": v for k, v in summary.items()}, step=step)
        crash, reach = summary["crash_rate"], summary["reach_rate"]
        logger.info(f"seed {seed} eval: crash {crash:.1%}, reach {reach:.1%}")
        if better(summary, best):
            best = summary
            path = checkpoint_path(run, seed, best=True)
            save_checkpoint(path, agent, config, step=step, metrics=summary, **meta)

    write_history(history, results_dir(run) / f"train_s{seed}.parquet")
    save_checkpoint(checkpoint_path(run, seed), agent, config, step=step, metrics=summary, **meta)
    return summary


def write_history(history: Sequence[dict[str, float]], path: Path) -> None:
    """Write the training history of a seed, its values as 32-bit floats to keep the file small.

    Episode statistics are missing in iterations without ended episodes and the evaluations outside
    their steps, those values stay empty.
    """
    table = pl.DataFrame(history, infer_schema_length=None)
    table = table.with_columns(pl.col(pl.Float64).cast(pl.Float32))
    table.write_parquet(path)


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
        run: Train into this existing run folder instead of claiming a new run ID, as a training
            sweep does with the folders it created.
        wandb_offline: Write the wandb runs to disk only, for `wandb sync` later. Otherwise wandb
            picks its mode as usual, e.g. from `WANDB_MODE`.
        wandb_dir: Folder of the local wandb files, `results/` by default.
        tags: wandb tags besides the overlays.
        **overrides: Dotted config keys, e.g. `--cbf_reward.velocity.weight 0.5`.

    Returns:
        The run ID.
    """
    overlays = (overlays,) if isinstance(overlays, str) else tuple(overlays)
    seeds = (seeds,) if isinstance(seeds, int) else tuple(seeds)
    config = load_config(overlays, overrides)
    if run is None:
        run = new_run(name)
    elif not (MODEL_DIR / run).is_dir():
        raise FileNotFoundError(f"No run folder {MODEL_DIR / run}")
    with open(MODEL_DIR / run / "config.toml", "w") as f:
        toml.dump(config.to_dict(), f)
    logger.info(f"Run {run}, seeds {list(seeds)}, {config.train.num_chunks} chunks per seed")

    train = config.train
    env = make_env(config, train.num_envs, train.device)
    eval_env = make_env(override(config, EVAL_OVERRIDES), train.eval_episodes, train.device)
    obs_dim, act_dim = env.single_observation_space.shape[0], env.single_action_space.shape[0]
    template = make_agent(jax.random.key(0), obs_dim, act_dim, config)
    train_chunk = make_train_chunk(config)

    label = run.removeprefix("sweeps/").replace("/", "_")  # Sweep runs have no number
    wandb_dir = RESULTS_DIR if wandb_dir is None else wandb_dir
    for seed in seeds:
        wandb_run = None
        if wandb_enabled:
            Path(wandb_dir).mkdir(parents=True, exist_ok=True)
            wandb_run = wandb.init(
                project=WANDB_PROJECT,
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
    env.close()
    eval_env.close()
    return run


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fire.Fire(main)
