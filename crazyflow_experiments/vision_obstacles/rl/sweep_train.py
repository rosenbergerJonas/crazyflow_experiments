"""Train and evaluate a sweep of settings of the vision task's RL runs, defined in a TOML file.

The sweeps work as safe_reach's (`safe_reach/sweep_train.py`, whose docstring describes the sweep
file, the published and unpublished modes and the results), with the runs, training and
evaluation of this folder. Sweep files live in `sweeps/`, e.g. `sweeps/heading_speed.toml`, and
their overrides take the dotted keys of `config.toml`. The settings of a sweep may differ in the
actor type; each trains in the folders of its actor, so `runs.toml` lists a run as `<actor>/<run>`.

Every condition flies the first episode of `evaluate.n_episodes` worlds on every episode seed, as
the evaluation during training does on seed 0, and is scored with `vision/train.py:score`. The
result tables compare the crash rate, the share of worlds that leave the flyable box, with the
reference setting and list the success rate, the steps to success, the heading angle above
`reward.heading.speed_low`, the speeds, the return and the exploration std. Results go to
`results/vision_obstacles/rl/sweeps/<sweep>/`.

Run with
    pixi run -e vision python crazyflow_experiments/vision_obstacles/rl/sweep_train.py \
        run <sweep> [--dry_run] [--workers 1]
and the other commands the same way:
    status <sweep>
    report <sweep> [--condition <name>] [--sort <column>] [--descending] [--plot "eval/return"]
    evaluate <sweep>
`evaluate` evaluates the trained settings under conditions added since, without training.
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported
# This process only validates configurations, the GPU memory belongs to the processes it starts
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, override

import fire
import jax

from crazyflow_experiments.safe_reach.sweep_train import Column, Experiment, commands
from crazyflow_experiments.vision_obstacles.rl import policy, train
from crazyflow_experiments.vision_obstacles.rl.config import Config, load_config
from crazyflow_experiments.vision_obstacles.rl.config import override as override_config
from crazyflow_experiments.vision_obstacles.rl.envs import make_env

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from crazyflow_experiments.safe_reach.sweep_train import EvaluateOptions, Variant


class VisionRL(Experiment):
    """The RL runs of the vision task, a run given as `<actor>/<run>`."""

    name = "vision_obstacles/rl"
    script = Path(__file__)
    crash, reach = "crashed", "success"
    columns = (
        Column("Success [%]", "success", 100, 1),
        Column("Steps", "steps to success", 1, 0),
        Column("Heading [°]", "heading mean", 1, 0),
        Column("Heading p90 [°]", "heading p90", 1, 0),
        Column("Speed [m/s]", "speed mean", 1, 2),
        Column("Peak [m/s]", "speed peak", 1, 2),
        Column("Return", "return", 1, 1),
        Column("Std roll", "std_roll", 1, 3),
        Column("Std yaw", "std_yaw", 1, 3),
        Column("Std thrust", "std_thrust", 1, 3),
    )
    outcome = (
        Column("success [%]", "success", 100, 1),
        Column("steps", "steps to success", 1, 0),
        Column("heading [°]", "heading mean", 1, 0),
    )
    # On the laptop GPU, with seeds of 40 M steps of the state actor
    seconds = (20.0, 45.0, 10.0)

    @override
    def sweep_dir(self, sweep: str) -> Path:
        return policy.sweep_dir(sweep)

    @override
    def load_config(self, overlays: Sequence[str], overrides: Mapping[str, Any]) -> Config:
        return load_config(overlays, overrides)

    @override
    def change_config(
        self, config: Config, overrides: Mapping[str, Any], overlays: Sequence[str]
    ) -> Config:
        return override_config(config, overrides, overlays)

    @override
    def new_run(self, config: Config, name: str) -> str:
        return f"{config.actor}/{policy.new_run(config.actor, name)}"

    @override
    def sweep_run(self, config: Config, sweep: str, setting: str) -> str:
        run = f"sweeps/{sweep}/{setting}"
        policy.run_dir(config.actor, run).mkdir(parents=True, exist_ok=True)
        return f"{config.actor}/{run}"

    @override
    def checkpoint_path(self, run: str, seed: int) -> Path:
        return policy.checkpoint_path(*_split(run), seed)

    @override
    def history_path(self, run: str, seed: int) -> Path:
        return policy.results_dir(*_split(run)) / f"train_s{seed}.parquet"

    @override
    def train(
        self,
        run: str,
        overlays: Sequence[str],
        seeds: Sequence[int],
        wandb_enabled: bool,
        wandb_offline: bool,
        wandb_dir: Path | None,
        tags: Sequence[str],
        overrides: Mapping[str, Any],
    ) -> None:
        train.main(
            run=_split(run)[1],
            overlays=overlays,
            seeds=seeds,
            wandb_enabled=wandb_enabled,
            wandb_offline=wandb_offline,
            wandb_dir=wandb_dir,
            tags=tags,
            **overrides,
        )

    @override
    def evaluate(
        self, run: str, variant: Variant, seed: int, options: EvaluateOptions, device: str
    ) -> list[dict[str, Any]]:
        actor, run_id = _split(run)
        config, agent, _ = policy.load_policy(run_id, seed, options.checkpoint == "best", actor)
        config = override_config(config, variant.overrides, variant.overlays)
        params, rows = agent.actor_states.params, []
        with jax.default_device(jax.devices(device)[0]):
            env = make_env(config, options.n_episodes)
            for episode_seed in options.episode_seeds:
                summary = train.evaluate(env, agent, params, config, seed=episode_seed)
                row = {"run": run, "seed": seed, "episode_seed": episode_seed}
                rows.append(row | {"episodes": options.n_episodes} | summary)
        return rows

    @override
    def load_checkpoint(self, run: str, seed: int, best: bool) -> tuple[Config, dict]:
        actor, run_id = _split(run)
        config, _, checkpoint = policy.load_policy(run_id, seed, best, actor)
        return config, checkpoint


def _split(run: str) -> tuple[str, str]:
    """Actor type and run ID of a sweep's run `<actor>/<run>`."""
    actor, _, run_id = run.partition("/")
    return actor, run_id


VISION_RL = VisionRL()

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fire.Fire(commands(VISION_RL))
