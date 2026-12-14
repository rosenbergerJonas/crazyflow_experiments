"""Evaluate trained policies over a set of configuration changes.

Every point of a sweep is a set of dotted overrides of the training configuration, e.g.
{"filter.alpha1": 3.0, "filter.order": 3}, applied after the overlays. For every run and training
seed the checkpoint is loaded once, and points that only differ in the runtime values of the
safety filter (`RUNTIME_FILTER_KEYS`) share one environment, so their evaluations reuse the
compiled rollout. Every other change builds and compiles a new environment.

The results are one row per run, seed, episode seed and point, with the summary of all episodes
and the crash and reach rates of the blocked ones, written to `results/safe_reach/sweeps/`.

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep.py <name> --runs "[2, 5]"
        --grid '{"filter.alpha1": [2, 3], "filter.alpha2": [2, 3]}' [--overlays filter_o3]
        [--seeds "[0, 1]"] [--best] [--episode_seeds "[42, 7]"] [--n_episodes 1000]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import dataclasses
import itertools
import logging
import time
from typing import TYPE_CHECKING, Any

import fire
import polars as pl

from crazyflow_experiments.safe_reach import RECORDINGS_DIR
from crazyflow_experiments.safe_reach.cbf.filter import (
    FilterParams,
    check_flown_fraction,
    set_filter_params,
)
from crazyflow_experiments.safe_reach.cbf.model import drone_model
from crazyflow_experiments.safe_reach.config import override
from crazyflow_experiments.safe_reach.envs import make_env
from crazyflow_experiments.safe_reach.evaluate import evaluate
from crazyflow_experiments.safe_reach.policy import load_checkpoint, restore_agent
from crazyflow_experiments.safe_reach.runs import find_run

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from crazyflow_experiments.safe_reach.config import Config

logger = logging.getLogger(__name__)

SWEEP_DIR = RECORDINGS_DIR / "sweeps"
# Filter values that are runtime values of the environment, see `FilterParams`
RUNTIME_FILTER_KEYS = (
    "alpha1",
    "alpha2",
    "alpha3_tau",
    "lag_tau_scale",
    "margin",
    "floor_alpha",
    "floor_z_min",
)


def grid_points(grid: Mapping[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Every combination of the values of a grid, e.g. {"a": [1, 2], "b": [3]} gives two points."""
    keys = list(grid)
    return [dict(zip(keys, values)) for values in itertools.product(*grid.values())]


def structure(config: Config) -> Config:
    """The configuration with every runtime value of the filter set to 1.

    Configurations with the same structure differ in runtime values only, so they share the
    compiled code.
    """
    fixed = dict.fromkeys(RUNTIME_FILTER_KEYS, 1.0)
    return dataclasses.replace(config, filter=dataclasses.replace(config.filter, **fixed))


def evaluate_points(
    run: int | str,
    points: Sequence[Mapping[str, Any]],
    seed: int = 0,
    best: bool = False,
    overlays: str | Sequence[str] = (),
    episode_seeds: Sequence[int] = (42,),
    n_episodes: int = 1000,
    device: str = "gpu",
) -> list[dict[str, Any]]:
    """Evaluate one checkpoint at every point.

    Args:
        run: Number or ID of the run.
        points: Dotted overrides of every point.
        seed: Training seed of the checkpoint.
        best: Evaluate the checkpoint of the best evaluation during training.
        overlays: Overlays merged over the training configuration before every point.
        episode_seeds: Seeds of the episode layouts, every point is evaluated on each.
        n_episodes: Episodes per evaluation.
        device: Device of the evaluation.

    Returns:
        One row per point and episode seed with the point, the summary of all episodes and the
        crash and reach rates of the blocked episodes.
    """
    run = find_run(run)
    trained, checkpoint = load_checkpoint(run, seed, best, overlays=overlays)
    compiled = {}  # Environment and agent of every structure
    rows = []
    for point in points:
        config = override(trained, point)
        check_flown_fraction(config.filter)
        key = structure(config)
        if key not in compiled:
            env = make_env(config, n_episodes, device)
            compiled[key] = env, restore_agent(checkpoint, config, env)
        env, agent = compiled[key]
        if config.filter.enabled:
            model = drone_model(config.drone.model)
            params = FilterParams.create(config.filter, model, config.env.contact_distance)
            env = set_filter_params(env, params)
        for episode_seed in episode_seeds:
            start = time.perf_counter()
            summaries, _ = evaluate(env, agent, agent.actor_states.params, episode_seed)
            every, blocked = summaries["all"], summaries["blocked"]
            row = {"run": run, "seed": seed, "episode_seed": episode_seed, **point, **every}
            # Without random obstacles no episode is blocked, and the blocked summary is empty
            row |= {
                f"blocked_{k}": blocked.get(k, float("nan")) for k in ("crash_rate", "reach_rate")
            }
            rows.append(row)
            logger.info(
                f"{run} s{seed} e{episode_seed} {point}: crash {every['crash_rate']:.1%} "
                f"reach {every['reach_rate']:.1%} t {every['reach_time_median']:.2f} s "
                f"({time.perf_counter() - start:.1f} s)"
            )
    for env, _ in compiled.values():
        env.close()
    return rows


def write_rows(rows: Sequence[Mapping[str, Any]], name: str) -> Path:
    """Write sweep rows as CSV to the sweep folder and return the path.

    Rows may have different keys, e.g. points of different filter orders, missing values stay empty.
    """
    SWEEP_DIR.mkdir(parents=True, exist_ok=True)
    path = SWEEP_DIR / f"{name}.csv"
    pl.DataFrame(rows, infer_schema_length=None).write_csv(path)
    return path


def main(
    name: str,
    runs: int | str | Sequence[int | str],
    grid: Mapping[str, Sequence[Any]],
    seeds: int | Sequence[int] = (0,),
    best: bool = False,
    overlays: str | Sequence[str] = (),
    episode_seeds: int | Sequence[int] = (42,),
    n_episodes: int = 1000,
    device: str = "gpu",
) -> None:
    """Evaluate runs over every combination of a grid and write one CSV.

    Args:
        name: Name of the sweep, the file name of its results.
        runs: Run or runs, by number or ID.
        grid: Values of every dotted key, e.g. {"filter.alpha1": [2, 3]}.
        seeds: Training seed or seeds of every run.
        best: Evaluate the checkpoints of the best evaluation during training.
        overlays: Overlays merged over the training configurations, e.g. `filter_o3`.
        episode_seeds: Seed or seeds of the episode layouts.
        n_episodes: Episodes per evaluation.
        device: Device of the evaluation.
    """
    runs = runs if isinstance(runs, (list, tuple)) else (runs,)
    seeds = (seeds,) if isinstance(seeds, int) else tuple(seeds)
    episode_seeds = (episode_seeds,) if isinstance(episode_seeds, int) else tuple(episode_seeds)
    points = grid_points(grid)
    rows = []
    for run, seed in itertools.product(runs, seeds):
        rows += evaluate_points(
            run, points, seed, best, overlays, episode_seeds, n_episodes, device
        )
    logger.info(f"Wrote {write_rows(rows, name)}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fire.Fire(main)
