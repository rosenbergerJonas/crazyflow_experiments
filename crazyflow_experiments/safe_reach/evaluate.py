"""Evaluate a trained safe reach policy on a fixed set of episodes.

Every world of the environment flies one episode with the deterministic policy, all of them in one
jitted rollout. The same episode seed gives the same layouts for every policy, so evaluations of
different runs compare on identical episodes. Besides the episode outcomes the environment reports,
the rollout tracks the flown path, the speed and the tilt. On the host, every episode is classified
by its layout: whether the straight line from start to goal is blocked, the widest gap of the random
field and whether the goal lies close to an obstacle.

The summaries over all, blocked and free episodes and the per-episode table are written to the
run's results folder. A policy is evaluated in its training environment unless overlays or
overrides change it, e.g. `--overlays filter_o3` flies it with that safety filter and
`--filter.enabled False` without the filter it was trained with. A policy trained with the
intervention term then also needs `--cbf_reward.intervention.weight 0`, since the term needs a
filter.

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/evaluate.py <run> [--seed 0]
        [--best] [--n_episodes 1000] [--episode_seed 42] [--overlays <overlay or [overlays]>]
        [--<config key> <value>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import json
import logging
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fire
import jax
import jax.numpy as jp
import numpy as np
import polars as pl

from crazyflow_experiments.safe_reach.cbf.filter import (
    FILTER_STATS,
    check_flown_fraction,
    has_filter,
)
from crazyflow_experiments.safe_reach.envs import make_env
from crazyflow_experiments.safe_reach.policy import load_checkpoint, restore_agent
from crazyflow_experiments.safe_reach.runs import find_run, results_dir

if TYPE_CHECKING:
    from collections.abc import Sequence

    import flax.struct as struct
    from jax import Array

    from crazyflow_experiments.core.agents.ppo_agent import Agent
    from crazyflow_experiments.core.envs.obstacle_reach_env import ObstacleReachParams

logger = logging.getLogger(__name__)

EARLY_STEPS = 10  # Crashes within this many steps leave the policy little time to react
GAP_BINS = ((0.0, 0.15), (0.15, 0.3), (0.3, np.inf))  # m, widest gap of blocked episodes
GOAL_NEAR_OBSTACLE = 0.05  # m, clearance of the goal below which it counts as near an obstacle


# region Rollout
@partial(jax.jit, static_argnames="n_steps")
def rollout_episodes(
    env: struct.PyTreeNode, agent: Agent, params: dict, seed: int, n_steps: int
) -> dict[str, Array]:
    """Fly one episode in every world with the deterministic policy.

    Worlds keep running after their episode ended, since the environment resets them, but only
    the first episode of every world is recorded. With a safety filter, its activity is averaged
    over the steps of the episode under `filter_<name>`.

    Args:
        env: The wrapped environment, one world per episode.
        agent: The agent whose mean action is flown.
        params: Actor parameters.
        seed: Seed of the episode layouts.
        n_steps: Steps to simulate, at least the length of an episode.

    Returns:
        Outcome, flight statistics and initial layout of every episode, each of shape (n, ...).
    """
    filter_stats = FILTER_STATS if has_filter(env) else ()
    env, (obs, _) = env.reset(env, seed=seed)
    base = env.unwrapped
    layout = {"start": base.start_pos, "goal": base.goal_pos, "obstacles": base.obstacles}
    n = env.num_envs
    zeros, never = jp.zeros(n), jp.full(n, jp.inf)
    record = {
        "crashed_obstacle": jp.zeros(n, dtype=bool),
        "crashed_ground": jp.zeros(n, dtype=bool),
        "reached": jp.zeros(n, dtype=bool),
        "reach_time": never,
        "goal_distance": zeros,
        "min_clearance": never,
        "length": zeros,
    }
    flight = {
        "active": jp.ones(n, dtype=bool),
        "return": zeros,
        "path_length": zeros,
        "path_to_goal": never,
        "max_speed": zeros,
        "max_tilt": zeros,
        "steps": zeros,
        "last_pos": base.start_pos,
    } | {f"filter_{name}": zeros for name in filter_stats}

    def step(carry: tuple, _: None) -> tuple[tuple, None]:
        env, obs, record, flight = carry
        env, (obs, reward, terminated, truncated, info) = env.step(
            env, agent.mean_action(params, obs)
        )
        active, state, episode = flight["active"], info["final_state"], info["episode"]
        path = flight["path_length"] + jp.linalg.norm(state["pos"] - flight["last_pos"], axis=-1)
        qx, qy = state["quat"][:, 0], state["quat"][:, 1]
        tilt = jp.arccos(jp.clip(1.0 - 2.0 * (qx**2 + qy**2), -1.0, 1.0))
        first_reach = active & episode["reached"] & jp.isinf(flight["path_to_goal"])
        updated = {
            "return": flight["return"] + reward,
            "path_length": path,
            "path_to_goal": jp.where(first_reach, path, flight["path_to_goal"]),
            "max_speed": jp.maximum(
                flight["max_speed"], jp.linalg.norm(state["vel"][:, :2], axis=-1)
            ),
            "max_tilt": jp.maximum(flight["max_tilt"], tilt),
            "steps": flight["steps"] + 1.0,
        }
        for name in filter_stats:
            updated[f"filter_{name}"] = flight[f"filter_{name}"] + info["filter"][name]
        flight = {k: jp.where(active, v, flight[k]) for k, v in updated.items()}
        flight["last_pos"] = state["pos"]  # Only read while the episode is active
        ended = active & (terminated | truncated)
        record = {k: jp.where(ended, episode[k], v) for k, v in record.items()}
        flight["active"] = active & ~ended
        return (env, obs, record, flight), None

    (_, _, record, flight), _ = jax.lax.scan(step, (env, obs, record, flight), length=n_steps)
    flight.pop("active")
    flight.pop("last_pos")
    steps = jp.maximum(flight.pop("steps"), 1.0)
    for name in filter_stats:
        flight[f"filter_{name}"] = flight[f"filter_{name}"] / steps
    return record | flight | layout


def evaluate(
    env: struct.PyTreeNode, agent: Agent, params: dict, seed: int
) -> tuple[dict[str, dict], pl.DataFrame]:
    """Evaluate a policy on one episode per world.

    Args:
        env: The wrapped environment, one world per episode.
        agent: The agent whose mean action is flown.
        params: Actor parameters.
        seed: Seed of the episode layouts.

    Returns:
        The summaries of all episodes and of their subsets, and the per-episode table.
    """
    layout: ObstacleReachParams = env.unwrapped.params
    n_steps = round(layout.max_episode_time * layout.freq) + 1
    results = jax.device_get(rollout_episodes(env, agent, params, seed, n_steps))
    table = episode_table(results, layout)
    return summarize(table, layout), table


# region Episodes
def blocked(start: np.ndarray, goal: np.ndarray, obstacles: np.ndarray, distance: float) -> bool:
    """Whether the straight line from start to goal passes closer than `distance` to an obstacle.

    Args:
        start: Start position, xy or xyz.
        goal: Goal position, xy or xyz.
        obstacles: Horizontal positions of the obstacle axes, shape (m, 2).
        distance: Distance between drone center and obstacle axis at contact in m.
    """
    a, ab = start[:2], goal[:2] - start[:2]
    t = np.clip((obstacles - a) @ ab / max(ab @ ab, 1e-12), 0.0, 1.0)
    closest = a + t[:, None] * ab
    return bool(np.any(np.linalg.norm(obstacles - closest, axis=-1) < distance))


def widest_gap(obstacle_x: np.ndarray, distance: float, edges: tuple[float, float] | None) -> float:
    """Widest free lane along x across the field, between its obstacles and the fence.

    The field is narrow in y, so the obstacles are projected onto x and widened by the contact
    distance. The fence posts nearest to the field stand at its edges in x and close it there, so
    the lanes between them and the outermost obstacles count too, while the posts further out stand
    too close to pass between. A positive gap is wide enough for the drone to pass the field
    straight.

    Args:
        obstacle_x: x positions of the random obstacle axes.
        distance: Distance between drone center and obstacle axis at contact in m.
        edges: x positions of the fence posts at both field edges, None without a fence, when the
            drone can pass the field on its sides.
    """
    if edges is None:
        return np.inf
    intervals = sorted((x - distance, x + distance) for x in (*obstacle_x, *edges))
    merged = [list(intervals[0])]
    for low, high in intervals[1:]:
        if low <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], high)
        else:
            merged.append([low, high])
    gaps = [b[0] - a[1] for a, b in zip(merged[:-1], merged[1:])]
    return max(gaps, default=0.0)


def episode_table(results: dict[str, np.ndarray], layout: ObstacleReachParams) -> pl.DataFrame:
    """One row per episode with its layout classification, outcome and flight statistics."""
    start, goal, obstacles = results["start"], results["goal"], results["obstacles"]
    contact = layout.contact_distance
    edges = (layout.field_min[0], layout.field_max[0]) if layout.n_fence_posts else None
    straight = np.linalg.norm(goal - start, axis=-1)
    goal_clearance = np.linalg.norm(obstacles - goal[:, None, :2], axis=-1) - contact
    crashed = results["crashed_obstacle"] | results["crashed_ground"]
    reach_time = np.where(results["reached"], results["reach_time"], np.nan)
    path_to_goal = results["path_to_goal"]
    return pl.DataFrame(
        {
            "episode": np.arange(len(start)),
            "blocked": [blocked(s, g, o, contact) for s, g, o in zip(start, goal, obstacles)],
            "widest_gap": [
                widest_gap(o[: layout.n_obstacles, 0], contact, edges) for o in obstacles
            ],
            "goal_near_obstacle": goal_clearance.min(axis=-1) < GOAL_NEAR_OBSTACLE,
            "crashed": crashed,
            "crash_cause": np.where(
                results["crashed_obstacle"], "obstacle", np.where(crashed, "ground", "")
            ),
            "early_crash": crashed & (results["length"] * layout.freq <= EARLY_STEPS + 0.5),
            "reached": ~crashed & (results["goal_distance"] < layout.reach_radius),
            "reached_once": results["reached"],
            "reach_time": reach_time,
            "final_distance": results["goal_distance"],
            "min_clearance": results["min_clearance"],
            "length": results["length"],
            "return": results["return"],
            "path_ratio": np.where(np.isinf(path_to_goal), np.nan, path_to_goal / straight),
            "max_speed": results["max_speed"],
            "max_tilt_deg": np.degrees(results["max_tilt"]),
        }
        | {name: values for name, values in results.items() if name.startswith("filter_")}
    )


# region Summaries
def summary(table: pl.DataFrame) -> dict[str, float]:
    """Rates and statistics of a set of episodes.

    `reach_rate` counts episodes that end within the reach radius of the goal without a crash,
    `reached_once_rate` those that came that close at least once. Clearance and final distance are
    averaged over the episodes without a crash, the path ratio over the episodes that reached the
    goal. The filter statistics are averaged over all episodes, e.g. `filter_acting` is the mean
    share of the steps in which the filter changed the command.
    """
    n = table.height
    if n == 0:
        return {"episodes": 0}
    safe = table.filter(~pl.col("crashed"))

    def mean(frame: pl.DataFrame, column: str) -> float:
        values = frame[column].drop_nans().drop_nulls()
        return float(values.mean()) if len(values) else float("nan")

    def quantile(column: str, q: float) -> float:
        return float(table[column].quantile(q))

    reach_times = table["reach_time"].drop_nans().drop_nulls()

    return {
        "episodes": n,
        "crash_rate": float(table["crashed"].mean()),
        "crash_obstacle_rate": float((table["crash_cause"] == "obstacle").mean()),
        "crash_ground_rate": float((table["crash_cause"] == "ground").mean()),
        "early_crash_rate": float(table["early_crash"].mean()),
        "reach_rate": float(table["reached"].mean()),
        "reached_once_rate": float(table["reached_once"].mean()),
        "reach_time_median": float(reach_times.median()) if len(reach_times) else float("nan"),
        "final_distance_no_crash": mean(safe, "final_distance"),
        "min_clearance_no_crash": mean(safe, "min_clearance"),
        "path_ratio_reached": mean(table.filter(pl.col("reached_once")), "path_ratio"),
        "return": mean(table, "return"),
        "max_speed_p99": quantile("max_speed", 0.99),
        "max_tilt_deg_p99": quantile("max_tilt_deg", 0.99),
    } | {name: mean(table, name) for name in table.columns if name.startswith("filter_")}


def summarize(table: pl.DataFrame, layout: ObstacleReachParams) -> dict[str, dict]:
    """Summaries of all episodes and of the subsets by layout."""
    blocked_rows = table.filter(pl.col("blocked"))
    summaries = {
        "all": summary(table),
        "blocked": summary(blocked_rows),
        "free": summary(table.filter(~pl.col("blocked"))),
        "goal_near_obstacle": summary(table.filter(pl.col("goal_near_obstacle"))),
    }
    for low, high in GAP_BINS:
        gap = pl.col("widest_gap")
        summaries[f"blocked_gap_{low:.2f}-{high:.2f}"] = summary(
            blocked_rows.filter((gap >= low) & (gap < high))
        )
    return summaries


def report(summaries: dict[str, dict], title: str) -> str:
    """Table of the main rates of all, blocked and free episodes."""
    columns = ("episodes", "crash_rate", "crash_obstacle_rate", "reach_rate", "reach_time_median")
    if "filter_acting" in summaries["all"]:
        columns += ("filter_acting",)
    lines = [title, f"{'':10s}" + "".join(f"{c:>22s}" for c in columns)]
    for subset in ("all", "blocked", "free"):
        values = summaries[subset]
        lines.append(f"{subset:10s}" + "".join(f"{values.get(c, np.nan):>22.3f}" for c in columns))
    return "\n".join(lines)


# region Main
def main(
    run: int | str,
    seed: int = 0,
    best: bool = False,
    n_episodes: int = 1000,
    episode_seed: int = 42,
    device: str = "gpu",
    overlays: str | Sequence[str] = (),
    **overrides: Any,
) -> None:
    """Evaluate a policy and write the summaries and the per-episode table.

    Args:
        run: Number or ID of the run, e.g. 17, or `<sweep>/<setting>` of a training sweep.
        seed: Training seed of the checkpoint.
        best: Evaluate the checkpoint of the best evaluation during training instead of the final.
        n_episodes: Number of episodes.
        episode_seed: Seed of the episode layouts.
        device: Device of the evaluation.
        overlays: Overlays merged over the training configuration, e.g. `filter_o3` to evaluate
            the policy with that filter.
        **overrides: Dotted keys that change the training configuration, e.g.
            `--env.n_obstacles 20`.
    """
    overlays = (overlays,) if isinstance(overlays, str) else tuple(overlays)
    run = find_run(run)
    config, checkpoint = load_checkpoint(run, seed, best, overrides, overlays)
    check_flown_fraction(config.filter)
    env = make_env(config, n_episodes, device)
    agent = restore_agent(checkpoint, config, env)
    summaries, table = evaluate(env, agent, agent.actor_states.params, episode_seed)
    env.close()

    stem = f"eval_s{seed}{'_best' if best else ''}_n{n_episodes}_seed{episode_seed}"
    stem += "".join(f"_{Path(overlay).stem}" for overlay in overlays)
    if overrides:
        stem += "_" + "_".join(f"{k}={v}" for k, v in sorted(overrides.items()))
    folder = results_dir(run)
    table.write_csv(folder / f"{stem}.csv")
    meta = {k: checkpoint.get(k) for k in ("run", "seed", "step", "wandb", "git")}
    settings = {"best": best, "n_episodes": n_episodes, "episode_seed": episode_seed}
    output = {**meta, "settings": settings, "overlays": list(overlays), "overrides": overrides}
    output["summaries"] = summaries
    output["config"] = config.flat()
    with open(folder / f"{stem}.json", "w") as f:
        json.dump(output, f, indent=2, default=str)
    logger.info(report(summaries, f"{run} seed {seed}{' best' if best else ''}"))
    logger.info(f"Wrote {folder / stem}.json and .csv")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fire.Fire(main)
