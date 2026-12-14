"""Fly a trained safe reach policy in the simulator and watch it or record a video.

The policy flies its deterministic action in the environment it was trained in, one world, in real
time in the MuJoCo viewer: every frame is one control step, held until 1 / freq has passed. The FPS
the viewer shows is the rate it could draw at, the inverse of the time one frame takes to draw.
With `--video`, the episodes are rendered offscreen into an MP4 in the run's results folder
instead. Every episode prints how it ended, its return and the sum of every reward term over the
episode, the share of steps in which a safety filter changed the command, and the simulated and the
elapsed time.

Overlays and overrides change the environment, e.g. `--overlays filter_o3` adds that filter. With
`--draw_filter`, every frame shows what the filter did in the last step: the acceleration the
policy commanded (orange arrow), the one the filter let through where it acted (green, purple where
even that one misses a constraint), the obstacles it constrained (orange) and those whose
constraint is active (red).

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sim.py <run> [--seed 0]
        [--best] [--episodes 5] [--episode_seed 0] [--video] [--overlays <overlay or [overlays]>]
        [--draw_filter] [--device gpu] [--<config key> <value>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported
# One world needs little GPU memory, so the simulation can run next to a training
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import logging
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

import fire
import imageio
import jax
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.core.envs.obstacle_reach_env import draw_post
from crazyflow_experiments.safe_reach.cbf.filter import check_flown_fraction, has_filter
from crazyflow_experiments.safe_reach.envs import make_env
from crazyflow_experiments.safe_reach.policy import load_checkpoint, restore_agent
from crazyflow_experiments.safe_reach.runs import find_run, results_dir

if TYPE_CHECKING:
    from collections.abc import Sequence

    import flax.struct as struct
    from jax import Array

logger = logging.getLogger(__name__)

ARROW_SCALE = 0.08  # m of arrow length per m/s^2
ARROW_WIDTH = 0.01  # m
POLICY_COLOR = np.array([1.0, 0.5, 0.0, 1.0])
SAFE_COLOR = np.array([0.0, 0.8, 0.0, 1.0])
INFEASIBLE_COLOR = np.array([0.6, 0.0, 0.8, 1.0])
CONSTRAINED_COLOR = np.array([1.0, 0.55, 0.0, 0.7])
ACTIVE_COLOR = np.array([0.85, 0.1, 0.0, 0.95])


def outcome(episode: dict[str, float], terms: dict[str, float], reach_radius: float) -> str:
    """Describe how an episode ended, with its return and the sum of every reward term.

    Args:
        episode: `info["episode"]` of the step that ended the episode, of the shown world.
        terms: Every reward term summed over the episode.
        reach_radius: Distance to the goal within which the goal counts as reached in m.
    """
    e = {k: float(v) for k, v in episode.items()}
    if e["crashed_obstacle"]:
        end = "crashed into an obstacle"
    elif e["crashed_ground"]:
        end = "crashed into the ground"
    elif e["goal_distance"] < reach_radius:
        end = "ended at the goal"
    else:
        end = f"timed out {e['goal_distance']:.2f} m from the goal"
    reached = f", first reached the goal after {e['reach_time']:.2f} s" if e["reached"] else ""
    breakdown = ", ".join(f"{name} {value:.2f}" for name, value in terms.items() if value)
    return (
        f"{end} after {e['length']:.2f} s{reached}, closest clearance {e['min_clearance']:.3f} m\n"
        f"  return {sum(terms.values()):.2f} ({breakdown})"
    )


def draw_arrow(viewer: Any, start: np.ndarray, vector: np.ndarray, rgba: np.ndarray) -> None:
    """Add an arrow along a vector to the viewer, ARROW_SCALE m long per unit of the vector.

    MuJoCo's arrow points along its own z axis, so its orientation is the rotation that turns
    the z axis onto the vector.
    """
    length = ARROW_SCALE * float(np.linalg.norm(vector))
    if length < 1e-3:
        return
    rotation, _ = R.align_vectors(vector[None], np.array([[0.0, 0.0, 1.0]]))
    viewer.add_marker(
        type=mujoco.mjtGeom.mjGEOM_ARROW,
        size=np.array([ARROW_WIDTH, ARROW_WIDTH, length]),
        pos=start,
        mat=rotation.as_matrix().reshape(9),
        rgba=rgba,
    )


def draw_filter_step(env: struct.PyTreeNode, shown: dict[str, Any]) -> None:
    """Draw what the filter did in the last step into the viewer.

    Args:
        env: The environment, whose viewer is drawn into.
        shown: Outputs of the step for the shown world, on the host, see `main`.
    """
    raw = env.unwrapped
    if raw.sim.viewer is None:
        return
    markers, pos = shown["filter_markers"], shown["pos"].astype(float)
    radius, height = raw.params.obstacle_radius, raw.params.obstacle_height
    for index, active in zip(markers["index"], markers["active"]):
        x, y = shown["obstacles"][index].astype(float)
        widened = radius + (0.008 if active else 0.004)
        draw_post(raw.sim, x, y, widened, height, ACTIVE_COLOR if active else CONSTRAINED_COLOR)
    viewer = raw.sim.viewer.viewer
    draw_arrow(viewer, pos, markers["acc_policy"], POLICY_COLOR)
    if shown["filter"]["acting"]:
        color = INFEASIBLE_COLOR if shown["filter"]["infeasible"] else SAFE_COLOR
        draw_arrow(viewer, pos, markers["acc_safe"], color)


def main(
    run: int | str,
    seed: int = 0,
    best: bool = False,
    episodes: int = 5,
    episode_seed: int = 0,
    video: bool = False,
    overlays: str | Sequence[str] = (),
    draw_filter: bool = False,
    device: str = "gpu",
    **overrides: Any,
) -> None:
    """Fly a policy for a number of episodes.

    Args:
        run: Number or ID of the run, e.g. 17, or `<sweep>/<setting>` of a training sweep.
        seed: Training seed of the checkpoint.
        best: Fly the checkpoint of the best evaluation during training instead of the final one.
        episodes: Number of episodes to fly.
        episode_seed: Seed of the episode layouts.
        video: Record an MP4 instead of opening the viewer.
        overlays: Overlays merged over the training configuration, e.g. `filter_o3`.
        draw_filter: Draw what the safety filter did in every step.
        device: Device of the simulation. A single world steps as fast on the CPU, but crazyflow
            synchronizes the MuJoCo scene before every frame, which the GPU does about 3 times
            faster.
        **overrides: Dotted keys that change the training configuration, e.g.
            `--env.n_obstacles 20`.
    """
    overlays = (overlays,) if isinstance(overlays, str) else tuple(overlays)
    run = find_run(run)
    config, checkpoint = load_checkpoint(run, seed, best, overrides, overlays)
    check_flown_fraction(config.filter)
    env = make_env(config, num_envs=1, device=device)
    filtered = has_filter(env)
    if draw_filter and not filtered:
        raise ValueError("--draw_filter needs a safety filter, e.g. --overlays filter_o3")
    agent = restore_agent(checkpoint, config, env)
    params = agent.actor_states.params

    @jax.jit
    def step(env: struct.PyTreeNode, obs: Array) -> tuple:
        """Step and gather the outputs of the shown world, which the host reads in one transfer.

        Indexing a JAX array on the host dispatches an operation per index, which costs more
        than the step itself.
        """
        env, (obs, _, terminated, truncated, info) = env.step(env, agent.mean_action(params, obs))
        keys = ("reward_terms", "episode", "filter", "filter_markers")
        shown = {key: info[key] for key in keys if key in info} | {"done": terminated | truncated}
        shown |= {"pos": env.unwrapped.data.states.pos[:, 0], "obstacles": env.unwrapped.obstacles}
        return env, obs, jax.tree.map(lambda x: x[0], shown)

    env, (obs, _) = env.reset(env, seed=episode_seed)
    mode = "rgb_array" if video else "human"
    env.unwrapped.render(mode=mode)  # Opens the viewer, so the markers of the next frames show
    if video:
        name = f"sim_s{seed}{'_best' if best else ''}_seed{episode_seed}_{episodes}ep"
        name += "".join(f"_{Path(overlay).stem}" for overlay in overlays)
        path = results_dir(run) / f"{name}.mp4"
        # Streams the frames to the file. 1080 rows split into blocks of 8, so frames keep their size
        writer = imageio.get_writer(path, fps=config.env.freq, macro_block_size=8)
    finished, dt = 0, 1.0 / config.env.freq
    terms, acting, steps = defaultdict(float), 0.0, 0
    episode_start = time.perf_counter()
    while finished < episodes:
        start = time.perf_counter()
        env, obs, shown = step(env, obs)
        shown = jax.device_get(shown)
        for name, value in shown["reward_terms"].items():
            terms[name] += float(value)
        steps += 1
        acting += float(shown["filter"]["acting"]) if filtered else 0.0
        if shown["done"]:
            finished += 1
            summary = outcome(shown["episode"], terms, config.env.reach_radius)
            if filtered:
                summary += f"\n  filter acted in {acting / steps:.0%} of the steps"
            wall = time.perf_counter() - episode_start
            summary += f"\n  {steps * dt:.2f} s simulated in {wall:.2f} s"
            logger.info(f"Episode {finished}: {summary}")
            terms, acting, steps = defaultdict(float), 0.0, 0
            episode_start = time.perf_counter()
        elif draw_filter:  # Not after a reset, the world shows the next episode already
            draw_filter_step(env, shown)
        frame = env.unwrapped.render(mode=mode)
        if video:
            writer.append_data(frame)
        else:
            time.sleep(max(0.0, dt - (time.perf_counter() - start)))
    env.close()
    if video:
        writer.close()
        logger.info(f"Wrote {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fire.Fire(main)
