"""Obstacle layout, collision and rendering of the vision obstacle environment."""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before anything imports scipy
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pytest

from tests.conftest import module_requires_env

module_requires_env("vision")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
from crazyflow.sim.splat import SPLATS_KEY  # noqa: E402

from crazyflow_experiments.vision.scenes import splat  # noqa: E402
from crazyflow_experiments.vision_obstacles.env import (  # noqa: E402
    POLES_KEY,
    VisionObstacleEnv,
    build_render_fn,
)
from crazyflow_experiments.vision_obstacles.obstacles import (  # noqa: E402
    ObstacleParams,
    cylinder_sdf,
)

N_ENVS = 64
PARAMS = ObstacleParams(n_obstacles=6)


@pytest.fixture(scope="module")
def env() -> VisionObstacleEnv:
    """Environment with several poles per world, created once for the module."""
    return VisionObstacleEnv.create(
        scene=splat("lab", "lab_30k"), n_envs=N_ENVS, control="attitude", obstacle_params=PARAMS
    )


def assert_clear(obstacles: np.ndarray, start: np.ndarray, goal: np.ndarray):
    """Every obstacle surface keeps the free radius from start and goal, horizontally."""
    keep = PARAMS.obstacle_radius + PARAMS.free_radius
    for point in (start, goal):
        gap = np.linalg.norm(obstacles - point[:, None, :2], axis=-1)
        assert (gap > keep).all(), f"obstacle within {gap.min():.3f} m of start or goal"


def test_cylinder_sdf_is_the_distance_to_the_capped_cylinder():
    """Beside, above, diagonally off the rim and inside the cylinder."""
    radius, height = 0.05, 2.0
    axis = jp.zeros((4, 1, 2))
    points = jp.array(
        [
            [0.35, 0.0, 1.0],  # 0.3 m beside the mantle
            [0.0, 0.0, 2.2],  # 0.2 m above the top
            [0.35, 0.0, 2.4],  # off the rim, 0.3 out and 0.4 up
            [0.0, 0.01, 1.0],  # inside, 0.04 m from the mantle
        ]
    )
    sdf = np.asarray(cylinder_sdf(points, axis, radius, height))[:, 0]
    assert np.allclose(sdf, [0.3, 0.2, 0.5, -0.04], atol=1e-6), sdf


def test_obstacles_keep_clear_of_start_and_goal(env: VisionObstacleEnv):
    """At the reset and in the worlds the step resets, with a layout per world."""
    env, _ = env.reset(env, seed=0)
    obstacles = np.asarray(env.obstacles)
    assert obstacles.shape == (N_ENVS, PARAMS.n_obstacles, 2)
    assert_clear(obstacles, np.asarray(env.data.states.pos[:, 0]), np.asarray(env.goal_pos))
    assert not np.allclose(obstacles[0], obstacles[1]), "the worlds share their layout"

    # Random commands end episodes quickly, and every reset must draw a clear layout again
    key = jax.random.key(1)
    resets = 0
    for _ in range(40):
        key, action_key = jax.random.split(key)
        action = jax.random.uniform(action_key, (N_ENVS, 4), minval=-1.0, maxval=1.0)
        before = np.asarray(env.obstacles)
        env, (_, _, terminated, truncated, _) = env.step(env, action)
        done = np.asarray(terminated | truncated)
        after = np.asarray(env.obstacles)
        assert np.allclose(after[~done], before[~done]), "a running episode changed its layout"
        start, goal = np.asarray(env.data.states.pos[:, 0]), np.asarray(env.goal_pos)
        assert_clear(after[done], start[done], goal[done])
        resets += done.sum()
    assert resets > 0, "no episode ended, the reset layouts went untested"


def test_touching_a_pole_ends_the_episode(env: VisionObstacleEnv):
    """A drone placed against a pole crashes, the others keep flying."""
    env, _ = env.reset(env, seed=2)
    pole = env.obstacles[0, 0]
    # Inside the collision sphere's reach of the pole, at the height of the goals
    offset = PARAMS.obstacle_radius + 0.5 * PARAMS.drone_radius
    touching = jp.array([pole[0] + offset, pole[1], 1.0])
    pos = env.data.states.pos.at[0, 0].set(touching)
    env = env.replace(data=env.data.replace(states=env.data.states.replace(pos=pos)))
    hover = jp.zeros((N_ENVS, 4))  # Level attitude at hover thrust
    _, (_, _, terminated, _, info) = env.step(env, hover)
    assert bool(info["crashed_obstacle"][0]) and bool(terminated[0])
    assert not np.asarray(info["crashed_obstacle"][1:]).any(), "a free drone counted as crashed"


def test_poles_appear_in_the_camera_frame(env: VisionObstacleEnv):
    """A pole in front of the camera changes the middle of the image and nothing at its sides."""
    env, _ = env.reset(env, seed=3)
    n_scene = env.data.plugins[SPLATS_KEY].means.shape[0]
    n_pole = env.data.plugins[POLES_KEY][0].shape[0] // PARAMS.n_obstacles
    slices = tuple(
        (n_scene + k * n_pole, n_scene + (k + 1) * n_pole) for k in range(PARAMS.n_obstacles)
    )
    render = build_render_fn(env.sim, (80, 80), slices)
    # Every drone level at the same place, facing +x, the camera's view along the body x axis
    states = env.data.states.replace(
        pos=jp.broadcast_to(jp.array([-0.5, 0.0, 1.2]), env.data.states.pos.shape),
        quat=jp.broadcast_to(jp.array([0.0, 0.0, 0.0, 1.0]), env.data.states.quat.shape),
    )
    data = env.data.replace(states=states)
    far = jp.full((N_ENVS, PARAMS.n_obstacles, 2), 1e3)
    ahead = far.at[0, 0].set(jp.array([0.3, 0.0]))  # 0.8 m in front of world 0's camera
    images = np.asarray(render(data, ahead))
    empty = np.asarray(render(data, far))
    middle = np.abs(images[0, :, 35:45] - empty[0, :, 35:45]).mean()
    sides = np.abs(images[0, :, :10] - empty[0, :, :10]).mean()
    assert middle > 0.1, f"the pole ahead changed the image by only {middle:.3f}"
    assert sides < 1e-3, f"the image changed away from the pole by {sides:.4f}"
    assert np.allclose(images[1], empty[1], atol=1e-5), "the pole of world 0 shows in world 1"


def test_runs_without_obstacles():
    """With no poles the environment reduces to the plain reach task."""
    env = VisionObstacleEnv.create(
        scene=splat("lab", "lab_30k"),
        n_envs=4,
        control="attitude",
        obstacle_params=ObstacleParams(n_obstacles=0),
    )
    env, (obs, _) = env.reset(env, seed=0)
    assert env.obstacles.shape == (4, 0, 2)
    env, (obs, _, _, _, info) = env.step(env, jp.zeros((4, 4)))
    assert obs["frame"].shape == (4, 1, 64, 64)
    assert not np.asarray(info["crashed_obstacle"]).any()
