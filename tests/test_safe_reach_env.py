"""Check the obstacle reach environment, its reward terms and the barrier of the safe reach runs."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

if TYPE_CHECKING:
    from crazyflow_experiments.safe_reach.config import Config

module_requires_env("safe-reach")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from crazyflow_experiments.core.envs.drone_env import DroneEnv  # noqa: E402
from crazyflow_experiments.core.envs.obstacle_reach_env import (  # noqa: E402
    FAR_AWAY,
    ObstacleReachEnv,
    ObstacleReachParams,
    clearance,
    hover_rotor_state,
    nearest_offsets,
)
from crazyflow_experiments.core.envs.wrappers import ActionPenalty, Wrapper  # noqa: E402
from crazyflow_experiments.safe_reach.cbf.barrier import obstacle_barrier  # noqa: E402
from crazyflow_experiments.safe_reach.config import load_config  # noqa: E402
from crazyflow_experiments.safe_reach.envs import make_env  # noqa: E402

N_ENVS = 8


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config()


@pytest.fixture(scope="module")
def env(config: Config) -> ObstacleReachEnv:
    """The bare environment, reset, taking physical attitude commands."""
    env = ObstacleReachEnv.create(
        config.env, config.reward, num_envs=N_ENVS, drone=config.drone.model, device="cpu"
    )
    env, _ = env.reset(env, seed=0)
    return env


@pytest.fixture(scope="module")
def wrapped(config: Config) -> Wrapper:
    """The environment with the full wrapper stack of the runs, reset."""
    env = make_env(config, num_envs=N_ENVS, device="cpu")
    env, _ = env.reset(env, seed=0)
    return env


def _hover(config: Config) -> jax.Array:
    """Attitude command [roll, pitch, yaw, thrust] that holds the drone level in hover."""
    thrust = float(hover_rotor_state(config.drone.dynamics, config.drone.model))
    return jp.tile(jp.array([0.0, 0.0, 0.0, thrust]), (N_ENVS, 1))


def _place(env: ObstacleReachEnv | Wrapper, pos: jax.Array, vel: jax.Array) -> Wrapper:
    """Set position and velocity of the drone in every world, keeping the rest of the state."""
    data = env.unwrapped.data
    states = data.states.replace(pos=pos[:, None, :], vel=vel[:, None, :])
    return Wrapper.recursive_replace(env, data=data.replace(states=states))


def test_fence_closes_the_field(env: ObstacleReachEnv, config: Config):
    params = config.env
    posts = np.asarray(env.obstacles[:, params.n_obstacles :])
    assert np.allclose(posts, posts[0])  # The same fence in every world
    x = np.sort(posts[0, :, 0])
    assert np.isclose(x.max(), params.field_max[0] + (params.n_fence_posts // 2 - 1) * 0.25)
    gaps = np.diff(x[x > 0]) - 2 * params.obstacle_radius
    assert np.all(gaps < 2 * params.drone_radius)
    with pytest.raises(ValueError, match="wide enough"):
        dataclasses.replace(params, fence_spacing=0.5)
    with pytest.raises(ValueError, match="must be even"):
        dataclasses.replace(params, n_fence_posts=3)


def test_nearest_offsets_sorts_and_pads():
    pos = jp.zeros((1, 2))
    obstacles = jp.array([[[3.0, 0.0], [0.0, 1.0], [0.0, -2.0]]])
    offsets = np.asarray(nearest_offsets(pos, obstacles, 2)).reshape(2, 2)
    assert np.allclose(offsets, [[0.0, 1.0], [0.0, -2.0]])
    padded = np.asarray(nearest_offsets(pos, obstacles, 4)).reshape(4, 2)
    assert np.allclose(padded[:3], [[0.0, 1.0], [0.0, -2.0], [3.0, 0.0]])
    assert np.allclose(padded[3], FAR_AWAY)
    blind = np.asarray(nearest_offsets(pos, obstacles[:, :0], 2))  # What a blind policy sees
    assert np.allclose(blind, FAR_AWAY)


def test_clearance_is_zero_at_contact():
    obstacles = jp.zeros((1, 1, 2))
    pos = jp.array([[0.3, 0.4]])
    assert np.isclose(float(clearance(pos, obstacles, 0.5)[0, 0]), 0.0, atol=1e-6)


def test_crashes_end_episodes_and_resample_only_those_worlds(env: ObstacleReachEnv, config: Config):
    params = config.env
    pos = env.start_pos
    pos = pos.at[0].set(jp.append(env.obstacles[0, 0], 1.0))  # Inside an obstacle
    pos = pos.at[1, 2].set(-0.05)  # Below the floor
    pos = pos.at[2].set(env.goal_pos[2])  # At the goal
    crashing = _place(env, pos, jp.zeros((N_ENVS, 3)))
    stepped, (_, reward, terminated, truncated, info) = crashing.step(crashing, _hover(config))
    episode, terms = info["episode"], info["reward_terms"]

    assert terminated.tolist()[:3] == [True, True, False]
    assert bool(episode["crashed_obstacle"][0]) and not bool(episode["crashed_ground"][0])
    assert bool(episode["crashed_ground"][1]) and not bool(episode["crashed_obstacle"][1])
    assert np.allclose(reward[:2], config.reward.crash)
    assert all(np.allclose(terms[name][:2], 0.0) for name in terms if name != "crash")
    assert bool(episode["reached"][2])
    assert np.isclose(float(episode["reach_time"][2]), 1 / params.freq)
    # Only the crashed worlds start a new episode with a new layout
    changed = np.any(np.asarray(stepped.obstacles != env.obstacles), axis=(1, 2))
    assert changed.tolist() == np.asarray(terminated | truncated).tolist()
    assert bool(stepped.reached[2]) and not bool(stepped.reached[0])


def test_episodes_truncate_and_reward_is_the_sum_of_its_terms(wrapped: Wrapper, config: Config):
    n_steps = int(config.env.max_episode_time * config.env.freq) + 1

    def step(env: Wrapper, key: jax.Array) -> tuple[Wrapper, tuple]:
        action = jax.random.uniform(key, (N_ENVS, 4), minval=-0.3, maxval=0.3)
        env, (_, reward, terminated, truncated, info) = env.step(env, action)
        done = terminated | truncated
        return env, (reward, sum(info["reward_terms"].values()), done, info["episode"]["length"])

    keys = jax.random.split(jax.random.key(1), n_steps)
    _, (reward, terms, done, length) = jax.lax.scan(step, wrapped, keys)
    assert np.allclose(reward, terms, atol=1e-6)
    assert np.all(np.any(done, axis=0))  # Every world finished an episode, at the latest by time
    assert np.all(np.asarray(length)[np.asarray(done)] <= config.env.max_episode_time + 1e-6)


def test_progress_is_the_distance_gained_and_restarts_with_every_episode(config: Config):
    weight = 2.0
    reward = dataclasses.replace(config.reward, progress=weight)
    env = ObstacleReachEnv.create(
        config.env, reward, num_envs=N_ENVS, drone=config.drone.model, device="cpu"
    )
    env, (obs, _) = env.reset(env, seed=3)
    n_steps = int(config.env.max_episode_time * config.env.freq) + 20  # Past the first episode

    def step(carry: tuple, key: jax.Array) -> tuple[tuple, tuple]:
        env, obs = carry
        before = jp.linalg.norm(obs["goal_offset"], axis=-1)  # A reset world's new start distance
        action = _hover(config) + jax.random.uniform(key, (N_ENVS, 4), minval=-0.2, maxval=0.2)
        env, (obs, _, terminated, truncated, info) = env.step(env, action)
        after = info["episode"]["goal_distance"]  # Before the automatic reset
        return (env, obs), (info["reward_terms"]["progress"], before, after, terminated, truncated)

    keys = jax.random.split(jax.random.key(4), n_steps)
    _, (progress, before, after, terminated, truncated) = jax.lax.scan(step, (env, obs), keys)
    progress, before, after = np.asarray(progress), np.asarray(before), np.asarray(after)
    crashed, done = np.asarray(terminated), np.asarray(terminated | truncated)
    assert crashed.any() and done[:-1].any(axis=0).all()  # Crashes and a reset in every world
    # The first step of a new episode is measured from its start, which `before` takes from the
    # observation of the reset, so a stale distance of the old episode fails here as well
    expected = np.where(crashed, 0.0, weight * (before - after))
    assert np.allclose(progress, expected, atol=1e-5)


def test_velocity_term_penalizes_fast_approach_only(wrapped: Wrapper, config: Config):
    term = config.cbf_reward.velocity
    # One obstacle at the origin, all others far away
    n_total = config.env.n_total
    far = jp.stack([100.0 + 10.0 * jp.arange(n_total), jp.full(n_total, 100.0)], axis=-1)
    obstacles = jp.broadcast_to(far.at[0].set(0.0), (N_ENVS, n_total, 2))
    env = Wrapper.recursive_replace(wrapped, obstacles=obstacles)
    # 0.1 m outside the safe boundary, even worlds flying towards the obstacle at 1 m/s, odd away
    r_safe = config.env.contact_distance + term.margin
    speed = jp.where(jp.arange(N_ENVS) % 2 == 0, -1.0, 1.0)
    pos = jp.stack([jp.full(N_ENVS, r_safe + 0.1), jp.zeros(N_ENVS), jp.ones(N_ENVS)], axis=-1)
    vel = jp.stack([speed, jp.zeros(N_ENVS), jp.zeros(N_ENVS)], axis=-1)
    env = _place(env, pos, vel)
    _, (*_, terminated, _, info) = env.step(env, jp.zeros((N_ENVS, 4)))
    assert not np.any(terminated)
    r_velocity = np.asarray(info["reward_terms"]["cbf_velocity"])
    # Approaching: h_dot + alpha * h is about -1 + 2 * 0.08 after the step
    assert np.all((r_velocity[0::2] < -0.6 * term.weight) & (r_velocity[0::2] > -term.weight))
    assert np.allclose(r_velocity[1::2], 0.0)


def test_barrier_derivative_matches_finite_differences():
    key_pos, key_vel, key_obs = jax.random.split(jax.random.key(0), 3)
    pos = jax.random.uniform(key_pos, (16, 2), minval=-1.0, maxval=1.0)
    vel = jax.random.uniform(key_vel, (16, 2), minval=-2.0, maxval=2.0)
    obstacles = jax.random.uniform(key_obs, (16, 5, 2), minval=-1.0, maxval=1.0)
    dt = 1e-3
    barrier = obstacle_barrier(pos, vel, obstacles, 0.2)
    ahead = obstacle_barrier(pos + dt * vel, vel, obstacles, 0.2)
    assert np.allclose((ahead.h - barrier.h) / dt, barrier.h_dot, atol=5e-2)
    assert np.allclose(np.linalg.norm(barrier.normal, axis=-1), 1.0, atol=1e-5)


def test_params_reject_inverted_boxes(config: Config):
    with pytest.raises(ValueError, match="goal_min"):
        dataclasses.replace(config.env, goal_min=(1.0, 0.0, 0.0), goal_max=(0.0, 0.0, 1.0))
    assert isinstance(config.env, ObstacleReachParams)


INIT_ACTION = (0.0, 0.0, 0.0, 0.3)


def _hold(env: Wrapper, action: jax.Array, steps: int) -> list[tuple]:
    """Step with one action and keep the observation, reward terms and info of every step."""
    out = []
    for _ in range(steps):
        env, (obs, _, terminated, truncated, info) = env.step(env, action)
        out.append((obs, terminated | truncated, info))
    return out


def test_action_penalty_restarts_episodes_that_reset_within_the_step(config: Config):
    params = dataclasses.replace(config.env, max_episode_time=0.1)  # 5 steps
    env = ObstacleReachEnv.create(params, config.reward, num_envs=2, drone=config.drone.model)
    env = ActionPenalty.create(env, init_last_actions=INIT_ACTION, d_act_coefs=(1.0,) * 4)
    env, _ = env.reset(env, seed=0)
    action = jp.tile(jp.array([0.1, -0.1, 0.0, 0.5]), (2, 1))
    steps = _hold(env, action, 6)
    obs, done, info = steps[4]
    assert np.all(done)
    assert np.allclose(obs["last_actions"][:, 0], INIT_ACTION)  # The new episode starts afresh
    assert np.allclose(info["final_obs"]["last_actions"][:, 0], action)  # The old one ended so
    # The first step of the new episode is penalized against the initial action
    expected = -np.sum((np.asarray(action) - np.array(INIT_ACTION)) ** 2, axis=-1)
    assert np.allclose(steps[5][2]["reward_terms"]["action_rate"], expected)
    assert np.allclose(steps[3][0]["last_actions"][:, 0], action)  # Within an episode it is kept


def test_action_penalty_restarts_episodes_that_reset_in_the_next_step():
    env = DroneEnv.create(
        num_envs=2, max_episode_time=0.1, dynamics="so_rpy", control="attitude", freq=50
    )
    env = ActionPenalty.create(env, init_last_actions=INIT_ACTION)
    env, _ = env.reset(env, seed=0)
    action = jp.tile(jp.array([0.0, 0.0, 0.0, 0.45]), (2, 1))
    steps = _hold(env, action, 6)
    assert np.all(steps[4][1])  # Marked as done in step 5, reset at the start of step 6
    assert np.allclose(steps[4][0]["last_actions"][:, 0], action)
    assert np.allclose(steps[5][0]["last_actions"][:, 0], INIT_ACTION)
