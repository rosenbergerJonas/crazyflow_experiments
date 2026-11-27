"""Check the barrier reward terms of the safe reach runs and the passive safety filter."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402

from crazyflow_experiments.core.envs.obstacle_reach_env import ObstacleReachEnv  # noqa: E402
from crazyflow_experiments.core.envs.wrappers import Wrapper  # noqa: E402
from crazyflow_experiments.safe_reach.cbf.constraints import CBFParams, check_command  # noqa: E402
from crazyflow_experiments.safe_reach.cbf.filter import (  # noqa: E402
    CBFFilter,
    FilterParams,
    filter_command,
)
from crazyflow_experiments.safe_reach.cbf.model import (  # noqa: E402
    DroneState,
    drone_model,
    drone_state,
)
from crazyflow_experiments.safe_reach.cbf.reward import CBFReward  # noqa: E402
from crazyflow_experiments.safe_reach.config import load_config, override  # noqa: E402

if TYPE_CHECKING:
    from crazyflow_experiments.safe_reach.cbf.model import DroneModel
    from crazyflow_experiments.safe_reach.config import Config

DRONE = "cf21B_500"
N = 4


@pytest.fixture(scope="module")
def model() -> DroneModel:
    return drone_model(DRONE)


def _env(config: Config, filtered: bool) -> Wrapper:
    """Reward wrapper over the environment, optionally filtered, with one obstacle at the origin."""
    env = ObstacleReachEnv.create(config.env, config.reward, num_envs=N, drone=DRONE, device="cpu")
    env, _ = env.reset(env, seed=0)
    n_total = config.env.n_total
    far = jp.stack([100.0 + 10.0 * jp.arange(n_total), jp.full(n_total, 100.0)], axis=-1)
    env = env.replace(obstacles=jp.broadcast_to(far.at[0].set(0.0), (N, n_total, 2)))
    if filtered:
        env = CBFFilter.create(env, config.filter, DRONE)
    return CBFReward.create(env, config.cbf_reward, DRONE)


def _place(env: Wrapper, pos: jax.Array, vel: jax.Array) -> Wrapper:
    data = env.unwrapped.data
    states = data.states.replace(pos=pos[:, None, :], vel=vel[:, None, :])
    return Wrapper.recursive_replace(env, data=data.replace(states=states))


def _approach(model: DroneModel) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Worlds 0 and 1 fly at the obstacle, 2 and 3 hover far from it, all commanding hover."""
    pos = jp.array([[0.0, 0.45, 1.0], [0.1, 0.5, 1.2], [3.0, 3.0, 1.0], [-3.0, 2.0, 1.5]])
    vel = jp.array([[0.0, -1.5, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    hover = jp.tile(jp.array([0.0, 0.0, 0.0, model.thrust_hover]), (N, 1))
    return pos, vel, hover


@pytest.mark.parametrize("overlay", ["reward_p0", "reward_o3"])
def test_violation_term_rates_the_command_in_the_state_it_is_given_in(
    overlay: str, model: DroneModel
):
    config = load_config(overlay, {"cbf_reward.violation.weight": 1.0})
    pos, vel, hover = _approach(model)
    env = _place(_env(config, filtered=False), pos, vel)
    v = config.cbf_reward.violation
    lag, r_safe = v.lag_tau_scale * model.lag_tau, config.env.contact_distance + v.margin
    params = CBFParams.create(v.alpha1, v.alpha2, v.alpha3_tau, lag, r_safe)
    obstacles = env.unwrapped.obstacles
    expected = check_command(
        drone_state(env), hover, obstacles, model, params, v.order, 8
    ).violation
    _, (*_, terminated, _, info) = env.step(env, hover)
    term = np.asarray(info["reward_terms"]["cbf_violation"])
    assert not np.any(terminated)
    assert np.allclose(term, expected, atol=1e-5)
    assert np.all(term[:2] < 0) and np.all(term[2:] == 0)  # Only the approaching worlds violate


def test_order3_filter_command_has_no_order3_violation(model: DroneModel):
    """With the same rates, the command the order-3 filter passes on satisfies the order-3 term.

    This holds where the filter keeps the policy's thrust, which sets the current acceleration of
    the order-3 constraints, so the floor barrier is off.
    """
    config = load_config(["filter_o3", "reward_o3"], {"filter.floor_alpha": 0.0})
    contact = config.env.contact_distance
    params = FilterParams.create(config.filter, model, contact)
    v = config.cbf_reward.violation
    lag = v.lag_tau_scale * model.lag_tau
    reward_params = CBFParams.create(v.alpha1, v.alpha2, v.alpha3_tau, lag, contact + v.margin)
    rng = np.random.default_rng(0)
    n = 256
    angle = rng.uniform(0, 2 * np.pi, n)
    radius = rng.uniform(0.25, 0.6, n)
    pos = np.column_stack([radius * np.cos(angle), radius * np.sin(angle), np.ones(n)])
    tilt = rng.uniform(-0.3, 0.3, (n, 2))
    quat = jax.scipy.spatial.transform.Rotation.from_euler(
        "xyz", np.column_stack([tilt, np.zeros(n)])
    ).as_quat()
    state = DroneState(
        jp.asarray(pos), jp.asarray(rng.uniform(-2, 2, (n, 3))), quat, jp.zeros((n, 3))
    )
    command = np.column_stack(
        [rng.uniform(-0.8, 0.8, (n, 2)), np.zeros(n), rng.uniform(0.3, 0.6, n)]
    )
    command = jp.asarray(command, dtype=jp.float32)
    obstacles = jp.zeros((n, 1, 2))
    safe, stats, _ = filter_command(state, command, obstacles, model, params, 3, 8, "keep_thrust")
    violation = check_command(state, safe, obstacles, model, reward_params, 3, 8).violation
    feasible = ~np.asarray(stats["infeasible"], dtype=bool)
    assert np.sum(stats["acting"]) >= 30  # The filter changes a good share of the commands
    assert np.all(np.asarray(violation)[feasible] > -1e-2)
    raw = check_command(state, command, obstacles, model, reward_params, 3, 8).violation
    assert np.mean(raw) < np.mean(violation) - 1.0  # The policy's commands violate it clearly


def test_intervention_term_follows_the_filter_correction(model: DroneModel):
    config = load_config(["filter_o3", "intervention"])
    pos, vel, hover = _approach(model)
    env = _place(_env(config, filtered=True), pos, vel)
    _, (*_, info) = env.step(env, hover)
    term, correction = np.asarray(info["reward_terms"]["cbf_intervention"]), info["filter"]
    weight, sigma = config.cbf_reward.intervention.weight, config.cbf_reward.intervention.sigma
    expected = weight * (np.exp(-(np.asarray(correction["correction"]) ** 2) / sigma**2) - 1)
    assert np.allclose(term, expected, atol=1e-6)
    assert np.all(term[:2] < 0) and np.all(term[:2] >= -weight) and np.all(term[2:] == 0)


def test_intervention_term_needs_a_filter():
    with pytest.raises(ValueError, match="filter.enabled"):
        _env(load_config("intervention"), filtered=False)


def test_passive_filter_reports_but_does_not_change_the_flight(model: DroneModel):
    passive = load_config(["filter_o3", "filter_passive"])
    pos, vel, hover = _approach(model)
    reports = _place(_env(passive, filtered=True), pos, vel)
    plain = _place(_env(override(passive, {"filter.enabled": False}), filtered=False), pos, vel)
    for _ in range(5):
        reports, (*_, info) = reports.step(reports, hover)
        plain, _ = plain.step(plain, hover)
    assert np.allclose(reports.unwrapped.data.states.pos, plain.unwrapped.data.states.pos)
    assert np.any(np.asarray(info["filter"]["acting"]) > 0)  # It would have acted


def test_barrier_terms_are_zero_on_a_crash(model: DroneModel):
    config = load_config(["reward_o3", "filter_o3", "intervention"])
    _, _, hover = _approach(model)
    inside = jp.array([[0.0, 0.1, 1.0]] * N)  # Within the contact distance of the obstacle
    env = _place(_env(config, filtered=True), inside, jp.zeros((N, 3)))
    _, (*_, terminated, _, info) = env.step(env, hover)
    assert np.all(terminated)
    for name in ("cbf_velocity", "cbf_violation", "cbf_intervention"):
        assert np.all(np.asarray(info["reward_terms"][name]) == 0), name


def test_order3_violation_takes_the_settled_acceleration():
    term = load_config("reward_o3").cbf_reward.violation
    with pytest.raises(ValueError, match="order 3"):
        dataclasses.replace(term, acceleration="predicted")
