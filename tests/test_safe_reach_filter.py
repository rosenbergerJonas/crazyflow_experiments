"""Check the drone model, the barrier constraints and the safety filter of the safe reach runs."""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
from crazyflow.dynamics import load_params  # noqa: E402
from crazyflow.sim import Dynamics, Sim  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.spatial.transform import Rotation as R  # noqa: E402

from crazyflow_experiments.core.envs.obstacle_reach_env import ObstacleReachEnv  # noqa: E402
from crazyflow_experiments.core.envs.wrappers import Wrapper  # noqa: E402
from crazyflow_experiments.safe_reach.cbf.constraints import (  # noqa: E402
    CBFParams,
    floor_bound,
    obstacle_constraints,
)
from crazyflow_experiments.safe_reach.cbf.filter import (  # noqa: E402
    CBFFilter,
    FilterConfig,
    FilterParams,
    check_flown_fraction,
    filter_command,
    set_filter_params,
    solve_qp,
    vertical_acc,
)
from crazyflow_experiments.safe_reach.cbf.model import (  # noqa: E402
    DroneState,
    acc_to_command,
    attitude_model,
    command_to_acc,
    drone_model,
    predicted_acc,
    up_axis,
)
from crazyflow_experiments.safe_reach.config import load_config, override  # noqa: E402

if TYPE_CHECKING:
    from crazyflow_experiments.safe_reach.cbf.model import DroneModel
    from crazyflow_experiments.safe_reach.config import Config

DRONE = "cf21B_500"
DT_SIM = 1.0 / 500


@pytest.fixture(scope="module")
def model() -> DroneModel:
    return drone_model(DRONE)


@pytest.fixture(scope="module")
def config() -> Config:
    return load_config("filter_o3")


def _random_commands(model: DroneModel, n: int, seed: int = 0) -> np.ndarray:
    """Commands with settled tilts below 60 deg and thrusts within the limits."""
    rng = np.random.default_rng(seed)
    angle = rng.uniform(-1.0, 1.0, (n, 2)) / np.array(model.gain)
    thrust = rng.uniform(model.thrust_min, model.thrust_max, n)
    return np.column_stack([angle, np.zeros(n), thrust]).astype(np.float32)


# region Model
def test_model_reads_the_so_rpy_parameters(model: DroneModel):
    params = load_params(Dynamics.so_rpy, DRONE)
    k1, k2, k3 = (params[k][0] for k in ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef"))
    assert np.isclose(model.k_thrust, params["cmd_f_coef"] / params["mass"])
    assert np.isclose(model.gain[0], -k3 / k1)
    assert np.isclose(model.lag_tau, k2 / k1) and 0.09 < model.lag_tau < 0.12
    assert np.isclose(model.thrust_min, 4 * params["thrust_min"])
    assert np.isclose(model.c_min, model.k_thrust * model.thrust_min + model.k_drift)


def test_settled_attitude_acceleration_and_lag_in_the_simulator(model: DroneModel):
    """A held command settles at gain times the command with the model's acceleration.

    The roll trails the command by tau on average.
    """
    commands = _random_commands(model, 4, seed=1)
    sim = Sim(n_worlds=4, drone=DRONE, dynamics="so_rpy", control="attitude", freq=500,
              attitude_freq=500, device="cpu")  # fmt: skip
    high = sim.data.states.pos.at[..., 2].set(50.0)  # Far above the floor
    sim.data = sim.data.replace(states=sim.data.states.replace(pos=high))
    roll, n_steps = [], 1000
    for _ in range(n_steps):
        sim.attitude_control(jp.asarray(commands)[:, None, :])
        vel_before = np.asarray(sim.data.states.vel[:, 0])
        sim.step(1)
        roll.append(R.from_quat(np.asarray(sim.data.states.quat[:, 0])).as_euler("xyz")[:, 0])
    acc = (np.asarray(sim.data.states.vel[:, 0]) - vel_before) / DT_SIM
    settled = np.array(model.gain) * commands[:, :2]
    rpy = R.from_quat(np.asarray(sim.data.states.quat[:, 0])).as_euler("xyz")
    assert np.allclose(rpy[:, :2], settled, atol=1e-3)
    expected = np.asarray(command_to_acc(jp.asarray(commands), jp.asarray(rpy[:, 2]), model))
    assert np.allclose(acc, expected, atol=1e-2)
    # Area between the settled roll and the step response, relative to the settled roll
    area = np.sum(settled[:, 0][None, :] - np.array(roll), axis=0) * DT_SIM / settled[:, 0]
    assert np.allclose(area, model.lag_tau, rtol=0.03)


def test_predicted_acceleration_matches_the_simulator(model: DroneModel):
    """A held command gives the predicted mean acceleration of the third control step.

    The drone starts tilted and rotating, and a long horizon reaches the settled acceleration.
    """
    n, freq, horizon = 4, 50, 3
    sim = Sim(n_worlds=n, drone=DRONE, dynamics="so_rpy", control="attitude", freq=500,
              attitude_freq=500, device="cpu")  # fmt: skip
    high = sim.data.states.pos.at[..., 2].set(50.0)
    sim.data = sim.data.replace(states=sim.data.states.replace(pos=high))
    for command in (_random_commands(model, n, seed=8), _random_commands(model, n, seed=9)):
        sim.attitude_control(jp.asarray(command)[:, None, :])
        sim.step(25)  # Half a settling, so the drone is tilted and rotating
    s = sim.data.states
    state = DroneState(s.pos[:, 0], s.vel[:, 0], s.quat[:, 0], s.ang_vel[:, 0])
    command = jp.asarray(_random_commands(model, n, seed=10))
    vel = []
    for _ in range(horizon):
        vel.append(np.asarray(sim.data.states.vel[:, 0]))
        sim.attitude_control(command[:, None, :])
        sim.step(500 // freq)
    measured = (np.asarray(sim.data.states.vel[:, 0]) - vel[-1]) * freq
    attitude = attitude_model(DRONE, 500, freq)
    predicted = predicted_acc(command, state, model, attitude, horizon)
    assert np.allclose(predicted, measured, atol=0.05)
    yaw = R.from_quat(np.asarray(state.quat)).as_euler("xyz")[:, 2]
    settled = command_to_acc(command, jp.asarray(yaw), model)
    late = predicted_acc(command, state, model, attitude, 100)  # 2 s, the attitude has settled
    assert np.allclose(late[:, :2], settled[:, :2], atol=0.05)


# region Conversion
def test_up_axis_is_the_third_column_of_the_rotation():
    rpy = np.random.default_rng(2).uniform(-1.4, 1.4, (16, 3))
    expected = R.from_euler("xyz", rpy).as_matrix()[..., 2]
    assert np.allclose(up_axis(*jp.asarray(rpy.T)), expected, atol=1e-6)


def test_command_and_acceleration_convert_into_each_other(model: DroneModel):
    commands = _random_commands(model, 64, seed=3)
    yaw = jp.asarray(np.random.default_rng(4).uniform(-np.pi, np.pi, 64), dtype=jp.float32)
    acc = command_to_acc(jp.asarray(commands), yaw, model)
    back = acc_to_command(acc, yaw, jp.asarray(commands[:, 2]), model)
    assert np.allclose(back, commands, atol=2e-4)


def test_hover_needs_the_hover_thrust_without_tilt(model: DroneModel):
    command = acc_to_command(jp.zeros((1, 3)), jp.zeros(1), jp.zeros(1), model)
    assert np.allclose(command, [[0.0, 0.0, 0.0, model.thrust_hover]], atol=1e-6)


def test_unreachable_accelerations_give_commands_within_the_limits(model: DroneModel):
    rng = np.random.default_rng(5)
    acc = jp.asarray(rng.normal(0.0, 30.0, (256, 3)), dtype=jp.float32)
    command = np.asarray(acc_to_command(acc, jp.zeros(256), jp.zeros(256), model))
    assert np.all(np.isfinite(command))
    assert np.all(np.abs(command[:, :2]) <= np.array(model.angle_cmd_max) + 1e-6)
    assert np.all((command[:, 3] >= model.thrust_min) & (command[:, 3] <= model.thrust_max + 1e-6))
    # Too much thrust keeps the horizontal acceleration and gives up climbing
    strong = jp.array([[5.0, 0.0, 30.0]])
    reached = command_to_acc(acc_to_command(strong, jp.zeros(1), jp.zeros(1), model), 0.0, model)
    assert np.isclose(reached[0, 0], 5.0, atol=1e-3) and reached[0, 2] < 30.0


# region Constraints
def _barrier_along(
    trajectory: Callable, obstacle: np.ndarray, r_safe: float, t: np.ndarray
) -> np.ndarray:
    """Barrier value h(t) of one obstacle along a horizontal trajectory, in float64."""
    return np.linalg.norm(trajectory(t) - obstacle, axis=-1) - r_safe


def test_constraints_match_finite_differences_of_the_barrier():
    """n^T a_cmd - b is psi_2 for order 2 and tau (psi_2_dot + alpha3 psi_2) for order 3."""
    rng = np.random.default_rng(6)
    p0, v0, a0, a_cmd = (rng.normal(0.0, s, 2) for s in (1.0, 1.0, 3.0, 3.0))
    obstacle, r_safe = rng.normal(0.0, 1.0, 2) + 3.0, 0.25
    alpha1, alpha2, alpha3, tau = 2.0, 3.0, 9.0, 0.1
    params = CBFParams.create(alpha1, alpha2, alpha3 * tau, tau, r_safe)

    def lagged(t: np.ndarray) -> np.ndarray:  # a_dot = (a_cmd - a) / tau from a0
        t = np.asarray(t)[..., None]
        decay = tau * (t - tau * (1.0 - np.exp(-t / tau)))
        return p0 + v0 * t + 0.5 * a_cmd * t**2 + (a0 - a_cmd) * decay

    def psi_2(t: float, trajectory: Callable, dt: float = 1e-4) -> float:
        h = _barrier_along(trajectory, obstacle, r_safe, t + dt * np.arange(-2, 3))
        h_dot, h_ddot = (h[3] - h[1]) / (2 * dt), (h[3] - 2 * h[2] + h[1]) / dt**2
        return h_ddot + (alpha1 + alpha2) * h_dot + alpha1 * alpha2 * h[2]

    def residual(order: int, acc_now: np.ndarray) -> float:
        args = (jp.asarray(p0[None]), jp.asarray(v0[None]), jp.asarray(acc_now[None]))
        c = obstacle_constraints(*args, jp.asarray(obstacle[None, None]), params, order)
        return float(jp.sum(c.normal[0, 0] * a_cmd) - c.bound[0, 0])

    def at_once(t: np.ndarray) -> np.ndarray:  # a = a_cmd from the start
        t = np.asarray(t)[..., None]
        return p0 + v0 * t + 0.5 * a_cmd * t**2

    assert np.isclose(residual(2, a0), psi_2(0.0, at_once), rtol=1e-3, atol=1e-3)
    dt = 1e-3
    psi_2_dot = (psi_2(dt, lagged) - psi_2(-dt, lagged)) / (2 * dt)
    expected = tau * (psi_2_dot + alpha3 * psi_2(0.0, lagged))
    assert np.isclose(residual(3, a0), expected, rtol=1e-3, atol=1e-2)


def test_floor_bound_is_off_without_rate():
    assert np.isclose(floor_bound(1.0, -1.0, 4.0, 0.2), 8.0 - 16.0 * 0.8)
    assert floor_bound(1.0, -1.0, 0.0, 0.2) == -np.inf


# region QP
def test_single_constraint_is_the_projection():
    acc = jp.array([[1.0, 0.0], [-1.0, 2.0]])
    normal = jp.array([[[1.0, 0.0]], [[0.6, 0.8]]])
    bound = jp.array([[2.0], [0.0]])
    safe, active, conflict = solve_qp(acc, normal, bound)
    assert np.allclose(safe, [[2.0, 0.0], [-1.0, 2.0]])  # The second one is already safe
    assert np.array_equal(active[:, 0], [True, False]) and not np.any(conflict)


def test_qp_matches_a_numerical_solver():
    rng = np.random.default_rng(7)
    n, k = 32, 4
    acc = rng.normal(0.0, 3.0, (n, 2))
    angle = rng.uniform(-np.pi, np.pi, (n, k))
    normal = np.stack([np.cos(angle), np.sin(angle)], axis=-1)
    bound = rng.normal(-1.0, 2.0, (n, k))
    safe, _, conflict = map(np.asarray, solve_qp(*map(jp.asarray, (acc, normal, bound))))
    checked = 0
    for i in np.flatnonzero(~conflict):
        constraints = {"type": "ineq", "fun": lambda a, i=i: normal[i] @ a - bound[i]}
        result = minimize(lambda a, i=i: np.sum((a - acc[i]) ** 2), acc[i], method="SLSQP",
                          constraints=constraints, options={"ftol": 1e-12})  # fmt: skip
        if result.success:
            assert np.allclose(safe[i], result.x, atol=1e-3), i
            checked += 1
    assert checked > n // 2


def test_contradicting_constraints_fall_back_to_the_nearest_obstacle():
    normal = jp.array([[[1.0, 0.0], [-1.0, 0.0]]])  # a_x >= 1 and -a_x >= 1
    safe, _, conflict = solve_qp(jp.zeros((1, 2)), normal, jp.array([[1.0, 1.0]]))
    assert bool(conflict[0]) and np.allclose(safe, [[1.0, 0.0]])


# region Filter
def _state(pos: list[float], vel: list[float]) -> DroneState:
    level = jp.array([[0.0, 0.0, 0.0, 1.0]])
    return DroneState(jp.array([pos]), jp.array([vel]), level, jp.zeros((1, 3)))


def _params(config: Config, model: DroneModel) -> FilterParams:
    return FilterParams.create(config.filter, model, config.env.contact_distance)


def test_safe_commands_pass_unchanged(config: Config, model: DroneModel):
    hover = jp.array([[0.01, -0.02, 0.0, model.thrust_hover]])
    obstacles = jp.array([[[5.0, 5.0], [-5.0, 3.0]]])
    out, stats, _ = filter_command(
        _state([0.0, 0.0, 1.0], [0.0, 0.0, 0.0]), hover, obstacles, model,
        _params(config, model), order=3, k=2, vertical="keep_thrust",
    )  # fmt: skip
    assert np.array_equal(out, hover) and not stats["acting"][0]


def test_vertical_rules(model: DroneModel):
    acc_policy = jp.array([[3.0, 0.0, 1.0]])
    acc_xy = jp.array([[1.0, 0.0]])
    assert np.isclose(vertical_acc(acc_policy, acc_xy, model.gravity, "keep_acc_z")[0], 1.0)
    a_z = vertical_acc(acc_policy, acc_xy, model.gravity, "keep_thrust")[0]
    thrust = np.linalg.norm([3.0, 0.0, 1.0 + model.gravity])
    assert np.isclose(np.linalg.norm([1.0, 0.0, a_z + model.gravity]), thrust)


def _filtered_env(config: Config, n: int) -> tuple[ObstacleReachEnv, CBFFilter]:
    """A bare environment and the same one with the filter, one obstacle at the origin."""
    env = ObstacleReachEnv.create(config.env, config.reward, num_envs=n, drone=DRONE, device="cpu")
    env, _ = env.reset(env, seed=0)
    n_total = config.env.n_total
    far = jp.stack([100.0 + 10.0 * jp.arange(n_total), jp.full(n_total, 100.0)], axis=-1)
    env = env.replace(obstacles=jp.broadcast_to(far.at[0].set(0.0), (n, n_total, 2)))
    return env, CBFFilter.create(env, config.filter, DRONE)


def _fly(env: Wrapper | ObstacleReachEnv, pos: jax.Array, vel: jax.Array, command: jax.Array,
         steps: int) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Hold a command from a state and return which worlds crashed into obstacle or ground."""
    data = env.unwrapped.data
    states = data.states.replace(pos=pos[:, None, :], vel=vel[:, None, :])
    env = Wrapper.recursive_replace(env, data=data.replace(states=states))

    def step(carry: tuple, _: None) -> tuple[tuple, None]:
        env, obstacle, ground = carry
        env, (*_, info) = env.step(env, command)
        episode = info["episode"]
        return (
            env,
            obstacle | episode["crashed_obstacle"],
            ground | episode["crashed_ground"],
        ), None

    n = pos.shape[0]
    start = (env, jp.zeros(n, dtype=bool), jp.zeros(n, dtype=bool))
    (_, obstacle, ground), _ = jax.lax.scan(step, start, length=steps)
    return np.asarray(obstacle), np.asarray(ground)


@pytest.mark.parametrize("preset", ["filter_f2", "filter_o3", "filter_o3a"])
def test_filter_stops_a_drone_flying_at_an_obstacle(preset: str, model: DroneModel):
    config = load_config(preset)
    n = 4
    env, filtered = _filtered_env(config, n)
    # 1 m in front of the obstacle, flying at it with 1-2 m/s and accelerating towards it
    pos = jp.tile(jp.array([0.0, 1.0, 1.0]), (n, 1))
    vel = jp.stack([jp.zeros(n), -jp.linspace(1.0, 2.0, n), jp.zeros(n)], axis=-1)
    roll = 0.3 / model.gain[0]  # Positive roll accelerates towards -y
    command = jp.tile(jp.array([roll, 0.0, 0.0, model.thrust_hover / np.cos(0.3)]), (n, 1))
    crashed, _ = _fly(env, pos, vel, command, steps=75)
    assert np.all(crashed)
    crashed, ground = _fly(filtered, pos, vel, command, steps=75)
    assert not np.any(crashed | ground)


def test_floor_barrier_catches_a_falling_drone(config: Config, model: DroneModel):
    env, filtered = _filtered_env(config, 2)
    pos, vel = jp.array([[2.0, 2.0, 1.5]] * 2), jp.array([[0.0, 0.0, -1.0]] * 2)
    falling = jp.tile(jp.array([0.0, 0.0, 0.0, model.thrust_min]), (2, 1))
    assert np.all(_fly(env, pos, vel, falling, steps=75)[1])
    assert not np.any(_fly(filtered, pos, vel, falling, steps=75)[1])


def test_new_filter_values_do_not_compile_again(config: Config, model: DroneModel):
    _, filtered = _filtered_env(config, 2)
    pos, vel = jp.array([[0.0, 0.6, 1.0]] * 2), jp.array([[0.0, -1.5, 0.0]] * 2)
    data = filtered.unwrapped.data
    filtered = Wrapper.recursive_replace(filtered, data=data.replace(
        states=data.states.replace(pos=pos[:, None, :], vel=vel[:, None, :])))  # fmt: skip
    command = jp.tile(jp.array([0.0, 0.0, 0.0, model.thrust_hover]), (2, 1))
    step = jax.jit(lambda env: env.step(env, command)[1][4]["filter"]["correction"])
    gentle = FilterParams.create(
        FilterConfig(**{**config.filter.__dict__, "alpha1": 1.0, "alpha2": 1.0}),
        model,
        config.env.contact_distance,
    )
    corrections = [step(filtered), step(set_filter_params(filtered, gentle))]
    assert step._cache_size() == 1
    assert corrections[0][0] > 0.0 and not np.isclose(corrections[0][0], corrections[1][0])


def test_filter_intervenes_only_in_its_share_of_the_worlds(config: Config, model: DroneModel):
    half = override(config, {"filter.fraction": 0.5})
    env, filtered = _filtered_env(half, 4)
    pos, vel = jp.array([[0.0, 0.6, 1.0]] * 4), jp.array([[0.0, -1.5, 0.0]] * 4)  # At the obstacle
    data = env.data.replace(states=env.data.states.replace(pos=pos[:, None], vel=vel[:, None]))
    env = env.replace(data=data)
    filtered = Wrapper.recursive_replace(filtered, data=data)
    command = jp.tile(jp.array([0.0, 0.0, 0.0, model.thrust_hover]), (4, 1))
    bare, _ = env.step(env, command)
    out, (*_, info) = filtered.step(filtered, command)
    stats = info["filter"]
    assert np.all(stats["acting"] == 1.0) and np.array_equal(stats["intervening"], [1, 1, 0, 0])
    same = np.all(np.isclose(out.unwrapped.data.states.vel, bare.data.states.vel), axis=(1, 2))
    assert np.array_equal(same, [False, False, True, True])  # The passive worlds fly the command


def test_evaluation_refuses_a_filter_intervening_in_a_share_of_the_worlds(config: Config):
    acting = {"filter.enabled": True, "filter.intervene": True}
    for fraction in (0.0, 1.0):
        check_flown_fraction(override(config, acting | {"filter.fraction": fraction}).filter)
    passive = {"filter.enabled": True, "filter.intervene": False, "filter.fraction": 0.5}
    check_flown_fraction(override(config, passive).filter)  # Reports only, in every world
    with pytest.raises(ValueError, match="filter.fraction 0.25"):
        check_flown_fraction(override(config, acting | {"filter.fraction": 0.25}).filter)


def test_filter_config_rejects_bad_values(config: Config):
    for key, value in (("alpha1", 0.0), ("n_constraints", 0), ("margin", -0.1), ("fraction", 1.5)):
        with pytest.raises(ValueError, match=key):
            FilterConfig(**{**config.filter.__dict__, key: value})
