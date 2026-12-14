"""Safety filter that replaces unsafe commands by the closest safe ones.

In every step the filter converts the policy's command into the acceleration it settles at and
constrains its horizontal part by the barrier constraints of the K nearest obstacles (see
`constraints.py`). The safe horizontal acceleration is the closest one that satisfies all of them,

    min |a - a_pi|^2  subject to  n_i^T a >= b_i,  i = 1..K.

In the plane the solution is a_pi itself, its projection onto one constraint line or the
intersection of two lines, so the filter computes all 1 + K + K (K - 1) / 2 candidates and takes the
closest feasible one. If no candidate is feasible the constraints contradict each other, and the
acceleration is projected onto the constraint of the nearest obstacle alone.

Where the obstacle constraints change the acceleration, its vertical part follows a rule: keep the
policy's vertical acceleration, or keep its collective thrust and only tilt the thrust vector. The
floor barrier then raises the vertical acceleration to its lower bound. Changed accelerations are
converted back into a command, all others pass on unchanged.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

import flax.struct as struct
import jax.numpy as jp
import numpy as np

from crazyflow_experiments.core.envs.wrappers import Wrapper
from crazyflow_experiments.safe_reach.cbf.constraints import (
    CBFParams,
    check_command,
    floor_bound,
    residuals,
)
from crazyflow_experiments.safe_reach.cbf.model import (
    acc_to_command,
    command_to_acc,
    drone_model,
    drone_state,
    yaw_of,
)

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.safe_reach.cbf.model import DroneModel, DroneState

FEASIBILITY_TOL = 1e-4  # Relative tolerance of the constraints, float32 rounding grows with |a|
INFEASIBLE_TOL = 1e-3  # m/s^2, violation of the converted command that counts as infeasible
FILTER_STATS = (
    "acting", "correction", "infeasible", "floor_active", "conflict", "n_active", "intervening"
)  # fmt: skip


@dataclass(frozen=True)
class FilterConfig:
    """Safety filter on the policy's commands, applied in training and evaluation when enabled."""

    enabled: bool
    intervene: bool
    """Pass the safe command on, or only report what the filter would do and pass the policy's."""
    fraction: float
    """Share of the worlds the filter intervenes in when `intervene`; the others only report."""
    order: Literal[2, 3]
    """Order of the obstacle constraints, 3 includes the attitude lag."""
    alpha1: float
    """Rate of the first barrier condition in 1/s."""
    alpha2: float
    """Rate of the second barrier condition in 1/s."""
    alpha3_tau: float
    """Rate of the third barrier condition times the lag tau, order 3 only."""
    lag_tau_scale: float
    """Factor on the lag 2 zeta / omega of the drone model that gives tau, order 3 only."""
    margin: float
    """Distance in m the safe boundary keeps beyond the contact distance."""
    n_constraints: int
    """Number K of nearest obstacles constrained at once."""
    vertical: Literal["keep_acc_z", "keep_thrust"]
    """Vertical acceleration where the obstacle constraints act: the policy's, or the one that keeps
    the policy's collective thrust and only tilts the thrust vector."""
    floor_alpha: float
    """Rate of both floor barrier conditions in 1/s, 0 without floor barrier."""
    floor_z_min: float
    """Height in m of the boundary of the floor barrier."""

    def __post_init__(self) -> None:
        """Check the ranges of the parameters."""
        positive = ("alpha1", "alpha2", "alpha3_tau", "lag_tau_scale")
        if bad := [name for name in positive if getattr(self, name) <= 0]:
            raise ValueError(f"filter.{bad[0]} must be positive, got {getattr(self, bad[0])}")
        if self.margin < 0 or self.floor_alpha < 0:
            raise ValueError("filter.margin and filter.floor_alpha must not be negative")
        if self.n_constraints < 1:
            raise ValueError(f"filter.n_constraints must be positive, got {self.n_constraints}")
        if not 0.0 <= self.fraction <= 1.0:
            raise ValueError(f"filter.fraction must lie in [0, 1], got {self.fraction}")


@struct.dataclass
class FilterParams:
    """Runtime values of the filter, which change without compiling the filter again."""

    cbf: CBFParams
    floor_alpha: Array
    floor_z_min: Array
    fraction: Array

    @classmethod
    def create(
        cls, config: FilterConfig, model: DroneModel, contact_distance: float
    ) -> FilterParams:
        """Values of a configuration for a drone model and the contact distance of the task."""
        cbf = CBFParams.create(
            alpha1=config.alpha1,
            alpha2=config.alpha2,
            alpha3_tau=config.alpha3_tau,
            lag_tau=config.lag_tau_scale * model.lag_tau,
            r_safe=contact_distance + config.margin,
        )
        values = (config.floor_alpha, config.floor_z_min, config.fraction)
        return cls(cbf, *(jp.asarray(v, dtype=jp.float32) for v in values))


def solve_qp(
    acc_xy: Array, normal: Array, bound: Array, tol: float = FEASIBILITY_TOL
) -> tuple[Array, Array, Array]:
    """Closest acceleration to acc_xy that satisfies every constraint n_i^T a >= b_i in the plane.

    Args:
        acc_xy: Horizontal acceleration of the policy, shape (n, 2).
        normal: Unit normals of the K constraints, shape (n, K, 2), the nearest obstacle first.
        bound: Bounds of the K constraints, shape (n, K).
        tol: Feasibility tolerance relative to 1 + |candidate|.

    Returns:
        The safe acceleration (n, 2), which constraints are active at it (n, K) and where the
        constraints contradict each other (n,).
    """
    n, k = bound.shape
    violation = bound - jp.einsum("nkd,nd->nk", normal, acc_xy)
    single = acc_xy[:, None, :] + jp.maximum(violation, 0.0)[..., None] * normal
    i, j = np.triu_indices(k, 1)  # Every pair of constraints
    n_i, n_j, b_i, b_j = normal[:, i], normal[:, j], bound[:, i], bound[:, j]
    det = n_i[..., 0] * n_j[..., 1] - n_i[..., 1] * n_j[..., 0]
    parallel = jp.abs(det) <= 1e-6
    det = jp.where(parallel, 1.0, det)
    # Intersection of the lines n_i^T a = b_i and n_j^T a = b_j by Cramer's rule
    pair_x = (n_j[..., 1] * b_i - n_i[..., 1] * b_j) / det
    pair_y = (n_i[..., 0] * b_j - n_j[..., 0] * b_i) / det
    pair = jp.stack([pair_x, pair_y], axis=-1)
    candidates = jp.concatenate([acc_xy[:, None, :], single, pair], axis=1)
    valid = jp.concatenate([jp.ones((n, 1 + k), dtype=bool), ~parallel], axis=1)
    slack = jp.einsum("nkd,ncd->nck", normal, candidates) - bound[:, None, :]
    tol_c = tol * (1.0 + jp.linalg.norm(candidates, axis=-1))
    feasible = valid & jp.all(slack >= -tol_c[..., None], axis=-1)
    distance = jp.where(feasible, jp.sum((candidates - acc_xy[:, None, :]) ** 2, axis=-1), jp.inf)
    best = jp.take_along_axis(candidates, jp.argmin(distance, axis=1)[:, None, None], axis=1)[:, 0]
    conflict = ~jp.any(feasible, axis=1)
    safe = jp.where(conflict[:, None], single[:, 0], best)
    changed = jp.any(violation > 0, axis=1)
    slack_safe = jp.einsum("nkd,nd->nk", normal, safe) - bound
    tol_safe = tol * (1.0 + jp.linalg.norm(safe, axis=-1))
    active = changed[:, None] & (jp.abs(slack_safe) <= tol_safe[:, None])
    return safe, active, conflict


def vertical_acc(acc_policy: Array, acc_xy: Array, gravity: float, rule: str) -> Array:
    """Vertical acceleration that goes with the safe horizontal acceleration.

    Args:
        acc_policy: Acceleration of the policy's command, shape (n, 3).
        acc_xy: Safe horizontal acceleration, shape (n, 2).
        gravity: Gravitational acceleration in m/s^2.
        rule: `keep_acc_z` keeps the policy's vertical acceleration. `keep_thrust` keeps the
            specific thrust c = |a + g e_z| of the policy and tilts the thrust vector, a_z =
            sqrt(c^2 - |a_xy|^2) - g, so the horizontal push the filter removes goes upward. Where
            the horizontal part exceeds c, the vertical thrust is zero.

    Returns:
        The vertical acceleration, shape (n,).
    """
    if rule == "keep_acc_z":
        return acc_policy[:, 2]
    if rule != "keep_thrust":
        raise ValueError(f"Unknown vertical rule {rule!r}")
    c = jp.linalg.norm(acc_policy + jp.array([0.0, 0.0, gravity]), axis=-1)
    return jp.sqrt(jp.maximum(c**2 - jp.sum(acc_xy**2, axis=-1), 0.0)) - gravity


def filter_command(
    state: DroneState,
    action: Array,
    obstacles: Array,
    model: DroneModel,
    params: FilterParams,
    order: int,
    k: int,
    vertical: str,
) -> tuple[Array, dict[str, Array], dict[str, Array]]:
    """Replace unsafe commands by the closest safe ones.

    Args:
        state: Drone state the command is given in.
        action: Policy's commands [roll, pitch, yaw, thrust] in rad and N, shape (n, 4).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        model: The drone model.
        params: Runtime values of the filter.
        order: Order of the obstacle constraints, 2 or 3.
        k: Number of nearest obstacles constrained at once.
        vertical: Rule for the vertical acceleration, see `vertical_acc`.

    Returns:
        The safe commands, the filter's activity per world under `FILTER_STATS` (but
        `intervening`, which `CBFFilter` adds) and what it did for drawing: the policy's and the
        safe acceleration, the constrained obstacles and which of their constraints are active.
    """
    check = check_command(state, action, obstacles, model, params.cbf, order, k)
    acc_policy, constraints = check.acc_cmd, check.constraints
    acc_xy, active, conflict = solve_qp(acc_policy[:, :2], constraints.normal, constraints.bound)
    obstacle_acting = jp.any(check.residual < 0, axis=-1)
    acc_z = jp.where(
        obstacle_acting, vertical_acc(acc_policy, acc_xy, model.gravity, vertical), acc_policy[:, 2]
    )
    b_z = floor_bound(state.pos[:, 2], state.vel[:, 2], params.floor_alpha, params.floor_z_min)
    floor_active = acc_z < b_z
    acc_z = jp.maximum(acc_z, b_z)
    acting = obstacle_acting | floor_active

    yaw = yaw_of(state.quat)
    acc_safe = jp.concatenate([acc_xy, acc_z[:, None]], axis=-1)
    safe_action = acc_to_command(acc_safe, yaw, action[:, 2], model)
    action_out = jp.where(acting[:, None], safe_action, action)
    acc_out = command_to_acc(action_out, yaw, model)  # Within the thrust and attitude limits
    infeasible = jp.any(residuals(constraints, acc_out[:, :2]) < -INFEASIBLE_TOL, axis=-1)
    stats = {
        "acting": acting,
        "correction": jp.linalg.norm(acc_out - acc_policy, axis=-1),
        "infeasible": infeasible,
        "floor_active": floor_active,
        "conflict": conflict & obstacle_acting,
        "n_active": jp.sum(active, axis=-1),
    }
    stats = {name: value.astype(jp.float32) for name, value in stats.items()}
    markers = {"acc_policy": acc_policy, "acc_safe": acc_out, "index": check.index}
    markers["active"] = active
    return action_out, stats, markers


@struct.dataclass
class CBFFilter(Wrapper):
    """Filter the commands before they reach an `ObstacleReachEnv`.

    The filter sits directly on the environment, so it receives commands in physical units and
    reads the state of the running episode. The policy's own action is what the training stores, so
    the probability ratio of PPO stays computed on actions sampled from the policy. Every step
    reports the filter's activity per world in `info["filter"]` and what it did in
    `info["filter_markers"]`. Without `intervene`, the filter reports what it would do and passes
    the policy's command on. With `intervene`, it does so too in the worlds outside the share
    `fraction`: world i of n intervenes where (i + 0.5) / n < fraction, for the whole run, so the
    policy also learns in the states it reaches by itself. The worlds are alike, so their index
    decides nothing else.
    """

    base: struct.PyTreeNode = struct.field(pytree_node=True)
    params: FilterParams = struct.field(pytree_node=True)
    world_rank: Array = struct.field(pytree_node=True)  # (i + 0.5) / n of every world i

    step: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @classmethod
    def create(cls, base: struct.PyTreeNode, config: FilterConfig, drone: str) -> CBFFilter:
        """Wrap an `ObstacleReachEnv`.

        Args:
            base: The environment, unwrapped.
            config: The filter configuration.
            drone: Drone model whose `so_rpy` parameters the filter's model is read from.

        Returns:
            The filtered environment.
        """
        model = drone_model(drone)
        order, k, vertical = config.order, config.n_constraints, config.vertical
        intervene = config.intervene
        params = FilterParams.create(config, model, base.unwrapped.params.contact_distance)
        n = base.unwrapped.num_envs
        world_rank = (jp.arange(n, dtype=jp.float32) + 0.5) / n

        def reset(
            env: CBFFilter, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[CBFFilter, tuple[Any, Any]]:
            base_env, (obs, info) = env.base.reset(env.base, seed=seed, options=options)
            return env.replace(base=base_env), (obs, info)

        def step(env: CBFFilter, action: Array) -> tuple[CBFFilter, tuple[Any, ...]]:
            state, obstacles = drone_state(env), env.unwrapped.obstacles
            safe, stats, markers = filter_command(
                state, action, obstacles, model, env.params, order, k, vertical
            )
            intervening = (env.world_rank < env.params.fraction) & intervene
            command = jp.where(intervening[:, None], safe, action)
            base_env, (obs, reward, terminated, truncated, info) = env.base.step(env.base, command)
            stats = stats | {"intervening": intervening.astype(jp.float32)}
            info = info | {"filter": stats, "filter_markers": markers}
            return env.replace(base=base_env), (obs, reward, terminated, truncated, info)

        return cls(base=base, params=params, world_rank=world_rank, step=step, reset=reset)


def check_flown_fraction(config: FilterConfig) -> None:
    """Refuse a filter that intervenes in only a share of the worlds outside of training.

    Evaluation and simulation fly every world alike, so the filter must intervene in all of them or
    in none. A run trained with a share keeps it in its configuration; a preset overlay or
    `--filter.fraction` sets 0 or 1.

    Raises:
        ValueError: If the filter intervenes with a fraction strictly between 0 and 1.
    """
    if config.enabled and config.intervene and 0.0 < config.fraction < 1.0:
        raise ValueError(
            f"filter.fraction {config.fraction} intervenes in a share of the worlds, which only "
            "training uses; fly with 0 or 1, e.g. through a filter overlay or --filter.fraction 1.0"
        )


def has_filter(env: struct.PyTreeNode) -> bool:
    """Whether a wrapper stack contains a `CBFFilter`."""
    while isinstance(env, Wrapper):
        if isinstance(env, CBFFilter):
            return True
        env = env.base
    return False


def set_filter_params(env: struct.PyTreeNode, params: FilterParams) -> struct.PyTreeNode:
    """Replace the runtime values of the filter inside a wrapper stack.

    The compiled step functions stay the same, so an evaluation with other values does not compile
    again.
    """
    if isinstance(env, CBFFilter):
        return env.replace(params=params)
    if not isinstance(env, Wrapper):
        raise ValueError("The environment has no CBFFilter")
    return env.replace(base=set_filter_params(env.base, params))
