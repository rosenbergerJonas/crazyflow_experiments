"""Barrier constraints on the commanded acceleration.

Every obstacle constrains the horizontal acceleration a_cmd the policy's command settles at by one
linear inequality n^T a_cmd >= b, with the unit normal n of the barrier in `barrier.py`. With the
tangential velocity v_t = v - h_dot n and the distance d to the obstacle axis, the derivatives of the
barrier h = d - r_safe are

    h_dot   = n^T v
    h_ddot  = n^T a + |v_t|^2 / d
    h_dddot = n^T a_dot + 3 v_t^T a / d - 3 h_dot |v_t|^2 / d^2.

Order 2 treats the command as reaching its acceleration at once, a = a_cmd, and asks the barrier
conditions psi_1 = h_dot + alpha1 h and psi_2 = psi_1_dot + alpha2 psi_1 to stay non-negative:

    h_ddot + (alpha1 + alpha2) h_dot + alpha1 alpha2 h >= 0
    <=>  n^T a_cmd >= b2 = -|v_t|^2 / d - (alpha1 + alpha2) h_dot - alpha1 alpha2 h.

Order 3 keeps the current acceleration a, from the current tilt, as a state that follows the command
with the attitude lag, a_dot = (a_cmd - a) / tau, and asks psi_3 = psi_2_dot + alpha3 psi_2 >= 0:

    n^T a_cmd >= b3 = n^T a - tau (3 v_t^T a / d - 3 h_dot |v_t|^2 / d^2
                                  + (alpha1 + alpha2) h_ddot + alpha1 alpha2 h_dot + alpha3 psi_2).

Both orders have the same form, so selecting the obstacles, solving for a safe acceleration and
rating a command work alike for them. alpha1 and alpha2 only enter through their sum and product.

The floor is the barrier h = z - z_min with alpha1 = alpha2 = alpha. Its normal is vertical, so it
bounds the vertical acceleration on its own, a_z >= -2 alpha v_z - alpha^2 (z - z_min). It stays of
order 2, since the thrust acts without lag.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple

import flax.struct as struct
import jax
import jax.numpy as jp

from crazyflow_experiments.safe_reach.cbf.barrier import obstacle_barrier
from crazyflow_experiments.safe_reach.cbf.model import command_to_acc, current_acc, yaw_of

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.safe_reach.cbf.model import DroneModel, DroneState


@struct.dataclass
class CBFParams:
    """Rates and safe distance of the obstacle constraints.

    All values are arrays, so they can change between calls of a compiled function without
    compiling it again.
    """

    alpha1: Array
    """Rate of the first barrier condition in 1/s."""
    alpha2: Array
    """Rate of the second barrier condition in 1/s."""
    alpha3: Array
    """Rate of the third barrier condition in 1/s, only used by order 3."""
    lag_tau: Array
    """Time constant of the attitude lag in s, only used by order 3."""
    r_safe: Array
    """Safe distance between the drone's center and an obstacle axis in m."""

    @classmethod
    def create(
        cls, alpha1: float, alpha2: float, alpha3_tau: float, lag_tau: float, r_safe: float
    ) -> CBFParams:
        """Create the parameters, with the third rate given relative to the lag as alpha3 tau."""
        values = (alpha1, alpha2, alpha3_tau / lag_tau, lag_tau, r_safe)
        return cls(*(jp.asarray(v, dtype=jp.float32) for v in values))


class Constraints(NamedTuple):
    """Constraints n^T a_cmd >= bound of a set of obstacles, of shape (n, k, 2) and (n, k)."""

    normal: Array
    bound: Array
    h: Array
    """Barrier value of each obstacle in m."""


def obstacle_constraints(
    pos_xy: Array, vel_xy: Array, acc_xy: Array, obstacles: Array, params: CBFParams, order: int
) -> Constraints:
    """Constraints of every obstacle on the commanded horizontal acceleration.

    Args:
        pos_xy: Horizontal drone positions, shape (n, 2).
        vel_xy: Horizontal drone velocities, shape (n, 2).
        acc_xy: Current horizontal accelerations, shape (n, 2). Only order 3 uses them.
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        params: Rates and safe distance.
        order: 2 or 3.

    Returns:
        The constraint of every obstacle, shapes (n, m, 2) and (n, m).
    """
    barrier = obstacle_barrier(pos_xy, vel_xy, obstacles, params.r_safe)
    h, h_dot, normal, d = barrier.h, barrier.h_dot, barrier.normal, barrier.distance
    v = vel_xy[:, None, :]
    v_t = v - h_dot[..., None] * normal
    v_t_sq = jp.sum(v_t**2, axis=-1)
    a_sum, a_prod = params.alpha1 + params.alpha2, params.alpha1 * params.alpha2
    if order == 2:
        return Constraints(normal, -v_t_sq / d - a_sum * h_dot - a_prod * h, h)
    if order != 3:
        raise ValueError(f"Barrier constraints have order 2 or 3, got {order}")
    a = acc_xy[:, None, :]
    n_a = jp.sum(normal * a, axis=-1)
    h_ddot = n_a + v_t_sq / d
    psi_2 = h_ddot + a_sum * h_dot + a_prod * h
    h_dddot_rest = 3.0 * jp.sum(v_t * a, axis=-1) / d - 3.0 * h_dot * v_t_sq / d**2
    rest = h_dddot_rest + a_sum * h_ddot + a_prod * h_dot + params.alpha3 * psi_2
    return Constraints(normal, n_a - params.lag_tau * rest, h)


def nearest(constraints: Constraints, k: int) -> tuple[Constraints, Array]:
    """The constraints of the k nearest obstacles, sorted from the nearest.

    Returns:
        The selected constraints, shapes (n, k, 2) and (n, k), and the obstacle indices (n, k).
    """
    _, index = jax.lax.top_k(-constraints.h, k)
    selected = Constraints(
        normal=jp.take_along_axis(constraints.normal, index[..., None], axis=1),
        bound=jp.take_along_axis(constraints.bound, index, axis=1),
        h=jp.take_along_axis(constraints.h, index, axis=1),
    )
    return selected, index


def residuals(constraints: Constraints, acc_xy: Array) -> Array:
    """n^T a - b of every constraint, negative where the acceleration violates it, shape (n, k)."""
    return jp.einsum("nkd,nd->nk", constraints.normal, acc_xy) - constraints.bound


def floor_bound(pos_z: Array, vel_z: Array, alpha: Array, z_min: Array) -> Array:
    """Lower bound on the vertical acceleration from the floor barrier, -inf where alpha is 0."""
    bound = -2.0 * alpha * vel_z - alpha**2 * (pos_z - z_min)
    return jp.where(alpha > 0, bound, -jp.inf)


class CommandCheck(NamedTuple):
    """A command rated against the constraints of the nearest obstacles."""

    acc_cmd: Array
    """Acceleration the command settles at, shape (n, 3)."""
    constraints: Constraints
    """Constraints of the k nearest obstacles, sorted from the nearest."""
    index: Array
    """Obstacle index of each constraint, shape (n, k)."""
    residual: Array
    """n^T a_cmd - b of each constraint, negative where the command violates it, shape (n, k)."""

    @property
    def violation(self) -> Array:
        """Sum of the violations of every constraint, zero or negative in m/s^2, shape (n,)."""
        return jp.sum(jp.minimum(self.residual, 0.0), axis=-1)


def check_command(
    state: DroneState,
    action: Array,
    obstacles: Array,
    model: DroneModel,
    params: CBFParams,
    order: int,
    k: int,
) -> CommandCheck:
    """Rate a command against the barrier constraints of the k nearest obstacles.

    Args:
        state: Drone state the command is given in.
        action: Commands [roll, pitch, yaw, thrust] in rad and N, shape (n, 4).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        model: The drone model.
        params: Rates and safe distance.
        order: 2 or 3.
        k: Number of nearest obstacles to rate the command against, at most m.

    Returns:
        The commanded acceleration, the constraints and their residuals.
    """
    acc_cmd = command_to_acc(action, yaw_of(state.quat), model)
    acc_now = current_acc(action, state.quat, model)
    every = obstacle_constraints(
        state.pos[:, :2], state.vel[:, :2], acc_now[:, :2], obstacles, params, order
    )
    constraints, index = nearest(every, min(k, obstacles.shape[1]))
    return CommandCheck(acc_cmd, constraints, index, residuals(constraints, acc_cmd[:, :2]))
