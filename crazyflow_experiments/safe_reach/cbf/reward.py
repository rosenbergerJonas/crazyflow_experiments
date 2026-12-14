"""Reward terms derived from the obstacle barrier.

Three terms reward the barrier conditions, each with its own weight, rates and margin, and a
weight of 0 switches a term off.

The velocity term rewards the first condition of the high-order barrier,

    psi_1 = h_dot + alpha * h >= 0,

which allows approaching an obstacle only with a speed that shrinks towards the safe boundary. It is
evaluated on the state each step ends in and sums the violations over all obstacles,

    r_velocity = weight * sum_i min(h_dot_i + alpha * h_i, 0).

The violation term rates the policy's command itself, in the state it was given in, against the
barrier constraints n_i^T a >= b_i of the K nearest obstacles (see `constraints.py`),

    r_violation = weight * max(sum_i min(n_i^T a - b_i, 0), -cap).

Of order 2, a is either the acceleration the command settles at, which treats the commanded tilt as
reached at once, or the mean acceleration the held command gives `horizon` control steps ahead
through the attitude dynamics. Of order 3, the constraint already contains the current tilt and the
attitude lag, so a is the settled acceleration of the command and the residual is tau times the
third barrier condition. With the rates of an order-3 filter, the command that filter passes on has
no violation where the filter keeps the policy's thrust, which sets the current acceleration of the
constraints, i.e. with `keep_thrust` and the floor barrier not active.

The intervention term penalizes the correction |delta a| of the safety filter, the difference
between the accelerations of the filtered and the policy's command,

    r_intervention = weight * (exp(-|delta a|^2 / sigma^2) - 1),

which is zero where the filter passes the command on and at least -weight. A filter that does not
intervene reports the correction it would make, so the term also works with it.

The velocity term is used alone or together with the violation term. On a step that ends in a crash
all barrier terms are zero, since the crash reward replaces the task reward there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal

import flax.struct as struct
import jax.numpy as jp

from crazyflow_experiments.core.envs.wrappers import Wrapper, add_reward_terms
from crazyflow_experiments.safe_reach.cbf.barrier import obstacle_barrier
from crazyflow_experiments.safe_reach.cbf.constraints import CBFParams, check_command, residuals
from crazyflow_experiments.safe_reach.cbf.filter import has_filter
from crazyflow_experiments.safe_reach.cbf.model import (
    attitude_model,
    drone_model,
    drone_state,
    predicted_acc,
)

if TYPE_CHECKING:
    from jax import Array


@dataclass(frozen=True)
class VelocityTerm:
    """Reward on the first barrier condition h_dot + alpha * h >= 0. Weight 0 switches it off."""

    weight: float
    alpha: float
    """Rate in 1/s at which the allowed approach speed grows with the barrier value."""
    margin: float
    """Distance in m the safe boundary keeps beyond the contact distance."""

    def __post_init__(self) -> None:
        """Check that the condition is well defined."""
        if self.alpha <= 0:
            raise ValueError(f"cbf_reward.velocity.alpha must be positive, got {self.alpha}")
        if self.margin < 0:
            raise ValueError(f"cbf_reward.velocity.margin must not be negative, got {self.margin}")


@dataclass(frozen=True)
class ViolationTerm:
    """Reward on the barrier constraints of the policy's command. Weight 0 switches it off."""

    weight: float
    order: Literal[2, 3]
    """Order of the constraints, 3 includes the attitude lag."""
    acceleration: Literal["settled", "predicted"]
    """Acceleration of the command for order 2: the one it settles at, or the one it gives
    `horizon` steps ahead. Order 3 takes the settled one."""
    horizon: int
    """Control steps ahead of the predicted acceleration."""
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
    """Number K of nearest obstacles the command is rated against."""
    cap: float
    """Largest violation in m/s^2 counted per step, 0 without a cap."""

    def __post_init__(self) -> None:
        """Check the parameters and that order 3 takes the settled acceleration."""
        positive = ("alpha1", "alpha2", "alpha3_tau", "lag_tau_scale")
        if bad := [name for name in positive if getattr(self, name) <= 0]:
            value = getattr(self, bad[0])
            raise ValueError(f"cbf_reward.violation.{bad[0]} must be positive, got {value}")
        if self.margin < 0 or self.cap < 0:
            raise ValueError("cbf_reward.violation.margin and .cap must not be negative")
        if self.horizon < 1 or self.n_constraints < 1:
            raise ValueError("cbf_reward.violation.horizon and .n_constraints must be positive")
        if self.order == 3 and self.acceleration != "settled":
            raise ValueError(
                "cbf_reward.violation of order 3 takes the settled acceleration, the lag is part "
                "of its constraints"
            )


@dataclass(frozen=True)
class InterventionTerm:
    """Reward on the correction of the safety filter. Weight 0 switches it off.

    It rates the correction in every world, also where the filter only reports (without
    `filter.intervene` or outside `filter.fraction`): there the policy pays for the correction the
    filter would apply, so all worlds learn the same lesson.
    """

    weight: float
    sigma: float
    """Correction in m/s^2 at which the term reaches weight * (exp(-1) - 1)."""

    def __post_init__(self) -> None:
        """Check that the term is well defined."""
        if self.sigma <= 0:
            raise ValueError(f"cbf_reward.intervention.sigma must be positive, got {self.sigma}")


@dataclass(frozen=True)
class CBFRewardConfig:
    """Reward terms derived from the obstacle barrier."""

    velocity: VelocityTerm
    violation: ViolationTerm
    intervention: InterventionTerm


@struct.dataclass
class CBFReward(Wrapper):
    """Add the barrier reward terms to the reward of an `ObstacleReachEnv`.

    The wrapper sits above a safety filter, so it sees the policy's command, in physical units.
    """

    base: struct.PyTreeNode = struct.field(pytree_node=True)

    step: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @classmethod
    def create(cls, base: struct.PyTreeNode, config: CBFRewardConfig, drone: str) -> CBFReward:
        """Wrap `base`, an `ObstacleReachEnv` or a safety filter around one.

        Args:
            base: The environment to wrap. It reports the state each step ends in under
                `info["final_state"]`.
            config: The barrier reward terms.
            drone: Drone model whose `so_rpy` parameters the violation term's model is read from.

        Returns:
            The wrapped environment.
        """
        velocity, violation, intervention = config.velocity, config.violation, config.intervention
        if intervention.weight > 0 and not has_filter(base):
            raise ValueError("cbf_reward.intervention needs a safety filter, set filter.enabled")
        raw = base.unwrapped
        contact = raw.params.contact_distance
        r_safe_velocity = contact + velocity.margin
        model = drone_model(drone)
        attitude = attitude_model(drone, raw.freq * raw.n_substeps, raw.freq)
        lag_tau = violation.lag_tau_scale * model.lag_tau
        params = CBFParams.create(
            violation.alpha1,
            violation.alpha2,
            violation.alpha3_tau,
            lag_tau,
            contact + violation.margin,
        )
        predicted = violation.order == 2 and violation.acceleration == "predicted"

        def violation_term(env: struct.PyTreeNode, action: Array) -> Array:
            """Violation of the command in the state the step starts in, zero or negative."""
            state = drone_state(env)
            check = check_command(
                state, action, env.unwrapped.obstacles, model, params, violation.order,
                violation.n_constraints,
            )  # fmt: skip
            value = check.violation
            if predicted:
                acc = predicted_acc(action, state, model, attitude, violation.horizon)
                value = jp.sum(jp.minimum(residuals(check.constraints, acc[:, :2]), 0.0), axis=-1)
            if violation.cap > 0:
                value = jp.maximum(value, -violation.cap)
            return violation.weight * value

        def reset(
            env: CBFReward, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[CBFReward, tuple[Any, Any]]:
            base_env, (obs, info) = env.base.reset(env.base, seed=seed, options=options)
            return env.replace(base=base_env), (obs, info)

        def step(env: CBFReward, action: Array) -> tuple[CBFReward, tuple[Any, ...]]:
            n = action.shape[0]
            r_violation = violation_term(env, action) if violation.weight > 0 else jp.zeros(n)
            base_env, (obs, reward, terminated, truncated, info) = env.base.step(env.base, action)
            state = info["final_state"]
            pos_xy, vel_xy = state["pos"][:, :2], state["vel"][:, :2]
            barrier = obstacle_barrier(pos_xy, vel_xy, state["obstacles"], r_safe_velocity)
            psi_1 = barrier.h_dot + velocity.alpha * barrier.h
            r_velocity = velocity.weight * jp.sum(jp.minimum(psi_1, 0.0), axis=-1)
            r_intervention = jp.zeros(n)
            if intervention.weight > 0:
                correction = info["filter"]["correction"]
                penalty = jp.exp(-(correction**2) / intervention.sigma**2) - 1.0
                r_intervention = intervention.weight * penalty
            terms = {
                "cbf_velocity": r_velocity,
                "cbf_violation": r_violation,
                "cbf_intervention": r_intervention,
            }
            terms = {name: jp.where(terminated, 0.0, term) for name, term in terms.items()}
            info = add_reward_terms(info, **terms)
            env = env.replace(base=base_env)
            return env, (obs, reward + sum(terms.values()), terminated, truncated, info)

        return cls(base=base, step=step, reset=reset)
