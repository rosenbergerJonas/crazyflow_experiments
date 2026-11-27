"""Environments of the safe reach experiment, built from a configuration.

The wrapper stack, from the inside out:

1. `ObstacleReachEnv`: the task, with its task reward terms.
2. `CBFFilter`, when enabled: replaces unsafe commands by the closest safe ones.
3. `CBFReward`: the barrier reward terms, in physical units, on the policy's command and the
   simulated state.
4. `NormalizeActions`: the policy acts in [-1, 1], rescaled to the attitude and thrust limits.
5. `ZeroYaw`: the yaw command is fixed to 0.
6. `AngleReward`, `ActionPenalty`: penalties on the tilt and on the normalized action, which also
   adds the last action to the observation.
7. `FlattenJaxObservation`: the observation dict as one array for the networks.

The wrappers above the filter see the policy's command, the environment the filtered one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from crazyflow_experiments.core.envs.obstacle_reach_env import ObstacleReachEnv
from crazyflow_experiments.core.envs.wrappers import (
    ActionPenalty,
    AngleReward,
    FlattenJaxObservation,
    NormalizeActions,
    ZeroYaw,
)
from crazyflow_experiments.safe_reach.cbf.filter import CBFFilter
from crazyflow_experiments.safe_reach.cbf.reward import CBFReward

if TYPE_CHECKING:
    from crazyflow_experiments.core.envs.wrappers import Wrapper
    from crazyflow_experiments.safe_reach.config import Config


@dataclass(frozen=True)
class PenaltyConfig:
    """Penalties on the attitude and on the normalized action [roll, pitch, yaw, thrust]."""

    angle: float
    """Weight of the penalty on the drone's rotation angle in rad."""
    action_magnitude: tuple[float, float, float, float]
    """Weights of the penalty on the squared action, i.e. its distance from hover."""
    action_rate: tuple[float, float, float, float]
    """Weights of the penalty on the squared change of the action between two steps."""


def make_env(config: Config, num_envs: int, device: str = "gpu") -> Wrapper:
    """Build the wrapped environment of a run.

    Args:
        config: Configuration of the run.
        num_envs: Number of parallel worlds.
        device: Device of the simulation and the environment state.

    Returns:
        The environment with flat observations and normalized actions, not yet reset.
    """
    env = ObstacleReachEnv.create(
        config.env,
        config.reward,
        num_envs=num_envs,
        drone=config.drone.model,
        dynamics=config.drone.dynamics,
        device=device,
    )
    if config.filter.enabled:
        env = CBFFilter.create(env, config.filter, config.drone.model)
    env = CBFReward.create(env, config.cbf_reward, config.drone.model)
    env = NormalizeActions.create(env)
    env = ZeroYaw.create(env)
    env = AngleReward.create(env, weight=config.penalties.angle)
    env = ActionPenalty.create(
        env,
        num_actions=1,
        act_coefs=config.penalties.action_magnitude,
        d_act_coefs=config.penalties.action_rate,
    )
    return FlattenJaxObservation.create(env)
