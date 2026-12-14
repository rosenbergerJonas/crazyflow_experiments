"""Environment of the RL runs: the vision obstacle task with a reward and a state observation.

`VisionObstacleEnv` has no reward and observes camera frames. `StateTask` wraps it with the reward
and, for the state actor, the simulator state as the observation:
- the observation is the drone state, the goal offset and the last command, 25 values. For the
  vision actor it is a dict: `actor` holds what the drone measures in flight (the frame stack as
  bytes, gyro, accelerometer, the goal in the world frame and the last command) and `critic` the
  25 state values, for the privileged critic;
- the reward is a sum of terms computed on the state a step ended in, before an automatic reset,
  each reported in `info["reward_terms"]`;
- `info["episode"]` holds the outcome of the episodes that ended and `info["final_obs"]` the
  observation they ended in, both as `safe_reach/ppo.py` reads them; for the vision actor only its
  `critic` part, which the value of the final state needs. A crash is touching a pole or
  leaving the flyable box (`crashed_ground` there), reaching is settling on the goal, which ends
  the episode, and the clearance is the distance to the walls of the flyable box.

The actions are those of the vision policy: roll and pitch in ±0.6 rad, a yaw step of ±0.11 rad
and the collective thrust, all in [-1, 1], so a state policy can label actions for a vision
policy as an expert.
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable

import flax.struct as struct
import jax.numpy as jp
import numpy as np
from gymnasium import spaces
from gymnasium.vector.utils import batch_space
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.core.envs.wrappers import ActionDelay, StackFrames, Wrapper
from crazyflow_experiments.vision import train as vision_train
from crazyflow_experiments.vision.scenes import splat
from crazyflow_experiments.vision_obstacles.env import VisionObstacleEnv
from crazyflow_experiments.vision_obstacles.obstacles import ObstacleParams

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.vision_obstacles.rl.config import Config

STATE_DIM = 25  # pos 3, rotation matrix 9, vel 3, ang_vel 3, goal offset 3, last command 4


# region Configuration
@dataclass(frozen=True)
class TaskConfig:
    """Scene, flyable space, sampling boxes and episodes, as in `vision/train.py`."""

    scene: str
    """Scene the splat is taken from."""
    variant: str
    """Splat variant of the scene."""
    episode_time: float
    """Episode cutoff in s."""
    goal_radius: float
    """Distance in m to the goal within which the drone has to settle."""
    rest_speed: float
    """Speed in m/s below which the drone counts as settled."""
    bounds_low: tuple[float, float, float]
    """Lower corner of the flyable space in m, leaving it ends the episode as a crash."""
    bounds_high: tuple[float, float, float]
    """Upper corner of the flyable space in m."""
    goal_low: tuple[float, float, float]
    """Lower corner of the box goals are drawn from."""
    goal_high: tuple[float, float, float]
    """Upper corner of the goal box."""
    spawn_low: tuple[float, float, float]
    """Lower corner of the box the drone spawns in."""
    spawn_high: tuple[float, float, float]
    """Upper corner of the spawn box."""
    n_obstacles: int
    """Poles per world, 0 for the task without obstacles."""


@dataclass(frozen=True)
class RandomizationConfig:
    """The randomization groups of `vision/train.py`, with its spreads."""

    imu: bool
    """Drift and bias the inertial readings."""
    photometry: bool
    """Vary brightness, contrast, gamma, vignette and exposure."""
    pixel: bool
    """Add pixel noise and brightness ramps to the frames."""
    sharpen: bool
    """Vary the fine detail."""
    shutter: bool
    """Shear the frames with the rolling shutter."""
    drop: bool
    """Randomly drop frames."""
    latency: bool
    """Delay the frames and the commands."""
    wind: bool
    """Push the drone with wind and gusts."""
    mount: bool
    """Offset and tilt the camera on its mount."""
    inertial: bool
    """Draw the mass and the inertia."""

    def args(self) -> vision_train.Args:
        """The arguments of `vision/train.py` with these groups switched on."""
        return vision_train.Args(**{f"randomize_{k}": v for k, v in vars(self).items()})


@dataclass(frozen=True)
class GoalTerm:
    """weight * exp(-scale * distance to the goal)."""

    weight: float
    scale: float
    """1/m."""


@dataclass(frozen=True)
class GoalBonusTerm:
    """weight * exp(-(distance / width)^2)."""

    weight: float
    width: float
    """m."""


@dataclass(frozen=True)
class HeadingTerm:
    """-weight * g(v) * max(|angle| - dead_zone, 0)^2, keeping the camera on the flight direction.

    The angle lies between the camera axis and the horizontal velocity. g rises smoothly from 0 at
    speed_low to 1 at speed_high, since the direction of the velocity means nothing while the
    drone stands.
    """

    weight: float
    dead_zone: float
    """deg, angle without penalty."""
    speed_low: float
    """m/s, horizontal speed below which the term is off."""
    speed_high: float
    """m/s, horizontal speed from which the term acts fully."""

    def __post_init__(self) -> None:
        """Check that the speed ramp rises."""
        if not 0.0 <= self.speed_low < self.speed_high:
            raise ValueError(
                f"reward.heading needs 0 <= speed_low < speed_high, got {self.speed_low}, "
                f"{self.speed_high}"
            )


@dataclass(frozen=True)
class SpeedTerm:
    """-weight * max(speed - max_speed, 0)^2, a soft speed limit on the 3D speed."""

    weight: float
    max_speed: float
    """m/s, speed without penalty."""


@dataclass(frozen=True)
class RewardConfig:
    """Terms of the task reward, a weight of 0 switches a term off."""

    crash: float
    """Reward of the step that ends in a crash, replaces every other term."""
    success_bonus: bool
    """Pay r_max / (1 - gamma) on settling at the goal, which ends the episode.

    r_max is the largest reward per step, goal and goal bonus at the goal, so ending is worth
    exactly as much as staying at the goal forever.
    """
    tilt: float
    """Weight of -tilt angle in rad, the angle between the body and the world z axis."""
    ang_vel: float
    """Weight of -|angular velocity|^2."""
    rest: float
    """Weight of -speed * exp(-(distance / goal_bonus.width)^2), asks for rest at the goal."""
    goal: GoalTerm
    goal_bonus: GoalBonusTerm
    heading: HeadingTerm
    speed: SpeedTerm


# region Task
def state_obs(final: dict[str, Array], last_action: Array) -> Array:
    """Observation of the state actor from a state dict as `VisionObstacleEnv` reports it.

    Args:
        final: Arrays `pos`, `quat`, `vel`, `ang_vel` and `goal` of shape (n, 3) or (n, 4).
        last_action: The command applied in the step before, in [-1, 1], shape (n, 4).

    Returns:
        The observation, shape (n, 25).
    """
    rot = R.from_quat(final["quat"]).as_matrix().reshape(-1, 9)
    goal_offset = final["goal"] - final["pos"]
    parts = (final["pos"], rot, final["vel"], final["ang_vel"], goal_offset, last_action)
    return jp.concatenate(parts, axis=-1)


def heading_error(quat: Array, vel: Array) -> Array:
    """Angle in rad between the camera axis (body x) and the horizontal velocity, in [0, pi]."""
    rot = R.from_quat(quat).as_matrix()
    heading = jp.arctan2(rot[:, 1, 0], rot[:, 0, 0])
    course = jp.arctan2(vel[:, 1], vel[:, 0])
    return jp.abs(jp.arctan2(jp.sin(course - heading), jp.cos(course - heading)))


def reward_terms(
    final: dict[str, Array], success: Array, crashed: Array, reward: RewardConfig, gamma: float
) -> dict[str, Array]:
    """Every term of the task reward of a step, on the state the step ended in.

    Args:
        final: The state dict of `VisionObstacleEnv`'s `info["final"]`.
        success: Whether the step settled the drone at the goal.
        crashed: Whether the step ended in a crash.
        reward: Weights of the terms.
        gamma: Discount factor, for the success bonus.

    Returns:
        The terms per world, their sum is the reward.
    """
    pos, quat, vel, ang_vel = final["pos"], final["quat"], final["vel"], final["ang_vel"]
    distance = jp.linalg.norm(final["goal"] - pos, axis=-1)
    near = jp.exp(-((distance / reward.goal_bonus.width) ** 2))
    tilt = jp.arccos(jp.clip(R.from_quat(quat).as_matrix()[:, 2, 2], -1.0, 1.0))
    heading = reward.heading
    ramp = jp.linalg.norm(vel[:, :2], axis=-1) - heading.speed_low
    ramp = jp.clip(ramp / (heading.speed_high - heading.speed_low), 0.0, 1.0)
    excess = jp.maximum(heading_error(quat, vel) - math.radians(heading.dead_zone), 0.0)
    overspeed = jp.maximum(jp.linalg.norm(vel, axis=-1) - reward.speed.max_speed, 0.0)
    r_max = reward.goal.weight + reward.goal_bonus.weight
    bonus = r_max / (1.0 - gamma) if reward.success_bonus else 0.0
    terms = {
        "goal": reward.goal.weight * jp.exp(-reward.goal.scale * distance),
        "goal_bonus": reward.goal_bonus.weight * near,
        "success": jp.where(success, bonus, 0.0),
        "heading": -heading.weight * ramp**2 * (3.0 - 2.0 * ramp) * excess**2,  # Smoothstep
        "speed": -reward.speed.weight * overspeed**2,
        "rest": -reward.rest * jp.linalg.norm(vel, axis=-1) * near,
        "tilt": -reward.tilt * tilt,
        "ang_vel": -reward.ang_vel * jp.sum(ang_vel**2, axis=-1),
    }
    terms = {name: jp.where(crashed, 0.0, term) for name, term in terms.items()}
    return terms | {"crash": jp.where(crashed, reward.crash, 0.0)}


def box_clearance(pos: Array, low: Array, high: Array) -> Array:
    """Distance in m to the nearest wall, floor or ceiling of the flyable box."""
    return jp.min(jp.minimum(pos - low, high - pos), axis=-1)


@struct.dataclass
class StateTask(Wrapper):
    """The vision task with a reward, observed through the simulator state or the frames."""

    base: struct.PyTreeNode = struct.field(pytree_node=True)
    last_action: Array = struct.field(pytree_node=True)
    """The command each world applied in its last step, zero at the start of an episode."""
    clearance: Array = struct.field(pytree_node=True)
    """Smallest distance to the walls of the flyable box in the running episode."""
    frames: bool = struct.field(pytree_node=False)
    """Observe the frames of the base environment for the actor, the vision actor."""

    step: Callable = struct.field(pytree_node=False)
    reset: Callable = struct.field(pytree_node=False)

    @property
    def single_observation_space(self) -> spaces.Space:
        """The flat state observation, or the actor's inputs and the state for the critic."""
        state = spaces.Box(-np.inf, np.inf, (STATE_DIM,), np.float32)
        if not self.frames:
            return state
        actor = dict(self.base.single_observation_space.items())
        actor["frames"] = spaces.Box(0, 255, actor["frames"].shape, np.uint8)
        actor["actions"] = self.single_action_space
        return spaces.Dict({"actor": spaces.Dict(actor), "critic": state})

    @property
    def observation_space(self) -> spaces.Space:
        """Batched observation space matching the wrapper's num_envs."""
        return batch_space(self.single_observation_space, self.num_envs)

    @classmethod
    def create(
        cls,
        base: struct.PyTreeNode,
        task: TaskConfig,
        reward: RewardConfig,
        gamma: float,
        frames: bool = False,
    ) -> StateTask:
        """Add the reward and the observation to the environment.

        Args:
            base: The environment, with a frame stack (`StackFrames`) if `frames`.
            task: The task, for the flyable box.
            reward: Weights of the reward terms.
            gamma: Discount factor, for the success bonus.
            frames: Observe the base environment's frames for the actor and the state for the
                critic, instead of the state alone.
        """
        low, high = jp.asarray(task.bounds_low), jp.asarray(task.bounds_high)

        def observe(base_obs: dict[str, Array], state: Array, last_action: Array) -> Any:
            """The observation of the actor type from the base observation and the state."""
            if not frames:
                return state
            # Bytes in the rollout: a quarter of the memory, the actor scales them back
            stack = jp.round(base_obs["frames"] * 255.0).astype(jp.uint8)
            actor = base_obs | {"frames": stack, "actions": last_action}
            return {"actor": actor, "critic": state}

        def current(env: struct.PyTreeNode) -> dict[str, Array]:
            """State of the running episodes, after the automatic reset of the step."""
            inner = env.unwrapped
            states = inner.data.states
            names = ("pos", "quat", "vel", "ang_vel")
            return {k: getattr(states, k)[:, 0, :] for k in names} | {"goal": inner.goal_pos}

        def reset(
            env: StateTask, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[StateTask, tuple[Array, dict]]:
            base_env, (base_obs, info) = env.base.reset(env.base, seed=seed, options=options)
            state = current(base_env)
            last_action = jp.zeros_like(env.last_action)
            clearance = box_clearance(state["pos"], low, high)
            env = env.replace(base=base_env, last_action=last_action, clearance=clearance)
            return env, (observe(base_obs, state_obs(state, last_action), last_action), info)

        def step(env: StateTask, action: Array) -> tuple[StateTask, tuple[Any, ...]]:
            base_env, (base_obs, _, terminated, truncated, info) = env.base.step(env.base, action)
            applied = jp.clip(action, -1.0, 1.0)  # As the environment applies it
            final, success = info["final"], info["success"]
            crashed = terminated & ~success
            terms = reward_terms(final, success, crashed, reward, gamma)
            clearance = jp.minimum(env.clearance, box_clearance(final["pos"], low, high))
            episode = {
                "crashed_obstacle": info["crashed_obstacle"],
                "crashed_ground": crashed & ~info["crashed_obstacle"],  # Left the flyable box
                "reached": success,
                "reach_time": final["time"],
                "min_clearance": clearance,
                "length": final["time"],
            }
            done = terminated | truncated
            state = current(base_env)
            last_action = jp.where(done[:, None], 0.0, applied)
            clearance = jp.where(done, box_clearance(state["pos"], low, high), clearance)
            final_state = state_obs(final, applied)
            info = info | {
                "reward_terms": terms,
                "episode": episode,
                "final_obs": {"critic": final_state} if frames else final_state,
            }
            env = env.replace(base=base_env, last_action=last_action, clearance=clearance)
            obs = observe(base_obs, state_obs(state, last_action), last_action)
            return env, (obs, sum(terms.values()), terminated, truncated, info)

        n, act_dim = base.num_envs, base.single_action_space.shape[-1]
        return cls(
            base=base,
            last_action=jp.zeros((n, act_dim)),
            clearance=jp.zeros((n,)),
            frames=frames,
            step=step,
            reset=reset,
        )


def make_env(config: Config, num_envs: int) -> StateTask:
    """Build the environment of a run: the obstacle task, the command latency and the task.

    The state actor sees no frames, so its environment renders none. The vision actor's renders
    and stacks them as `vision/train.py` does, `vision.stack` frames `vision.stride` steps apart.
    """
    task, vision = config.env, config.actor == "vision"
    args = config.randomization.args()
    ranges, noise, drop, camera_latency, action_latency = vision_train.build_randomization(args)
    env = VisionObstacleEnv.create(
        scene=splat(task.scene, task.variant),
        n_envs=num_envs,
        max_episode_time=task.episode_time,
        control="attitude",
        ranges=ranges,
        noise=noise,
        goal_radius=task.goal_radius,
        rest_speed=task.rest_speed,
        bounds_low=task.bounds_low,
        bounds_high=task.bounds_high,
        goal_low=task.goal_low,
        goal_high=task.goal_high,
        spawn_low=task.spawn_low,
        spawn_high=task.spawn_high,
        obstacle_params=ObstacleParams(n_obstacles=task.n_obstacles),
        render_frames=vision,
    )
    env = ActionDelay.create(env, latency=action_latency)
    if vision:
        stack, stride = config.vision.stack, config.vision.stride
        env = StackFrames.create(env, stack, stride, drop=drop, latency=camera_latency)
    return StateTask.create(env, task, config.reward, config.ppo.gamma, frames=vision)
