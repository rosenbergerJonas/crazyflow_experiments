"""Reach a goal behind a field of cylindrical obstacles.

The drone starts on one side of a field of vertical cylinders and has to reach a goal on the other
side, commanding attitude and collective thrust. The obstacle bases are drawn uniformly in a box,
and a fence of fixed posts continues the field on both sides along its center line, with gaps
narrower than the drone, so the field cannot be bypassed. An episode ends when the drone touches an
obstacle or the floor, or after a fixed time. The policy observes its state, the goal and the
horizontal offsets to the nearest obstacles.

Every reward term is reported per world in `info["reward_terms"]`, and the outcome of finished
episodes in `info["episode"]`, so training logs and evaluations read the same numbers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import flax.struct as struct
import jax
import jax.numpy as jp
import mujoco
import numpy as np
from crazyflow.control import Control
from crazyflow.dynamics import load_params
from crazyflow.sim import Dynamics, Sim
from crazyflow.sim.pipeline import append_fn
from crazyflow.sim.visualize import draw_points
from crazyflow.utils import leaf_replace
from gymnasium import spaces
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space
from jax import Array

from crazyflow_experiments.core.envs.drone_env import DroneEnv, create_action_space

if TYPE_CHECKING:
    from crazyflow.sim.data import SimData

FAR_AWAY = 10.0  # m, offset of the padding observed in place of missing or hidden obstacles
MARKER_SIZE = 0.04  # m, radius of the start and goal spheres drawn by `render`
POST_COLOR = np.array([1.0, 0.8, 0.0, 0.4])  # Color of the obstacles drawn by `render`
# Free camera above the field, looking down at it from the start side
OVERVIEW_CAMERA = {"lookat": [0.0, 0.0, 1.0], "distance": 5.0, "azimuth": -90.0, "elevation": -60.0}


# region Parameters
@dataclass(frozen=True)
class ObstacleReachParams:
    """Layout of the obstacle field, the sampling boxes and the episode settings."""

    n_obstacles: int
    """Number of randomly placed obstacles."""
    n_fence_posts: int
    """Number of fixed fence posts, half on each side of the field. 0 disables the fence."""
    fence_spacing: float
    """Distance between the axes of neighboring fence posts in m."""
    n_observed: int
    """Number of nearest obstacles the policy observes."""
    observe_obstacles: bool
    """If false, the policy only observes padding, while the obstacles still end the episode."""
    obstacle_radius: float
    """Radius of the obstacle cylinders in m."""
    obstacle_height: float
    """Height of the obstacle cylinders above the floor in m."""
    drone_radius: float
    """Radius of the sphere around the drone's center that must not touch an obstacle in m."""
    field_min: tuple[float, float]
    """Lower corner of the box the obstacle axes are drawn from, xy in m."""
    field_max: tuple[float, float]
    """Upper corner of the box the obstacle axes are drawn from, xy in m."""
    start_min: tuple[float, float, float]
    """Lower corner of the box the start position is drawn from in m."""
    start_max: tuple[float, float, float]
    """Upper corner of the box the start position is drawn from in m."""
    start_speed: float
    """Bound of the uniform start velocity per axis in m/s."""
    goal_min: tuple[float, float, float]
    """Lower corner of the box the goal is drawn from in m."""
    goal_max: tuple[float, float, float]
    """Upper corner of the box the goal is drawn from in m."""
    reach_radius: float
    """Distance to the goal in m within which an episode counts as having reached it."""
    max_episode_time: float
    """Episode duration in s, after which episodes are truncated."""
    freq: int
    """Control frequency in Hz, the rate at which the policy acts."""

    def __post_init__(self) -> None:
        """Check the layout for consistency."""
        if self.n_fence_posts % 2:
            raise ValueError(f"env.n_fence_posts must be even, got {self.n_fence_posts}")
        gap = self.fence_spacing - 2 * self.obstacle_radius
        if self.n_fence_posts and gap >= 2 * self.drone_radius:
            raise ValueError(
                f"env.fence_spacing {self.fence_spacing} leaves gaps of {gap:.3f} m between the "
                f"posts, wide enough for a drone of radius {self.drone_radius} m to pass"
            )
        if self.n_observed < 1:
            raise ValueError(f"env.n_observed must be at least 1, got {self.n_observed}")
        boxes = {
            "field": (self.field_min, self.field_max),
            "start": (self.start_min, self.start_max),
            "goal": (self.goal_min, self.goal_max),
        }
        for name, (low, high) in boxes.items():
            if any(lo > hi for lo, hi in zip(low, high)):
                raise ValueError(f"env.{name}_min {low} exceeds env.{name}_max {high}")

    @property
    def n_total(self) -> int:
        """Number of obstacles including the fence posts."""
        return self.n_obstacles + self.n_fence_posts

    @property
    def contact_distance(self) -> float:
        """Horizontal distance between drone center and obstacle axis at which they touch in m."""
        return self.obstacle_radius + self.drone_radius


@dataclass(frozen=True)
class GoalTerm:
    """Dense attraction to the goal, `weight * exp(-scale * distance)`."""

    weight: float
    scale: float
    """Decay of the reward with the distance to the goal in 1/m."""


@dataclass(frozen=True)
class GoalBonusTerm:
    """Sharp bonus at the goal for the final approach, `weight * exp(-(distance / width)^2)`."""

    weight: float
    width: float
    """Distance in m at which the bonus has fallen to 1/e."""


@dataclass(frozen=True)
class ProximityTerm:
    """Penalty `-weight * sum(max(range - clearance, 0))` near the obstacle surfaces."""

    weight: float
    range: float
    """Clearance in m below which the penalty starts."""


@dataclass(frozen=True)
class ObstacleReachReward:
    """Weights of the task reward terms. A weight of 0 switches a term off."""

    goal: GoalTerm
    goal_bonus: GoalBonusTerm
    proximity: ProximityTerm
    progress: float
    """Weight of the progress term `progress * (d_before - d_after)` per m, the distance to the goal
    gained in the step. Summed over an episode it is `progress * (d_start - d_end)`, without a
    discount, and hovering earns nothing. Like every task term it is zero in the crash step, so
    an episode keeps only the progress it made before the crash."""
    ang_vel: float
    """Weight of the penalty `-ang_vel * |angular velocity|^2` against fast attitude changes."""
    crash: float
    """Reward of the step that ends an episode in a crash. It replaces the other task terms."""


# region Helpers
def clearance(pos_xy: Array, obstacles: Array, contact_distance: float) -> Array:
    """Horizontal gap between the drone and every obstacle, negative when they touch.

    Args:
        pos_xy: Horizontal drone positions, shape (n, 2).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        contact_distance: Distance between drone center and obstacle axis at contact in m.

    Returns:
        The clearance to each obstacle in m, shape (n, m).
    """
    return jp.linalg.norm(pos_xy[:, None, :] - obstacles, axis=-1) - contact_distance


def nearest_offsets(pos_xy: Array, obstacles: Array, k: int) -> Array:
    """Horizontal offsets from the drone to its k nearest obstacles, nearest first.

    Worlds with fewer than k obstacles are padded with offsets far away, behind the real ones.

    Args:
        pos_xy: Horizontal drone positions, shape (n, 2).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2). m may be 0.
        k: Number of obstacles to return.

    Returns:
        The offsets, flattened to shape (n, 2 * k).
    """
    offsets = obstacles - pos_xy[:, None, :]
    if (missing := k - obstacles.shape[1]) > 0:
        padding = jp.full((offsets.shape[0], missing, 2), FAR_AWAY, dtype=offsets.dtype)
        offsets = jp.concatenate([offsets, padding], axis=1)
    _, nearest = jax.lax.top_k(-jp.linalg.norm(offsets, axis=-1), k)
    offsets = jp.take_along_axis(offsets, nearest[..., None], axis=1)
    return offsets.reshape(offsets.shape[0], 2 * k)


def draw_post(sim: Sim, x: float, y: float, radius: float, height: float, rgba: np.ndarray) -> None:
    """Draw an upright cylinder from the floor to `height` into the viewer of a simulation.

    The cylinder stands along the world z axis, so it needs no rotation, unlike crazyflow's
    `draw_capsule`, which computes one for every marker.
    """
    if sim.viewer is None:
        return
    sim.viewer.viewer.add_marker(
        type=mujoco.mjtGeom.mjGEOM_CYLINDER,
        pos=np.array([x, y, height / 2]),
        size=np.array([radius, height / 2, 0.0]),  # Radius and half height
        mat=np.eye(3).reshape(9),
        rgba=rgba,
    )


def fence_posts(params: ObstacleReachParams) -> Array:
    """Positions of the fence posts, shape (n_fence_posts, 2).

    The posts continue the field on both sides along its center line in y. The first post on each
    side stands at the field's edge, so the edge is not an open lane.
    """
    distance = jp.arange(params.n_fence_posts // 2) * params.fence_spacing
    x = jp.concatenate([params.field_max[0] + distance, params.field_min[0] - distance])
    y = jp.full_like(x, (params.field_min[1] + params.field_max[1]) / 2)
    return jp.stack([x, y], axis=-1)


def hover_rotor_state(dynamics: Dynamics, drone: str) -> np.ndarray:
    """Rotor state that holds the drone in hover, to start episodes without a spin-up.

    Args:
        dynamics: Dynamics model of the simulation.
        drone: Drone model.

    Returns:
        RPM per motor for the first principles dynamics, the collective thrust in N for the fitted
        models, which hold the thrust command as their rotor state.
    """
    params = load_params(dynamics, drone)
    weight = -params["mass"] * params["gravity_vec"][2]
    if Dynamics(dynamics) == Dynamics.first_principles:
        # Per motor thrust c0 + c1 w + c2 w^2 = weight / 4, solved for the rotor speed w
        c0, c1, c2 = np.atleast_2d(params["rpm2thrust"]).T
        return (-c1 + np.sqrt(c1**2 - 4 * c2 * (c0 - weight / 4))) / (2 * c2)
    return np.asarray((weight - params["acc_coef"]) / params["cmd_f_coef"])


# region Environment
class ObstacleReachEnv(DroneEnv):
    """Reach a goal behind a field of cylindrical obstacles.

    Pass the environment as an argument to jitted functions. Episodes reset automatically in the step
    that ends them, so the returned observation of a finished world is the start of its next
    episode, and `info["final_obs"]` holds the observation the episode ended in.
    """

    autoreset_mode: AutoresetMode = struct.field(pytree_node=False)
    params: ObstacleReachParams = struct.field(pytree_node=False)

    goal_pos: Array = struct.field(pytree_node=True)
    """Goal position of every world, shape (n, 3)."""
    start_pos: Array = struct.field(pytree_node=True)
    """Start position of the current episode, shape (n, 3)."""
    obstacles: Array = struct.field(pytree_node=True)
    """Horizontal positions of the obstacle axes, random obstacles first, shape (n, m, 2)."""
    reached: Array = struct.field(pytree_node=True)
    """Whether the current episode has come within the reach radius of the goal, shape (n,)."""
    reach_time: Array = struct.field(pytree_node=True)
    """Time in s at which the current episode first reached the goal, inf before, shape (n,)."""
    min_clearance: Array = struct.field(pytree_node=True)
    """Smallest clearance to any obstacle in the current episode in m, shape (n,)."""
    goal_distance: Array = struct.field(pytree_node=True)
    """Distance to the goal in m at the start of the coming step, shape (n,)."""

    def render(
        self, world: int = 0, mode: str = "human", cam_config: dict | None = None
    ) -> np.ndarray | None:
        """Draw obstacles, start and goal of one world and render it.

        The markers are drawn into an existing viewer, so the first call of a fresh simulation, which
        opens the viewer, shows the drone alone.

        Args:
            world: World to render.
            mode: `"human"` for the interactive viewer, `"rgb_array"` for an offscreen image.
            cam_config: Camera of the viewer, by default an overview of the field from above.

        Returns:
            The image for offscreen modes, None for the interactive viewer.
        """
        params = self.params
        # One transfer, since indexing JAX arrays on the host dispatches an operation per index
        obstacles, start, goal = jax.device_get((self.obstacles, self.start_pos, self.goal_pos))
        for x, y in obstacles[world]:
            draw_post(self.sim, x, y, params.obstacle_radius, params.obstacle_height, POST_COLOR)
        draw_points(self.sim, start[None, world], rgba=np.array([0, 1.0, 0, 1.0]), size=MARKER_SIZE)
        draw_points(self.sim, goal[None, world], rgba=np.array([1.0, 0, 0, 1.0]), size=MARKER_SIZE)
        self.sim.data = self.data
        cam_config = OVERVIEW_CAMERA if cam_config is None else cam_config
        return self.sim.render(mode=mode, world=world, cam_config=cam_config)

    @classmethod
    def create(
        cls,
        params: ObstacleReachParams,
        reward: ObstacleReachReward,
        num_envs: int = 1,
        drone: str = "cf21B_500",
        dynamics: Dynamics | str = Dynamics.so_rpy,
        sim_freq: int = 500,
        device: str = "cpu",
    ) -> ObstacleReachEnv:
        """Create the environment.

        Args:
            params: Layout of the obstacle field, sampling boxes and episode settings.
            reward: Weights of the task reward terms.
            num_envs: Number of parallel worlds.
            drone: Drone model.
            dynamics: Dynamics model of the simulation.
            sim_freq: Simulation frequency in Hz, a multiple of `params.freq`.
            device: Device of the simulation and the environment state.

        Returns:
            The environment, not yet reset.
        """
        if sim_freq % params.freq:
            raise ValueError(f"sim_freq {sim_freq} is not a multiple of freq {params.freq}")
        jax_device = jax.devices(device)[0]
        sim = Sim(
            n_worlds=num_envs,
            n_drones=1,
            drone=drone,
            dynamics=dynamics,
            control=Control.attitude,
            device=device,
            freq=sim_freq,
            attitude_freq=sim_freq,
        )
        n_substeps = sim_freq // params.freq
        start_min, start_max = jp.array(params.start_min), jp.array(params.start_max)
        goal_min, goal_max = jp.array(params.goal_min), jp.array(params.goal_max)
        field_min, field_max = jp.array(params.field_min), jp.array(params.field_max)
        fence = fence_posts(params)
        hover = jp.asarray(hover_rotor_state(dynamics, drone))

        def _randomize_start(data: SimData, default_data: SimData, mask: Array | None) -> SimData:
            """Draw start position and velocity, and spin the rotors up to hover."""
            shape = (data.core.n_worlds, data.core.n_drones, 3)
            key, pos_key, vel_key = jax.random.split(data.core.rng_key, 3)
            pos = jax.random.uniform(pos_key, shape, minval=start_min, maxval=start_max)
            speed = params.start_speed
            vel = jax.random.uniform(vel_key, shape, minval=-speed, maxval=speed)
            rotor_vel = jp.broadcast_to(hover, data.states.rotor_vel.shape)
            states = leaf_replace(data.states, mask, pos=pos, vel=vel, rotor_vel=rotor_vel)
            return data.replace(states=states, core=data.core.replace(rng_key=key))

        append_fn(sim.reset_pipeline, _randomize_start, name="randomize_start")
        sim.build_reset_fn()

        single_action_space = create_action_space(Control.attitude, sim.drone)
        action_space = batch_space(single_action_space, num_envs)
        unbounded = {"low": -np.inf, "high": np.inf}
        single_observation_space = spaces.Dict(
            {
                "pos": spaces.Box(**unbounded, shape=(3,)),
                "quat": spaces.Box(**unbounded, shape=(4,)),
                "vel": spaces.Box(**unbounded, shape=(3,)),
                "ang_vel": spaces.Box(**unbounded, shape=(3,)),
                "goal_offset": spaces.Box(**unbounded, shape=(3,)),
                "obstacle_offsets": spaces.Box(**unbounded, shape=(2 * params.n_observed,)),
            }
        )
        observation_space = batch_space(single_observation_space, num_envs)

        def _sample_layout(
            key: Array, goal: Array, obstacles: Array, mask: Array | None
        ) -> tuple[Array, Array]:
            """Draw goal and obstacle field of the worlds in mask, or of all worlds without one."""
            goal_key, field_key = jax.random.split(key)
            new_goal = jax.random.uniform(goal_key, goal.shape, minval=goal_min, maxval=goal_max)
            field_shape = (num_envs, params.n_obstacles, 2)
            field = jax.random.uniform(field_key, field_shape, minval=field_min, maxval=field_max)
            fence_all = jp.broadcast_to(fence, (num_envs, *fence.shape))
            new_obstacles = jp.concatenate([field, fence_all], axis=1)
            if mask is None:
                return new_goal, new_obstacles
            new_goal = jp.where(mask[:, None], new_goal, goal)
            return new_goal, jp.where(mask[:, None, None], new_obstacles, obstacles)

        def _obs(data: SimData, goal: Array, obstacles: Array) -> dict[str, Array]:
            pos = data.states.pos[:, 0, :]
            visible = obstacles if params.observe_obstacles else obstacles[:, :0]
            return {
                "pos": pos,
                "quat": data.states.quat[:, 0, :],
                "vel": data.states.vel[:, 0, :],
                "ang_vel": data.states.ang_vel[:, 0, :],
                "goal_offset": goal - pos,
                "obstacle_offsets": nearest_offsets(pos[:, :2], visible, params.n_observed),
            }

        def _reward_terms(
            data: SimData, goal: Array, distance_before: Array, gap: Array, crashed: Array
        ) -> dict[str, Array]:
            """Task reward terms of every world. The crash term replaces the others on a crash."""
            distance = jp.linalg.norm(data.states.pos[:, 0, :] - goal, axis=-1)
            ang_vel = data.states.ang_vel[:, 0, :]
            terms = {
                "goal": reward.goal.weight * jp.exp(-reward.goal.scale * distance),
                "goal_bonus": reward.goal_bonus.weight
                * jp.exp(-((distance / reward.goal_bonus.width) ** 2)),
                "progress": reward.progress * (distance_before - distance),
                "proximity": -reward.proximity.weight
                * jp.sum(jp.maximum(reward.proximity.range - gap, 0.0), axis=-1),
                "ang_vel": -reward.ang_vel * jp.sum(ang_vel**2, axis=-1),
            }
            terms = {name: jp.where(crashed, 0.0, term) for name, term in terms.items()}
            terms["crash"] = jp.where(crashed, reward.crash, 0.0)
            return terms

        def _reset(
            env: ObstacleReachEnv, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[ObstacleReachEnv, tuple[dict[str, Array], dict]]:
            data = env.data
            if seed is not None:
                rng_key = jax.device_put(jax.random.key(seed), jax_device)
                data = data.replace(core=data.core.replace(rng_key=rng_key))
            rng_key, layout_key = jax.random.split(data.core.rng_key)
            data = data.replace(core=data.core.replace(rng_key=rng_key))
            goal, obstacles = _sample_layout(layout_key, env.goal_pos, env.obstacles, None)
            data = sim._reset(data, sim.default_data, None)
            start = data.states.pos[:, 0, :]
            env = env.replace(
                data=data,
                steps=jp.zeros_like(env.steps),
                _marked_for_reset=jp.zeros_like(env._marked_for_reset),
                goal_pos=goal,
                start_pos=start,
                obstacles=obstacles,
                reached=jp.zeros_like(env.reached),
                reach_time=jp.full_like(env.reach_time, jp.inf),
                min_clearance=jp.full_like(env.min_clearance, jp.inf),
                goal_distance=jp.linalg.norm(start - goal, axis=-1),
            )
            return env, (_obs(data, goal, obstacles), {})

        def _step(
            env: ObstacleReachEnv, action: Array
        ) -> tuple[ObstacleReachEnv, tuple[dict[str, Array], Array, Array, Array, dict]]:
            data = env.data
            # 1. Apply the attitude command, clipped to the action space, and simulate
            low, high = action_space.low, action_space.high
            cmd = jp.clip(action, low, high).reshape((num_envs, 1, -1))
            attitude = data.controls.attitude.replace(staged_cmd=cmd)
            data = data.replace(controls=data.controls.replace(attitude=attitude))
            data = sim._step(data, n_substeps)
            # 2. Outcome of the step, evaluated on the state before the automatic reset
            pos = data.states.pos[:, 0, :]
            gap = clearance(pos[:, :2], env.obstacles, params.contact_distance)
            below_top = pos[:, 2] <= params.obstacle_height
            hit_obstacle = jp.any(gap < 0.0, axis=-1) & below_top
            hit_ground = pos[:, 2] < 0.0
            terminated = hit_obstacle | hit_ground
            time = data.core.steps[:, 0] / data.core.freq
            truncated = time >= params.max_episode_time
            done = terminated | truncated
            goal_distance = jp.linalg.norm(pos - env.goal_pos, axis=-1)
            reached_now = goal_distance < params.reach_radius
            reach_time = jp.where(env.reached | ~reached_now, env.reach_time, time)
            reached = env.reached | reached_now
            min_clearance = jp.minimum(env.min_clearance, jp.min(gap, axis=-1))
            terms = _reward_terms(data, env.goal_pos, env.goal_distance, gap, terminated)
            reward = sum(terms.values())
            info = {
                "final_obs": _obs(data, env.goal_pos, env.obstacles),
                "final_state": {
                    "pos": pos,
                    "quat": data.states.quat[:, 0, :],
                    "vel": data.states.vel[:, 0, :],
                    "obstacles": env.obstacles,
                },
                "reward_terms": terms,
                "episode": {
                    "crashed_obstacle": hit_obstacle,
                    "crashed_ground": hit_ground & ~hit_obstacle,
                    "reached": reached,
                    "reach_time": reach_time,
                    "goal_distance": goal_distance,
                    "min_clearance": min_clearance,
                    "length": time,
                },
            }
            # 3. Reset the finished worlds within this step
            rng_key, layout_key = jax.random.split(data.core.rng_key)
            data = data.replace(core=data.core.replace(rng_key=rng_key))
            goal, obstacles = _sample_layout(layout_key, env.goal_pos, env.obstacles, done)
            data = sim._reset(data, sim.default_data, done)
            new_pos = data.states.pos[:, 0, :]
            # A new episode measures its progress from its own start and goal
            new_distance = jp.linalg.norm(new_pos - goal, axis=-1)
            env = env.replace(
                data=data,
                steps=data.core.steps // n_substeps,
                goal_pos=goal,
                start_pos=jp.where(done[:, None], new_pos, env.start_pos),
                obstacles=obstacles,
                reached=reached & ~done,
                reach_time=jp.where(done, jp.inf, reach_time),
                min_clearance=jp.where(done, jp.inf, min_clearance),
                goal_distance=jp.where(done, new_distance, goal_distance),
            )
            return env, (_obs(data, goal, obstacles), reward, terminated, truncated, info)

        zeros = jp.zeros((num_envs,), dtype=jp.float32, device=jax_device)
        return cls(
            sim=sim,
            num_envs=num_envs,
            max_episode_time=params.max_episode_time,
            dynamics=dynamics,
            control=Control.attitude,
            drone=drone,
            freq=params.freq,
            device=device,
            single_action_space=single_action_space,
            action_space=action_space,
            single_observation_space=single_observation_space,
            observation_space=observation_space,
            n_substeps=n_substeps,
            data=sim.data,
            steps=jp.zeros((num_envs, 1), dtype=jp.int32, device=jax_device),
            _marked_for_reset=jp.zeros((num_envs,), dtype=jp.bool_, device=jax_device),
            reset=jax.jit(_reset),
            step=jax.jit(_step),
            autoreset_mode=AutoresetMode.SAME_STEP,
            params=params,
            goal_pos=jp.zeros((num_envs, 3), dtype=jp.float32, device=jax_device),
            start_pos=jp.zeros((num_envs, 3), dtype=jp.float32, device=jax_device),
            obstacles=jp.zeros((num_envs, params.n_total, 2), dtype=jp.float32, device=jax_device),
            reached=jp.zeros((num_envs,), dtype=jp.bool_, device=jax_device),
            reach_time=jp.full_like(zeros, jp.inf),
            min_clearance=jp.full_like(zeros, jp.inf),
            goal_distance=zeros,
        )
