"""Vision reach environment with randomly placed cylindrical obstacles.

The task of `core/envs/vision_reach_env.py`, reaching a goal in the splat scene from camera images,
with `ObstacleParams.n_obstacles` upright poles in every world. Each world draws its own layout at
the start of an episode, clear of the start and the goal, and touching a pole ends the episode like
leaving the flyable space. The poles are rendered into the camera frames as gaussians, one block per
pole that the renderer moves onto the pole's place in each world.

The environment state holds the obstacle positions, which the policy does not observe, as privileged
information for an expert or a safety filter.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import flax.struct as struct
import jax
import jax.numpy as jp
import mujoco
import numpy as np
import splax
from crazyflow.control import Control
from crazyflow.sim import Sim
from crazyflow.sim.functional import attitude_control, state_control
from crazyflow.sim.pipeline import append_fn
from crazyflow.sim.sensors.splat import camera_intrinsics, viewmats
from crazyflow.sim.sim import sync_sim2mjx
from crazyflow.sim.splat import SPLATS_KEY, attach_splats
from crazyflow.sim.visualize import draw_points
from crazyflow.utils import leaf_replace
from gymnasium import spaces
from gymnasium.vector import AutoresetMode
from gymnasium.vector.utils import batch_space
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.core.envs import domain_randomization as dr
from crazyflow_experiments.core.envs.augmentation import CameraNoise, build_augment, build_zoom
from crazyflow_experiments.core.envs.obstacle_reach_env import draw_post
from crazyflow_experiments.core.envs.vision_reach_env import (
    VisionReachEnv,
    _splat_pool,
    attitudes,
    mount_camera,
    set_inertial,
    setpoints,
)
from crazyflow_experiments.core.envs.wrappers import Wrapper
from crazyflow_experiments.vision_obstacles.obstacles import (
    ObstacleParams,
    clearance,
    placements,
    pole_gaussians,
    sample_obstacles,
)

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Callable, Sequence

    from crazyflow.sim.data import SimData
    from jax import Array
    from numpy.typing import NDArray

POLES_KEY = "poles"  # Plugin data of the pole gaussians, one block per obstacle
POLE_COLOR = np.array([122 / 255, 181 / 255, 29 / 255, 0.6])  # Poles drawn by `render`
# Free camera of `render` above the room's center, looking down at the flyable space at an angle
ROOM_CAMERA = {"lookat": [0.25, 0.1, 1.0], "distance": 5.0, "azimuth": -90.0, "elevation": -45.0}


class VisionObstacleEnv(VisionReachEnv):
    """Vision reach environment with randomly placed poles that end an episode on contact."""

    obstacle_params: ObstacleParams = struct.field(pytree_node=False)
    obstacles: Array = struct.field(pytree_node=True)
    """Horizontal positions of the pole axes in every world, shape (n, n_obstacles, 2)."""

    # Non-jittable functions
    def render(
        self, world: int = 0, mode: str = "human", cam_config: dict | None = None
    ) -> NDArray | None:
        """Draw the poles and the goal of one world into the MuJoCo viewer and render it.

        MuJoCo draws the collision cylinders, not the splat, so the view shows the geometry the
        episode ends on. The markers are drawn into an existing viewer, so the first call of a fresh
        simulation, which opens the viewer, shows the drone alone.

        Args:
            world: World to render.
            mode: `"human"` for the interactive viewer, `"rgb_array"` for an offscreen image.
            cam_config: Camera of the viewer, by default an overview of the room.

        Returns:
            The image for offscreen modes, None for the interactive viewer.
        """
        params = self.obstacle_params
        # One transfer, since indexing JAX arrays on the host dispatches an operation per index
        obstacles, goal = jax.device_get((self.obstacles, self.goal_pos))
        for x, y in obstacles[world]:
            draw_post(self.sim, x, y, params.obstacle_radius, params.obstacle_height, POLE_COLOR)
        draw_points(self.sim, goal[None, world], rgba=np.array([1.0, 0, 0, 1.0]), size=0.04)
        self.sim.data = self.data
        cam_config = ROOM_CAMERA if cam_config is None else cam_config
        return self.sim.render(mode=mode, world=world, cam_config=cam_config)

    @classmethod
    def create(
        cls,
        scene: Path,
        variants: Sequence[Path] = (),
        n_envs: int = 1,
        max_episode_time: float = 8.0,
        control: Control | str = Control.state,
        ranges: dr.Ranges = dr.Ranges(),
        noise: CameraNoise = CameraNoise(),
        goal_radius: float = 0.2,
        rest_speed: float = 0.1,
        resolution: tuple[int, int] = VisionReachEnv.RESOLUTION,
        bounds_low: tuple[float, float, float] = (-1.5, -1.2, 0.1),
        bounds_high: tuple[float, float, float] = (2.0, 1.4, 2.3),
        goal_low: tuple[float, float, float] = (-1.3, -1.0, 0.8),
        goal_high: tuple[float, float, float] = (1.8, 1.2, 1.6),
        spawn_low: tuple[float, float, float] = (-1.3, -1.0, 0.2),
        spawn_high: tuple[float, float, float] = (1.8, 1.2, 2.2),
        obstacle_params: ObstacleParams = ObstacleParams(),
        render_frames: bool = True,
    ) -> VisionObstacleEnv:
        """Create a jittable vision reach environment with obstacles, without render support.

        Args:
            scene: Path to the scene splat the observations are rendered from.
            variants: Further reconstructions of the same scene to draw from.
            n_envs: Number of parallel environments.
            max_episode_time: Maximum episode time in seconds.
            control: Control interface the actions are sent through.
            ranges: Spread of every randomized quantity.
            noise: Magnitude of every camera effect.
            goal_radius: Distance in m counted as reaching the goal.
            rest_speed: Speed in m/s below which the drone counts as having settled on it.
            resolution: Policy image resolution, as (width, height).
            bounds_low: Lower corner of the flyable space.
            bounds_high: Upper corner of the flyable space.
            goal_low: Lower corner of the box goals are drawn from.
            goal_high: Upper corner of the goal box.
            spawn_low: Lower corner of the box the drone spawns in.
            spawn_high: Upper corner of the spawn box.
            obstacle_params: Number, size, look and placement of the poles.
            render_frames: Render the camera frames. Without, the frames stay black, for a policy
                that does not see them: rendering takes almost all the time of a step.
        """
        jax_device = jax.devices("gpu")[0]
        sim = Sim(
            n_worlds=n_envs,
            drone=cls.DRONE,
            control=control,
            freq=cls.SIM_FREQ,
            attitude_freq=cls.SIM_FREQ,
            body_rate_freq=cls.SIM_FREQ,
            force_torque_freq=cls.SIM_FREQ,
            device="gpu",
        )
        render_fovy = cls.CAM_FOVY + ranges.cam_fovy_range
        mount_camera(sim, render_fovy)
        attach_splats(sim, scene=scene)
        pool_key = "splat_pool"
        pool = _splat_pool(sim.data.plugins[SPLATS_KEY], variants)
        # The pole gaussians follow the scene's in every render, block k moved onto obstacle k
        n_obstacles = obstacle_params.n_obstacles
        pole = pole_gaussians(obstacle_params, sim.data.plugins[SPLATS_KEY].sh_colors.shape[1])
        poles = tuple(jp.concatenate([leaf[:0]] + [leaf] * n_obstacles) for leaf in pole)
        n_scene, n_pole = sim.data.plugins[SPLATS_KEY].means.shape[0], pole[0].shape[0]
        slices = tuple(
            (n_scene + k * n_pole, n_scene + (k + 1) * n_pole) for k in range(n_obstacles)
        )
        plugins = {pool_key: pool, POLES_KEY: jax.device_put(poles, jax_device)}
        sim.data = sim.data.replace(plugins=sim.data.plugins | plugins)
        sim.data = set_inertial(sim.data, cls.MASS)  # The camera makes the drone heavier
        sim.build_default_data()

        floor, ceiling = bounds_low[2], bounds_high[2]
        settle_steps = round(cls.SETTLE_TIME * cls.FREQ)
        lower = jp.array(bounds_low[:2], jp.float32, device=jax_device)
        upper = jp.array(bounds_high[:2], jp.float32, device=jax_device)
        goal_low = jp.array(goal_low, jp.float32, device=jax_device)
        goal_high = jp.array(goal_high, jp.float32, device=jax_device)
        spawn_low = jp.array(spawn_low, jp.float32, device=jax_device)
        spawn_high = jp.array(spawn_high, jp.float32, device=jax_device)
        # Rotor speed holding hover thrust, so an episode does not open with the drone dropping
        polynomial = np.asarray(cls.PARAMS["rpm2thrust"], dtype=np.float64)[::-1].copy()
        polynomial[-1] -= cls.MASS * 9.81 / 4
        hover_rpm = float(np.roots(polynomial).max())

        def _randomize_mass_inertia(data: SimData, default_data: SimData, mask: Array) -> SimData:
            key, inertia_key = jax.random.split(data.core.rng_key)
            data = dr.randomize_mass_inertia(data, default_data, mask, inertia_key, ranges)
            return data.replace(core=data.core.replace(rng_key=key))

        def _randomize_position(data: SimData, _: SimData, mask: Array | None) -> SimData:
            shape = (data.core.n_worlds, data.core.n_drones)
            key, pos_key, yaw_key = jax.random.split(data.core.rng_key, 3)
            data = data.replace(core=data.core.replace(rng_key=key))
            pos = jax.random.uniform(pos_key, (*shape, 3), minval=spawn_low, maxval=spawn_high)
            yaw = jax.random.uniform(yaw_key, shape, minval=-jp.pi, maxval=jp.pi)
            quat = R.from_euler("z", yaw[..., None]).as_quat()
            return data.replace(
                states=leaf_replace(
                    data.states,
                    mask,
                    pos=pos,
                    quat=quat.reshape(*shape, 4),
                    vel=jp.zeros_like(pos),
                    ang_vel=jp.zeros_like(pos),
                    rotor_vel=jp.full((*shape, 4), hover_rpm),
                )
            )

        append_fn(sim.reset_pipeline, _randomize_mass_inertia, name="randomize_mass_inertia")
        append_fn(sim.reset_pipeline, _randomize_position, name="randomize_position")
        sim_reset = sim.build_reset_fn()
        sim_step = sim.build_step_fn()
        default_data = sim.default_data

        def _draw_scene(env: VisionObstacleEnv, key: Array) -> VisionObstacleEnv:
            data = env.unwrapped.data
            pool = data.plugins[pool_key]
            size = data.plugins[SPLATS_KEY].means.shape[0]
            start = jax.random.randint(key, (), 0, pool.means.shape[0] // size) * size
            drawn = jax.tree.map(lambda leaf: jax.lax.dynamic_slice_in_dim(leaf, start, size), pool)
            return Wrapper.recursive_replace(
                env, data=data.replace(plugins=data.plugins | {SPLATS_KEY: drawn})
            )

        width, height = resolution
        single_action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        action_space = batch_space(single_action_space, sim.n_worlds)
        single_observation_space = spaces.Dict(
            {
                "frame": spaces.Box(0.0, 1.0, shape=(1, height, width)),
                "ang_vel": spaces.Box(-np.inf, np.inf, shape=(3,)),
                "acc": spaces.Box(-np.inf, np.inf, shape=(3,)),
                "goal": spaces.Box(-np.inf, np.inf, shape=(3,)),  # In  world frame
            }
        )
        observation_space = batch_space(single_observation_space, sim.n_worlds)

        n_substeps = sim.freq // cls.FREQ
        render_resolution = (round(cls.RENDER_SCALE * width), round(cls.RENDER_SCALE * height))
        render_rgb = build_render_fn(sim, render_resolution, slices)
        zoom = build_zoom(render_resolution, resolution, render_fovy)
        augment = build_augment(resolution, cls.CAM_FOVY, noise)

        def _frame(data: SimData, obstacles: Array, domain: dr.Domain, key: Array) -> Array:
            """Grayscale image of the onboard camera, seen through its randomized mounting."""
            if not render_frames:
                return jp.zeros((n_envs, 1, height, width))
            rot = R.from_quat(data.states.quat[:, 0, :])
            # The model carries the mount, so only the per world jitter goes through the pose
            pos = data.states.pos[:, 0, :] + rot.apply(domain.cam_offset)
            quat = (rot * R.from_quat(domain.cam_rot)).as_quat()
            states = data.states.replace(pos=pos[:, None, :], quat=quat[:, None, :])
            render = render_rgb(data.replace(states=states), obstacles) @ cls.LUMINANCE
            image = zoom(render, cls.CAM_FOVY + domain.cam_fovy)
            body_vel = rot.apply(data.states.vel[:, 0, :], inverse=True)
            ang_vel = data.states.ang_vel[:, 0, :]
            keys = jax.random.split(key, n_envs)
            return augment(image, domain.photometry, ang_vel, body_vel, keys)[:, None]

        def _imu(data: SimData, imu_bias: Array, key: Array) -> tuple[Array, Array]:
            """Gyroscope and accelerometer readings with a drifting bias and white noise."""
            gyro_key, accel_key = jax.random.split(key)
            rot = R.from_quat(data.states.quat[:, 0, :])
            specific_force = rot.apply(
                data.states_deriv.acc[:, 0, :] - data.params.gravity_vec, inverse=True
            )
            gyro = data.states.ang_vel[:, 0, :] + imu_bias[:, :3]
            gyro = gyro + jp.asarray(ranges.gyro_noise) * jax.random.normal(gyro_key, (n_envs, 3))
            accel = specific_force + imu_bias[:, 3:]
            accel_noise = jp.asarray(ranges.accel_noise)
            accel = accel + accel_noise * jax.random.normal(accel_key, (n_envs, 3))
            return gyro, accel

        def _obs(frame: Array, ang_vel: Array, acc: Array, goal: Array) -> dict[str, Array]:
            return {"frame": frame, "ang_vel": ang_vel, "acc": acc, "goal": goal}

        def _apply_action(data: SimData, action: Array) -> SimData:
            """Turn the action into a command for the onboard controller."""
            action = jp.clip(action, -1.0, 1.0)
            rot = R.from_quat(data.states.quat[:, 0, :])
            if control == Control.attitude:
                rpy, thrust = attitudes(rot.as_euler("xyz")[:, 2], action)
                cmd = jp.concatenate([rpy, thrust[:, None]], axis=-1)[:, None, :]
                return attitude_control(data, cmd)
            pos = data.states.pos[:, 0, :]
            setpoint, setpoint_yaw = setpoints(pos, rot, action)
            zeros = jp.zeros((n_envs, 3))
            quat = R.from_euler("z", setpoint_yaw[:, None]).as_quat()
            cmd = jp.concatenate([setpoint, zeros, zeros, quat, zeros], axis=-1)
            return state_control(data, cmd[:, None, :])

        def _terminated(
            data: SimData, goal: Array, obstacles: Array, settled: Array
        ) -> tuple[Array, Array, Array, Array]:
            pos = data.states.pos[:, 0, :]
            out_of_bounds = jp.any((pos[:, :2] < lower) | (pos[:, :2] > upper), axis=-1)
            out_of_bounds = out_of_bounds | (pos[:, 2] < floor) | (pos[:, 2] > ceiling)
            hit = jp.any(clearance(pos, obstacles, obstacle_params) < 0.0, axis=-1)
            at_goal = jp.linalg.norm(pos - goal, axis=-1) < goal_radius
            at_rest = jp.linalg.norm(data.states.vel[:, 0, :], axis=-1) < rest_speed
            # Leaving the goal or picking up speed drops the count, so only an unbroken hold counts
            settled = jp.where(at_goal & at_rest, settled + 1, 0)
            success = settled >= settle_steps
            return out_of_bounds | hit | success, success, hit, settled

        def _reset(
            env: VisionObstacleEnv, *, seed: int | None = None, options: dict | None = None
        ) -> tuple[VisionObstacleEnv, tuple[dict[str, Array], dict]]:
            data = env.data
            if seed is not None:
                rng_key = jax.device_put(jax.random.key(seed), jax_device)
                data = data.replace(core=data.core.replace(rng_key=rng_key))
            keys = jax.random.split(data.core.rng_key, 6)
            rng_key, domain_key, imu_key, goal_key, cam_key, obstacle_key = keys
            data = data.replace(core=data.core.replace(rng_key=rng_key))
            domain = dr.sample(domain_key, n_envs, ranges)
            goal = jax.random.uniform(goal_key, (n_envs, 3), minval=goal_low, maxval=goal_high)
            data = sim_reset(data, default_data, None)
            start = data.states.pos[:, 0, :]
            obstacles = sample_obstacles(obstacle_key, start, goal, obstacle_params)
            frame = _frame(data, obstacles, domain, cam_key)
            gyro, accel = _imu(data, domain.imu_bias, imu_key)
            env = env.replace(
                data=data,
                domain=domain,
                goal_pos=goal,
                obstacles=obstacles,
                settled=jp.zeros_like(env.settled),
                _marked_for_reset=jp.zeros_like(env._marked_for_reset),
            )
            info = {
                "success": jp.zeros((n_envs,), dtype=bool),
                "crashed_obstacle": jp.zeros((n_envs,), dtype=bool),
            }
            obs = _obs(frame, gyro, accel, goal)
            return env, (obs, info)

        def _step(
            env: VisionObstacleEnv, action: Array
        ) -> tuple[VisionObstacleEnv, tuple[dict[str, Array], Array, Array, Array, dict]]:
            data = env.data
            keys = jax.random.split(data.core.rng_key, 8)
            rng_key, gust_key, domain_key, imu_key, drift_key, goal_key, cam_key = keys[:7]
            obstacle_key = keys[7]
            data = data.replace(core=data.core.replace(rng_key=rng_key))
            # 1. apply the action and the disturbance force acting over this step
            data = _apply_action(data, action)
            data = dr.disturb(data, env.domain.wind, gust_key, ranges)
            # 2. step the sim
            data = sim_step(data, n_substeps)
            # 3. terminate on the pre-reset state
            terminated, success, hit, settled = _terminated(
                data, env.goal_pos, env.obstacles, env.settled
            )
            truncated = data.core.steps[..., 0] / data.core.freq >= max_episode_time
            done = terminated | truncated
            # 4. reward from the pre-reset state. Rendering it as well would double the cost of a
            # step, and nothing consumes an observation from before the reset.
            reward = jp.zeros_like(done, dtype=jp.float32)
            # The state the step ended in, which a reset below replaces in the worlds that are done
            states = data.states
            final = {
                "pos": states.pos[:, 0, :],
                "quat": states.quat[:, 0, :],
                "vel": states.vel[:, 0, :],
                "ang_vel": states.ang_vel[:, 0, :],
                "goal": env.goal_pos,
                "time": data.core.steps[:, 0] / data.core.freq,
            }
            drifted = dr.drift_imu(env.domain.imu_bias, drift_key, ranges)
            final_domain = env.domain._replace(imu_bias=drifted)
            # 5. autoreset done worlds in the same step, redrawing their goal, domain and obstacles
            domain = dr.replace_done(final_domain, dr.sample(domain_key, n_envs, ranges), done)
            new_goal = jax.random.uniform(goal_key, (n_envs, 3), minval=goal_low, maxval=goal_high)
            goal = jp.where(done[:, None], new_goal, env.goal_pos)
            data = sim_reset(data, default_data, done)
            # The new layout keeps clear of the new start and goal of the worlds that reset
            start = data.states.pos[:, 0, :]
            new_obstacles = sample_obstacles(obstacle_key, start, goal, obstacle_params)
            obstacles = jp.where(done[:, None, None], new_obstacles, env.obstacles)
            frame = _frame(data, obstacles, domain, cam_key)
            gyro, accel = _imu(data, domain.imu_bias, imu_key)
            env = env.replace(
                data=data,
                domain=domain,
                goal_pos=goal,
                obstacles=obstacles,
                settled=jp.where(done, 0, settled),
                steps=data.core.steps // n_substeps,
                _marked_for_reset=jp.zeros_like(done),
            )
            ep_steps = (data.core.steps[:, 0] // n_substeps).astype(jp.int32)
            obs = _obs(frame, gyro, accel, goal)
            info = {
                "success": success,
                "crashed_obstacle": hit,
                "episode_steps": ep_steps,
                "final": final,
            }
            return env, (obs, reward, terminated, truncated, info)

        return cls(
            sim=sim,
            draw_scene=_draw_scene,
            num_envs=n_envs,
            max_episode_time=max_episode_time,
            control=control,
            dynamics=sim.dynamics,
            device="gpu",
            drone=cls.DRONE,
            freq=cls.FREQ,
            single_action_space=single_action_space,
            action_space=action_space,
            single_observation_space=single_observation_space,
            observation_space=observation_space,
            n_substeps=n_substeps,
            autoreset_mode=AutoresetMode.SAME_STEP,
            goal_pos=jp.zeros((n_envs, 3), device=jax_device),
            obstacle_params=obstacle_params,
            obstacles=jp.zeros((n_envs, n_obstacles, 2), device=jax_device),
            domain=dr.sample(jax.random.key(0), n_envs, ranges),
            data=sim.data,
            steps=jp.zeros((n_envs, 1), dtype=jp.int32, device=jax_device),
            settled=jp.zeros((n_envs,), dtype=jp.int32, device=jax_device),
            _marked_for_reset=jp.zeros((n_envs,), dtype=jp.bool_, device=jax_device),
            reset=jax.jit(_reset),
            step=jax.jit(_step),
        )


def build_render_fn(
    sim: Sim,
    resolution: tuple[int, int],
    slices: tuple[tuple[int, int], ...],
    background: tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> Callable[[SimData, Array], Array]:
    """Build the renderer of the onboard camera that draws the poles into the scene.

    It renders like crazyflow's `build_render_splat_fn` for the single drone, with the pole
    gaussians of `sim.data.plugins[POLES_KEY]` appended to the scene and gaussian block k moved
    onto obstacle k of each world.

    Args:
        sim: Simulation with the scene and the pole gaussians attached.
        resolution: Render resolution as (width, height).
        slices: Index range of every pole's gaussians, counted from the first scene gaussian.
        background: RGB background color in [0, 1].

    Returns:
        A jitted function of the simulation data and the obstacle positions (n, m, 2) that returns
        RGB images in [0, 1] of shape (n, height, width, 3).
    """
    camera = mujoco.mj_name2id(sim.mj_model, mujoco.mjtObj.mjOBJ_CAMERA, "fpv_cam:0")
    if camera < 0:
        raise ValueError("Camera 'fpv_cam:0' not found in the model")
    f, c = camera_intrinsics(sim.mj_model, camera, resolution)
    mjx_data, mjx_model = sim.mjx_data, sim.mjx_model
    shape = (resolution[1], resolution[0])

    def render(data: SimData, obstacles: Array) -> Array:
        _, synced = sync_sim2mjx(data, mjx_data, mjx_model)  # The camera poses of the drone states
        views = viewmats(synced.cam_xpos[:, camera], synced.cam_xmat[:, camera])
        scene, poles = data.plugins[SPLATS_KEY].params, data.plugins[POLES_KEY]
        params = tuple(jp.concatenate([s, p]) for s, p in zip(scene, poles))

        def one(view: Array, transforms: Array) -> Array:
            moved = {"gaussian_transforms": transforms, "gaussian_slices": slices} if slices else {}
            image, _ = splax.render(
                *params,
                viewmat=view,
                background=jp.asarray(background, params[0].dtype),
                img_shape=shape,
                f=f,
                c=c,
                **moved,
            )
            return image

        images = jax.vmap(one)(views, placements(obstacles))
        return jp.minimum(images, 1.0)  # Harmonics colors have no upper bound

    return jax.jit(render)
