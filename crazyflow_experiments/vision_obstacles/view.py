"""Fly the expert or a trained vision policy among the poles in the splat viewer.

By default the analytic expert of `vision/expert.py` flies, which goes straight to the goal and
knows nothing of the poles, so it crashes into those in its way. With `--policy <run>` the trained
policy of `vision/` flies instead, from the camera frames the environment renders with the poles,
a policy that never saw a pole in training. The expert and that policy fly with the randomization
`vision/train.py` trains with. With `--state_run <run>` the best checkpoint of a state policy of
`rl/` flies, from the simulator state, with the randomization of its run; it never saw a pole
either, `--n_obstacles 0` shows its training task. With `--vision_run <run>` the final checkpoint
of a vision policy of `rl/` flies in the environment it was trained in, built from its
configuration with only the number of poles changed, so it sees exactly its training inputs; the
scene is the run's. The viewer runs in the browser and shows the onboard camera next to the scene;
the log prints how every episode ended. Environment step, expert and policy are jitted, the loop
around them runs in real time on the host, since the viewer needs every step's poses and camera
frame there.

With `--video <name>`, every step also fetches the image of the first browser tab that opens the
viewer, from the camera that tab looks through, pastes the onboard camera frame half as high as the
video into its top right corner and writes the frames to `results/vision_obstacles/<name>.mp4` at
the control frequency. Fetching a frame waits for the browser, so the flight runs slower than real
time while the video plays at the right speed.

Run with
    pixi run -e vision python crazyflow_experiments/vision_obstacles/view.py [--n_obstacles 4]
        [--policy <run> | --state_run <run> | --vision_run <run>] [--seed <seed>] [--mujoco]
        [--video <name>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import functools
import logging
import time

import fire
import imageio
import jax
import jax.numpy as jp
import numpy as np
from crazyflow.sim.splat import SPLATS_KEY, SplatViewer
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.control.loop import sleep_until_next_cycle
from crazyflow_experiments.utils.paths import RESULTS_DIR
from crazyflow_experiments.vision import train as vision_train
from crazyflow_experiments.vision.controller import ReachController, checkpoint
from crazyflow_experiments.vision.expert import build_expert, smooth_actions
from crazyflow_experiments.vision.scenes import splat
from crazyflow_experiments.vision.viewer import add_drone, gray2rgb, update_drone_pose
from crazyflow_experiments.vision_obstacles.env import VisionObstacleEnv
from crazyflow_experiments.vision_obstacles.obstacles import ObstacleParams, pole_gaussians
from crazyflow_experiments.vision_obstacles.rl.envs import make_env
from crazyflow_experiments.vision_obstacles.rl.policy import load_policy, make_expert

logger = logging.getLogger(__name__)

SCENE_LOAD_TIME = 5.0  # s a freshly connected browser tab gets to load the scene before recording
INSET_MARGIN = 16  # Pixels between the camera inset and the top and right edge of the video


# The expert defaults are the ones the vision policies are trained against, see vision/train.py
def view(
    scene: str = "lab",
    variant: str = "lab_30k",
    control: str = "attitude",
    steps: int = 3000,
    n_obstacles: int = 4,
    yaw_fade: float = 0.2,
    brake_gain: float = 0.2,
    step_scale: float = 0.6,
    speed: float = 0.35,
    policy: str | None = None,
    state_run: int | str | None = None,
    vision_run: int | str | None = None,
    seed: int = 0,
    mujoco: bool = False,
    video: str | None = None,
) -> None:
    """Fly the expert or a trained policy to the environment's goals among the poles.

    Args:
        scene: Scene the splat belongs to.
        variant: Splat of the scene.
        control: Control interface of the expert, attitude or state. A policy flies the
            interface it was trained for.
        steps: Control steps to fly.
        n_obstacles: Poles per world.
        yaw_fade: Distance in m over which the expert eases off its turn near the goal.
        brake_gain: Expert approach speed per m of distance left.
        step_scale: Fraction of the full position setpoint offset the expert commands.
        speed: Largest approach speed in m/s the expert asks for.
        policy: Run name of a trained vision policy to fly instead of the expert, e.g.
            `attitude_250` for `saves/vision/reach_policy_attitude_250.msgpack`.
        state_run: Number or ID of a state run of `rl/` to fly instead of the expert, e.g. 1.
        vision_run: Number or ID of a vision run of `rl/` to fly instead of the expert, e.g. 2.
        seed: Training seed of the state or vision run.
        mujoco: Also show the MuJoCo viewer with the collision cylinders, for debugging.
        video: Name of the video recorded from the browser tab, None to not record.
    """
    flown = [p for p in (policy, state_run, vision_run) if p is not None]
    assert len(flown) <= 1, "fly at most one of a vision/, a state or a vision run's policy"
    controller = None if policy is None else ReachController(checkpoint(policy))
    control = control if controller is None else controller.mode
    state_policy, act = None, None
    randomization = {}  # The bare environment's defaults randomize, as vision/train.py trains
    if state_run is not None:
        # Trained on the task of view's defaults, so the bare environment matches once it gets the
        # run's randomization; the command latency is not modelled, the runs train without it
        config, state_policy = make_expert(state_run, seed)
        ranges, noise, *_ = vision_train.build_randomization(config.randomization.args())
        randomization = {"ranges": ranges, "noise": noise}
        control = "attitude"
        policy = f"state run {state_run} s{seed}"
    params = ObstacleParams(n_obstacles=n_obstacles)
    if vision_run is None:
        env = VisionObstacleEnv.create(
            scene=splat(scene, variant),
            control=control,
            obstacle_params=params,
            max_episode_time=10.0,  # The episode length of vision/train.py
            **randomization,
        )
    else:
        config, agent, _ = load_policy(
            vision_run, seed, actor="vision", overrides={"env.n_obstacles": n_obstacles}
        )
        env = make_env(config, 1)
        act = jax.jit(functools.partial(agent.mean_action, agent.actor_states.params))
        control = "attitude"
        policy = f"vision run {vision_run} s{seed}"
        scene = config.env.scene  # For the log, the run flies in its own scene

    def camera(obs: dict) -> np.ndarray:
        """The newest camera frame of the shown world, in [0, 1]."""
        if vision_run is None:
            return np.asarray(obs["frame"][0, 0])
        return np.asarray(obs["actor"]["frames"][0, 0]) / 255.0  # The stack holds newest first

    env, (obs, _) = env.reset(env)
    world = env.unwrapped  # The obstacle environment below the task wrappers of a vision run
    # Uncompiled, the task wrappers of a vision run take 26 ms per step, more than a control cycle
    step = jax.jit(lambda env, action: env.step(env, action))
    expert = build_expert(control, yaw_fade, brake_gain, step_scale, speed)
    command = jax.jit(
        lambda data, goal, previous, fresh: smooth_actions(expert(data, goal), previous, fresh)
    )
    if controller is not None:
        controller.reset(np.asarray(obs["frame"][0, 0]))

    viewer = SplatViewer(world.sim)
    server = viewer.viewer.server
    handles = add_drone(server.scene)
    pole = pole_gaussians(params, world.data.plugins[SPLATS_KEY].sh_colors.shape[1])
    for k in range(n_obstacles):
        viewer.viewer.add_splats(f"pole:{k}", *pole)
    marker = server.scene.add_icosphere("goal", radius=0.1, color=(255, 60, 60), opacity=0.4)
    panel = server.gui.add_image(gray2rgb(camera(obs)), label="Camera")

    def place_poles() -> None:
        """Move the viewer's poles onto the layout of the shown world."""
        for k, (x, y) in enumerate(np.asarray(world.obstacles[0])):
            viewer.viewer.update_pose(f"pole:{k}", np.array([x, y, 0.0]), np.array([1.0, 0, 0, 0]))

    place_poles()
    writer, client = None, None
    if video is not None:
        logger.info("open the viewer in the browser, the recording starts when the tab connects")
        while not server.get_clients():
            time.sleep(0.1)
        client = next(iter(server.get_clients().values()))
        # A tab that just connected still loads the scene, and a capture before it is done fails
        time.sleep(SCENE_LOAD_TIME)
        # The tab's own size, so the browser renders without reshaping its canvas, in whole blocks
        # of 8 pixels for the encoder. The video keeps it if the tab is resized later.
        height = client.camera.image_height // 8 * 8
        width = client.camera.image_width // 8 * 8
        # Camera inset half as high as the video, and narrower than it in a portrait tab
        rows, cols = camera(obs).shape
        zoom = max(1, min(height // (2 * rows), (width - 2 * INSET_MARGIN) // cols))
        path = RESULTS_DIR / "vision_obstacles" / f"{video}.mp4"
        path.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(path, fps=world.freq, macro_block_size=8)
        logger.info(f"recording {width}x{height} to {path}")
    flyer = "the expert" if policy is None else f"policy {policy}"
    logger.info(f"flying {flyer} ({control}) among {n_obstacles} poles in {scene}")
    previous = jp.zeros((1, env.single_action_space.shape[0]))
    fresh = jp.ones((1,), bool)  # The reset teleported the drone, so its first command is a jump
    try:  # Closes the video on Ctrl+C as well, which an unclosed file would lose
        for _ in range(steps):
            cycle = time.perf_counter()
            if state_policy is not None:
                states = world.data.states
                state = {k: getattr(states, k)[:, 0, :] for k in ("pos", "quat", "vel", "ang_vel")}
                # The state task starts every episode with a zero last command
                last = jp.where(fresh[:, None], 0.0, previous)
                action = state_policy(state | {"goal": world.goal_pos}, last)
            elif act is not None:
                action = act(obs)
            elif controller is None:
                action = command(world.data, world.goal_pos, previous, fresh)
            else:
                rpy = R.from_quat(np.asarray(world.data.states.quat[0, 0])).as_euler("xyz")
                controller(
                    {
                        "frame": np.asarray(obs["frame"][0, 0]),
                        "ang_vel": np.asarray(obs["ang_vel"][0]),
                        "acc": np.asarray(obs["acc"][0]),
                        "goal": np.asarray(world.goal_pos[0]),
                        "rpy": rpy,
                    }
                )
                # The environment takes the policy's normalized action, the newest in its history
                action = jp.asarray(controller.actions[:1])
            env, (obs, _, terminated, truncated, info) = step(env, action)
            world = env.unwrapped
            previous, fresh = action, terminated | truncated
            if bool(fresh[0]):
                if bool(info["crashed_obstacle"][0]):
                    end = "crashed into a pole"
                elif bool(info["success"][0]):
                    end = "reached the goal"
                elif bool(terminated[0]):
                    end = "left the flyable space"
                else:
                    end = "timed out"
                logger.info(f"episode {end}")
                place_poles()  # The finished world reset with a new layout
                if controller is not None:
                    controller.reset(np.asarray(obs["frame"][0, 0]))
            update_drone_pose(handles, world.data)
            marker.position = tuple(np.asarray(world.goal_pos[0]))
            panel.image = gray2rgb(camera(obs))
            if mujoco:
                world.render()
            if writer is not None:
                image = np.array(client.get_render(height, width)[..., :3])
                inset = gray2rgb(camera(obs), zoom=zoom)
                rows, cols = inset.shape[:2]
                m = INSET_MARGIN
                image[m : m + rows, -m - cols : -m] = inset
                writer.append_data(image)
            sleep_until_next_cycle(cycle, world.freq)
    finally:
        if writer is not None:
            writer.close()
            logger.info(f"wrote {path}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fire.Fire(view)
