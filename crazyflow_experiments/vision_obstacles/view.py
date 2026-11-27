"""Fly the analytic expert among the poles in the splat viewer and show the onboard camera.

The expert of `vision/expert.py` flies straight to the goal and knows nothing of the poles, so it
crashes into those in its way, which ends the episode. The viewer runs in the browser; the log
prints how every episode ended. Environment step and expert are jitted, the loop around them runs
in real time on the host, since the viewer needs every step's poses and camera frame there.

Run with
    pixi run -e vision python crazyflow_experiments/vision_obstacles/view.py [--n_obstacles 4]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"
os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"

import logging
import time

import fire
import jax
import jax.numpy as jp
import numpy as np
from crazyflow.sim.splat import SPLATS_KEY, SplatViewer

from crazyflow_experiments.control.loop import sleep_until_next_cycle
from crazyflow_experiments.vision.expert import build_expert, smooth_actions
from crazyflow_experiments.vision.scenes import splat
from crazyflow_experiments.vision.viewer import add_drone, gray2rgb, update_drone_pose
from crazyflow_experiments.vision_obstacles.env import VisionObstacleEnv
from crazyflow_experiments.vision_obstacles.obstacles import ObstacleParams, pole_gaussians

logger = logging.getLogger(__name__)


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
) -> None:
    """Fly the expert to the environment's goals among the poles in the splat viewer.

    Args:
        scene: Scene the splat belongs to.
        variant: Splat of the scene.
        control: Control interface, attitude or state.
        steps: Control steps to fly.
        n_obstacles: Poles per world.
        yaw_fade: Distance in m over which the expert eases off its turn near the goal.
        brake_gain: Expert approach speed per m of distance left.
        step_scale: Fraction of the full position setpoint offset the expert commands.
        speed: Largest approach speed in m/s the expert asks for.
    """
    params = ObstacleParams(n_obstacles=n_obstacles)
    env = VisionObstacleEnv.create(
        scene=splat(scene, variant), control=control, obstacle_params=params
    )
    env, (obs, _) = env.reset(env)
    expert = build_expert(control, yaw_fade, brake_gain, step_scale, speed)
    command = jax.jit(
        lambda data, goal, previous, fresh: smooth_actions(expert(data, goal), previous, fresh)
    )

    viewer = SplatViewer(env.sim)
    server = viewer.viewer.server
    handles = add_drone(server.scene)
    pole = pole_gaussians(params, env.data.plugins[SPLATS_KEY].sh_colors.shape[1])
    for k in range(n_obstacles):
        viewer.viewer.add_splats(f"pole:{k}", *pole)
    marker = server.scene.add_icosphere("goal", radius=0.1, color=(255, 60, 60), opacity=0.4)
    panel = server.gui.add_image(gray2rgb(obs["frame"][0, 0]), label="Camera")

    def place_poles() -> None:
        """Move the viewer's poles onto the layout of the shown world."""
        for k, (x, y) in enumerate(np.asarray(env.obstacles[0])):
            viewer.viewer.update_pose(f"pole:{k}", np.array([x, y, 0.0]), np.array([1.0, 0, 0, 0]))

    place_poles()
    logger.info(f"flying the {control} expert among {n_obstacles} poles in {scene}")
    previous = jp.zeros((1, env.single_action_space.shape[0]))
    fresh = jp.ones((1,), bool)  # The reset teleported the drone, so its first command is a jump
    for _ in range(steps):
        cycle = time.perf_counter()
        action = command(env.data, env.goal_pos, previous, fresh)
        env, (obs, _, terminated, truncated, info) = env.step(env, action)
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
        update_drone_pose(handles, env.data)
        marker.position = tuple(np.asarray(env.goal_pos[0]))
        panel.image = gray2rgb(obs["frame"][0, 0])
        sleep_until_next_cycle(cycle, env.freq)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    fire.Fire(view)
