"""Upright cylindrical obstacles: their layout, the distance to them and their gaussians.

The obstacles are the cylinders of the safe reach environment (`core/envs/obstacle_reach_env.py`)
with their own size. Every world draws its own layout at the start of an episode, clear of the
start and the goal. The gaussians of one pole are built once in the pole frame, base at the origin,
and every pole of every world is the same block moved by a translation, so the renderer stores the
pole once and only a transform per pole and world.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jp
import numpy as np
import splax
from jax import Array

GREEN = (122 / 255, 181 / 255, 29 / 255)  # #7AB51D, the green of the lab chairs
WHITE = (1.0, 1.0, 1.0)


@dataclass(frozen=True)
class ObstacleParams:
    """Number, size, look and placement of the obstacles."""

    n_obstacles: int = 4
    """Number of randomly placed obstacles per world. 0 disables them."""
    obstacle_radius: float = 0.05
    """Radius of the obstacle cylinders in m."""
    obstacle_height: float = 2.5
    """Height of the obstacle cylinders above the floor in m. Above the ceiling of the flyable space
    the drone cannot pass over them."""
    drone_radius: float = 0.086
    """Radius of the sphere around the drone's center that must not touch an obstacle in m, the
    collision sphere of the cf21B_500."""
    field_min: tuple[float, float] = (-1.3, -1.0)
    """Lower corner of the box the obstacle axes are drawn from, xy in m."""
    field_max: tuple[float, float] = (1.8, 1.2)
    """Upper corner of the box the obstacle axes are drawn from, xy in m."""
    free_radius: float = 0.3
    """Horizontal distance in m that every obstacle surface keeps from the start and the goal."""
    candidates: int = 8
    """Places drawn per obstacle, of which it takes the first one clear of start and goal. With
    the default field about 11 % of a draw falls near start or goal, so an obstacle finds no clear
    place with a chance of 0.11^8, about 3e-8, and then keeps its first place."""
    colors: tuple[tuple[float, float, float], ...] = (GREEN, WHITE)
    """RGB colors in [0, 1] of the bands the poles are painted in, from the floor up. A single color
    paints them plain."""
    band: float = 0.1
    """Height of one color band in m."""
    spacing: float = 0.02
    """Distance between neighboring gaussian centers on the pole surface in m."""

    def __post_init__(self) -> None:
        """Check the parameters for consistency."""
        if self.n_obstacles < 0:
            raise ValueError(f"n_obstacles must not be negative, got {self.n_obstacles}")
        if self.candidates < 1:
            raise ValueError(f"candidates must be at least 1, got {self.candidates}")
        if any(lo > hi for lo, hi in zip(self.field_min, self.field_max)):
            raise ValueError(f"field_min {self.field_min} exceeds field_max {self.field_max}")
        if self.free_radius < self.drone_radius:
            raise ValueError(
                f"free_radius {self.free_radius} must keep the drone of radius "
                f"{self.drone_radius} m from touching an obstacle at the start"
            )


def cylinder_sdf(pos: Array, obstacles: Array, radius: float, height: float) -> Array:
    """Signed distance from points to upright cylinders standing on the floor.

    Exact for the capped cylinder from z = 0 to `height`: negative inside, and outside the distance
    to the nearest point of the mantle or of the top and bottom discs.

    Args:
        pos: Points, shape (n, 3).
        obstacles: Horizontal positions of the cylinder axes, shape (n, m, 2).
        radius: Cylinder radius in m.
        height: Cylinder height in m.

    Returns:
        The signed distance to each cylinder in m, shape (n, m).
    """
    radial = jp.linalg.norm(pos[:, None, :2] - obstacles, axis=-1) - radius
    axial = jp.broadcast_to(jp.abs(pos[:, None, 2] - height / 2) - height / 2, radial.shape)
    outside = jp.hypot(jp.maximum(radial, 0.0), jp.maximum(axial, 0.0))
    return outside + jp.minimum(jp.maximum(radial, axial), 0.0)


def clearance(pos: Array, obstacles: Array, params: ObstacleParams) -> Array:
    """Gap between the drone's collision sphere and every obstacle, negative when they touch.

    Args:
        pos: Drone positions, shape (n, 3).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        params: Obstacle parameters.

    Returns:
        The clearance to each obstacle in m, shape (n, m).
    """
    sdf = cylinder_sdf(pos, obstacles, params.obstacle_radius, params.obstacle_height)
    return sdf - params.drone_radius


def sample_obstacles(key: Array, start: Array, goal: Array, params: ObstacleParams) -> Array:
    """Draw the obstacle axes of every world clear of its start and its goal.

    Every obstacle draws `params.candidates` places in the field and takes the first one whose
    surface keeps `params.free_radius` from start and goal, or its first place if none does.
    Obstacles may overlap each other.

    Args:
        key: Random key.
        start: Start positions, shape (n, 3).
        goal: Goal positions, shape (n, 3).
        params: Obstacle parameters.

    Returns:
        The horizontal obstacle positions, shape (n, n_obstacles, 2).
    """
    shape = (start.shape[0], params.n_obstacles, params.candidates, 2)
    field_min, field_max = jp.asarray(params.field_min), jp.asarray(params.field_max)
    places = jax.random.uniform(key, shape, minval=field_min, maxval=field_max)
    keep = params.obstacle_radius + params.free_radius
    near_start = jp.linalg.norm(places - start[:, None, None, :2], axis=-1) <= keep
    near_goal = jp.linalg.norm(places - goal[:, None, None, :2], axis=-1) <= keep
    first = jp.argmax(~(near_start | near_goal), axis=-1)  # 0, the first place, if none is clear
    return jp.take_along_axis(places, first[..., None, None], axis=2)[:, :, 0]


def placements(obstacles: Array) -> Array:
    """Rigid transforms moving the pole gaussians onto the obstacle axes, shape (n, m, 4, 4)."""
    tf = jp.broadcast_to(jp.eye(4, dtype=obstacles.dtype), (*obstacles.shape[:-1], 4, 4))
    return tf.at[..., :2, 3].set(obstacles)


def pole_gaussians(params: ObstacleParams, sh_coeffs: int) -> tuple[Array, ...]:
    """Gaussians on the surface of one obstacle cylinder with its base at the origin.

    Gaussian centers cover the mantle at `params.spacing` around and along the axis and a disc
    closes the top. Every gaussian is an opaque sphere of standard deviation 0.7 spacing, so
    neighbors overlap into a closed surface. The bands cycle through `params.colors` from the floor
    up. Only the base color of the harmonics is set, so a pole looks the same from every side.

    Args:
        params: Obstacle parameters with the size and the look of the poles.
        sh_coeffs: Harmonics coefficients per color channel, those of the scene the poles are
            rendered in.

    Returns:
        Means, log scales, wxyz quaternions, harmonics and opacity logits in splax's order.
    """
    radius, height, spacing = params.obstacle_radius, params.obstacle_height, params.spacing
    n_around = max(3, int(np.ceil(2 * np.pi * radius / spacing)))
    n_up = int(np.ceil(height / spacing))
    angle, z = np.meshgrid(
        np.linspace(0, 2 * np.pi, n_around, endpoint=False), (np.arange(n_up) + 0.5) * height / n_up
    )
    mantle = np.stack([radius * np.cos(angle), radius * np.sin(angle), z], axis=-1).reshape(-1, 3)
    # Concentric rings at spacing around the center close the top
    rings = [np.zeros((1, 2))]
    for r in np.arange(spacing, radius, spacing):
        ring = np.linspace(0, 2 * np.pi, int(np.ceil(2 * np.pi * r / spacing)), endpoint=False)
        rings.append(np.stack([r * np.cos(ring), r * np.sin(ring)], axis=-1))
    disc = np.concatenate(rings)
    top = np.concatenate([disc, np.full((len(disc), 1), height)], axis=-1)
    means = np.concatenate([mantle, top]).astype(np.float32)

    n = len(means)
    palette = np.asarray(params.colors, np.float32)
    color = palette[(means[:, 2] // params.band).astype(int) % len(palette)]
    sh = np.zeros((n, sh_coeffs, 3), np.float32)
    sh[:, 0] = np.asarray(splax.io.rgb_to_sh(color))
    log_scales = np.full((n, 3), np.log(0.7 * spacing), np.float32)
    quats = np.tile(np.array([1.0, 0.0, 0.0, 0.0], np.float32), (n, 1))
    opacities = np.full((n,), 6.0, np.float32)  # Opaque, sigmoid(6) = 0.998
    return tuple(jp.asarray(x) for x in (means, log_scales, quats, sh, opacities))
