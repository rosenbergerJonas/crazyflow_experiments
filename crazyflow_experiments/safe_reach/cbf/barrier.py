"""Barrier function of the cylindrical obstacles.

The barrier treats every obstacle as an infinitely tall cylinder and measures the horizontal distance
d between the drone's center and the obstacle axis. With the safe distance

    r_safe = obstacle radius + drone radius + margin,

the barrier of an obstacle is h = d - r_safe, positive in the safe set and zero on its boundary. Its
time derivative is the speed away from the obstacle axis, h_dot = n^T v, with the unit normal n
pointing from the axis to the drone.
"""

from __future__ import annotations

from typing import NamedTuple

import jax.numpy as jp
from jax import Array

EPS = 1e-9  # Keeps the normal finite when the drone sits exactly on an obstacle axis


class Barrier(NamedTuple):
    """Barrier of every obstacle in every world, each field of shape (n, m) or (n, m, 2)."""

    h: Array
    """Barrier value d - r_safe in m, positive in the safe set."""
    h_dot: Array
    """Time derivative of h, the horizontal speed away from the obstacle axis in m/s."""
    normal: Array
    """Unit vector from the obstacle axis to the drone in the horizontal plane."""
    distance: Array
    """Horizontal distance between the drone's center and the obstacle axis in m."""


def obstacle_barrier(pos_xy: Array, vel_xy: Array, obstacles: Array, r_safe: float) -> Barrier:
    """Evaluate the barrier of every obstacle.

    Args:
        pos_xy: Horizontal drone positions, shape (n, 2).
        vel_xy: Horizontal drone velocities, shape (n, 2).
        obstacles: Horizontal positions of the obstacle axes, shape (n, m, 2).
        r_safe: Safe distance between drone center and obstacle axis in m.

    Returns:
        The barrier of every obstacle.
    """
    offset = pos_xy[:, None, :] - obstacles
    distance = jp.sqrt(jp.sum(offset**2, axis=-1) + EPS)
    normal = offset / distance[..., None]
    h_dot = jp.sum(normal * vel_xy[:, None, :], axis=-1)
    return Barrier(h=distance - r_safe, h_dot=h_dot, normal=normal, distance=distance)
