"""Model of the attitude-commanded drone that the barrier constraints act through.

The filter works in accelerations and reads them from the identified `so_rpy` dynamics of the
drone. That model drives the translation with the collective thrust T along the drone's up axis,

    a = c R e_z - g e_z,    c = k_thrust T + k_drift,

and every attitude angle with a fitted second-order system

    theta_ddot = k1 theta + k2 theta_dot + k3 theta_cmd,

so a held command settles at theta = gain theta_cmd with gain = -k3 / k1. The acceleration a command
aims for is the one at its settled roll and pitch, with the current yaw, since the yaw command is not
tracked exactly.

The settled attitude is only reached with a lag. With omega^2 = -k1 and 2 zeta omega = -k2, the step
response of the second-order system trails the command by 2 zeta / omega = k2 / k1 on average, the
area between the command and the response. A first-order lag a_dot = (a_cmd - a) / tau has the same
area for tau = 2 zeta / omega, which is the time constant of the third-order constraints.

The model is read from the `so_rpy` parameters of the drone whatever dynamics the simulator
integrates, so a simulation with other dynamics tests the filter under a model mismatch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jp
import numpy as np
from crazyflow.control import Control
from crazyflow.dynamics import load_params
from crazyflow.dynamics.utils import rotation
from crazyflow.sim import Dynamics
from scipy.spatial.transform import Rotation as R

from crazyflow_experiments.core.envs.drone_env import create_action_space

if TYPE_CHECKING:
    import flax.struct as struct
    from jax import Array

MIN_UPWARD = 1e-6  # m/s^2, smallest vertical thrust component an acceleration is converted with
RPY_COEFS = ("rpy_coef", "rpy_rates_coef", "cmd_rpy_coef")  # k1, k2, k3 of every attitude axis


@dataclass(frozen=True)
class DroneModel:
    """Parameters of the acceleration model and the command limits of the action space.

    The model is hashable, so its values are compiled into the functions that use it.
    """

    gravity: float
    """Gravitational acceleration in m/s^2."""
    k_thrust: float
    """Specific thrust per collective thrust command in 1/kg."""
    k_drift: float
    """Specific thrust at zero thrust command in m/s^2."""
    gain: tuple[float, float]
    """Settled roll and pitch per roll and pitch command."""
    lag_tau: float
    """Time constant in s of the first-order lag of the horizontal acceleration, 2 zeta / omega."""
    thrust_min: float
    """Smallest collective thrust command in N."""
    thrust_max: float
    """Largest collective thrust command in N."""
    angle_cmd_max: tuple[float, float]
    """Largest roll and pitch command in rad, symmetric around zero."""

    @property
    def c_min(self) -> float:
        """Smallest specific thrust in m/s^2."""
        return self.k_thrust * self.thrust_min + self.k_drift

    @property
    def c_max(self) -> float:
        """Largest specific thrust in m/s^2."""
        return self.k_thrust * self.thrust_max + self.k_drift

    @property
    def thrust_hover(self) -> float:
        """Collective thrust command in N that holds the altitude without tilt."""
        return (self.gravity - self.k_drift) / self.k_thrust

    @property
    def angle_max(self) -> tuple[float, float]:
        """Largest settled roll and pitch in rad, reached with the largest commands."""
        return tuple(g * m for g, m in zip(self.gain, self.angle_cmd_max))


def drone_model(drone: str) -> DroneModel:
    """Read the acceleration model of a drone from its `so_rpy` parameters.

    Args:
        drone: Drone model, e.g. `cf21B_500`.

    Returns:
        The model with the command limits of the attitude action space.
    """
    params = load_params(Dynamics.so_rpy, drone)
    mass = float(params["mass"])
    k1, k2, k3 = (np.asarray(params[k], dtype=float)[:2] for k in RPY_COEFS)
    space = create_action_space(Control.attitude, drone)  # [roll, pitch, yaw, thrust]
    low, high = np.asarray(space.low, dtype=float), np.asarray(space.high, dtype=float)
    return DroneModel(
        gravity=float(-np.asarray(params["gravity_vec"])[2]),
        k_thrust=float(params["cmd_f_coef"]) / mass,
        k_drift=float(params["acc_coef"]) / mass,
        gain=tuple(float(g) for g in -k3 / k1),
        lag_tau=float(np.max(k2 / k1)),  # The slower of roll and pitch
        thrust_min=float(low[3]),
        thrust_max=float(high[3]),
        angle_cmd_max=tuple(float(m) for m in np.minimum(-low[:2], high[:2])),
    )


class DroneState(NamedTuple):
    """State of the drone in every world, each field of shape (n, 3) or (n, 4)."""

    pos: Array
    vel: Array
    quat: Array
    """Orientation as quaternion, scalar last."""
    ang_vel: Array
    """Angular velocity in the body frame in rad/s."""


def drone_state(env: struct.PyTreeNode) -> DroneState:
    """Current state of the single drone of every world of a crazyflow environment."""
    s = env.unwrapped.data.states
    return DroneState(pos=s.pos[:, 0], vel=s.vel[:, 0], quat=s.quat[:, 0], ang_vel=s.ang_vel[:, 0])


@dataclass(frozen=True)
class AttitudeModel:
    """Second-order attitude dynamics of the `so_rpy` model and how the simulator integrates them.

    Every axis follows theta_ddot = k1 theta + k2 theta_dot + k3 theta_cmd, integrated with explicit
    Euler at the simulation frequency while the command is held over one control step.
    """

    k: tuple[tuple[float, float, float], ...]
    """(k1, k2, k3) of roll, pitch and yaw."""
    dt: float
    """Simulation step in s."""
    n_substeps: int
    """Simulation steps per control step."""


def attitude_model(drone: str, sim_freq: int, freq: int) -> AttitudeModel:
    """Read the attitude dynamics of a drone from its `so_rpy` parameters.

    Args:
        drone: Drone model, e.g. `cf21B_500`.
        sim_freq: Simulation frequency in Hz.
        freq: Control frequency in Hz, a divisor of `sim_freq`.
    """
    params = load_params(Dynamics.so_rpy, drone)
    k = np.stack([np.asarray(params[name], dtype=float) for name in RPY_COEFS], axis=-1)
    return AttitudeModel(tuple(tuple(float(v) for v in axis) for axis in k), 1.0 / sim_freq,
                         sim_freq // freq)  # fmt: skip


def predicted_acc(
    action: Array, state: DroneState, model: DroneModel, attitude: AttitudeModel, horizon: int
) -> Array:
    """Mean acceleration over the `horizon`-th control step if the command is held from now on.

    The attitude starts from the current Euler angles and rates and follows the second-order
    dynamics towards the command, integrated like in the simulator. The thrust acts at once.
    `horizon` 1 is the acceleration of the coming step, a large horizon approaches the acceleration
    the command settles at.

    Args:
        action: Commands [roll, pitch, yaw, thrust] in rad and N, shape (n, 4).
        state: Drone state the command is given in.
        model: The drone model.
        attitude: The attitude dynamics.
        horizon: Control steps ahead, at least 1.

    Returns:
        Acceleration [a_x, a_y, a_z] in m/s^2, shape (n, 3).
    """
    angle_cmd_max = jp.array([*model.angle_cmd_max, np.pi / 2])
    command = jp.clip(action[:, :3], -angle_cmd_max, angle_cmd_max)
    c = specific_thrust(action, model)[:, None]
    k = jp.array(attitude.k)  # Rows roll, pitch, yaw
    gravity = jp.array([0.0, 0.0, model.gravity])
    first = (horizon - 1) * attitude.n_substeps  # First simulation step of the horizon-th step

    def substep(i: int, carry: tuple) -> tuple:
        angle, rate, acc = carry
        a = c * up_axis(angle[:, 0], angle[:, 1], angle[:, 2]) - gravity
        acc = acc + jp.where(i >= first, a / attitude.n_substeps, 0.0)
        angle_acc = k[:, 0] * angle + k[:, 1] * rate + k[:, 2] * command
        return angle + rate * attitude.dt, rate + angle_acc * attitude.dt, acc

    angle = R.from_quat(state.quat).as_euler("xyz")
    rate = rotation.ang_vel2rpy_rates(state.quat, state.ang_vel)
    start = (angle, rate, jp.zeros_like(angle))
    _, _, acc = jax.lax.fori_loop(0, horizon * attitude.n_substeps, substep, start)
    return acc


def up_axis(roll: Array, pitch: Array, yaw: Array) -> Array:
    """Up axis R e_z of the drone in the world frame, for crazyflow's extrinsic xyz Euler angles."""
    sr, cr = jp.sin(roll), jp.cos(roll)
    sp, cp = jp.sin(pitch), jp.cos(pitch)
    sy, cy = jp.sin(yaw), jp.cos(yaw)
    return jp.stack([cy * sp * cr + sy * sr, sy * sp * cr - cy * sr, cp * cr], axis=-1)


def yaw_of(quat: Array) -> Array:
    """Yaw angle of an orientation in rad."""
    return R.from_quat(quat).as_euler("xyz")[..., 2]


def specific_thrust(action: Array, model: DroneModel) -> Array:
    """Specific thrust c in m/s^2 of the clipped thrust command."""
    thrust = jp.clip(action[..., 3], model.thrust_min, model.thrust_max)
    return model.k_thrust * thrust + model.k_drift


def command_to_acc(action: Array, yaw: Array, model: DroneModel) -> Array:
    """Acceleration in the world frame a command settles at.

    The commands are clipped to the action space like in the environment, and roll and pitch are
    the settled angles, gain times the command.

    Args:
        action: Commands [roll, pitch, yaw, thrust] in rad and N, shape (..., 4).
        yaw: Current yaw of the drone in rad, shape (...).
        model: The drone model.

    Returns:
        Acceleration [a_x, a_y, a_z] in m/s^2, shape (..., 3).
    """
    angle_cmd_max = jp.array(model.angle_cmd_max)
    angle = jp.array(model.gain) * jp.clip(action[..., :2], -angle_cmd_max, angle_cmd_max)
    axis = up_axis(angle[..., 0], angle[..., 1], yaw)
    return specific_thrust(action, model)[..., None] * axis - jp.array([0.0, 0.0, model.gravity])


def current_acc(action: Array, quat: Array, model: DroneModel) -> Array:
    """Acceleration in the world frame at the current attitude with the commanded thrust.

    The thrust acts without lag, so only the attitude lags behind the command.

    Args:
        action: Commands [roll, pitch, yaw, thrust] in rad and N, shape (n, 4).
        quat: Current orientation, shape (n, 4).
        model: The drone model.

    Returns:
        Acceleration [a_x, a_y, a_z] in m/s^2, shape (n, 3).
    """
    axis = R.from_quat(quat).as_matrix()[..., :, 2]
    return specific_thrust(action, model)[..., None] * axis - jp.array([0.0, 0.0, model.gravity])


def acc_to_command(acc: Array, yaw: Array, yaw_cmd: Array, model: DroneModel) -> Array:
    """Command whose settled attitude gives an acceleration, the inverse of `command_to_acc`.

    The thrust vector f = a + g e_z = c R e_z gives the specific thrust c = |f| and the up axis
    f / c. Turned back by the yaw, the up axis is w = [sin(pitch) cos(roll), -sin(roll),
    cos(pitch) cos(roll)], so roll = arcsin(-w_y) and pitch = atan2(w_x, w_z), and the commands are
    the angles divided by their gains. Accelerations the drone cannot produce are adapted in order:

    1. The thrust points upward: f_z is raised to a small positive value, f_xy is kept.
    2. Too much thrust, |f| > c_max: the horizontal part is kept, up to c_max, and the vertical part
       is reduced, so the drone sinks rather than losing horizontal acceleration.
    3. Too little thrust, |f| < c_min: f is scaled up in its direction.
    4. Roll and pitch are clipped to the settled angles of the largest commands. This changes the
       direction of the thrust only for tilts close to 90 deg.

    Args:
        acc: Acceleration [a_x, a_y, a_z] in the world frame in m/s^2, shape (..., 3).
        yaw: Current yaw of the drone in rad, shape (...).
        yaw_cmd: Yaw command passed through unchanged, shape (...).
        model: The drone model.

    Returns:
        Commands [roll, pitch, yaw, thrust] in rad and N, shape (..., 4).
    """
    f_xy = acc[..., :2]
    f_z = jp.maximum(acc[..., 2] + model.gravity, MIN_UPWARD)
    norm_xy = jp.linalg.norm(f_xy, axis=-1)
    too_strong = jp.sqrt(norm_xy**2 + f_z**2) > model.c_max
    capped_xy = jp.minimum(norm_xy, model.c_max)
    scale_xy = jp.where(norm_xy > 0, capped_xy / jp.maximum(norm_xy, 1e-12), 1.0)
    f_xy = jp.where(too_strong[..., None], f_xy * scale_xy[..., None], f_xy)
    rest_z = jp.sqrt(jp.maximum(model.c_max**2 - capped_xy**2, 0.0))
    f_z = jp.where(too_strong, jp.maximum(rest_z, MIN_UPWARD), f_z)
    f = jp.concatenate([f_xy, f_z[..., None]], axis=-1)
    c = jp.linalg.norm(f, axis=-1)
    f = f * jp.maximum(model.c_min / c, 1.0)[..., None]
    c = jp.clip(c, model.c_min, model.c_max)

    up = f / jp.linalg.norm(f, axis=-1, keepdims=True)
    sy, cy = jp.sin(yaw), jp.cos(yaw)
    w_x = cy * up[..., 0] + sy * up[..., 1]
    w_y = -sy * up[..., 0] + cy * up[..., 1]
    roll_max, pitch_max = model.angle_max
    roll = jp.clip(jp.arcsin(jp.clip(-w_y, -1.0, 1.0)), -roll_max, roll_max)
    pitch = jp.clip(jp.arctan2(w_x, up[..., 2]), -pitch_max, pitch_max)
    thrust = jp.clip((c - model.k_drift) / model.k_thrust, model.thrust_min, model.thrust_max)
    gain_roll, gain_pitch = model.gain
    return jp.stack([roll / gain_roll, pitch / gain_pitch, yaw_cmd, thrust], axis=-1)
