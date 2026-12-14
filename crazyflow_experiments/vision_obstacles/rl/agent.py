"""Agents of the RL runs: safe_reach's MLP agent for the state actor, a CNN agent for the frames.

Both have the interface of core's PPO agent (`core/agents/ppo_agent.py`), which safe_reach's PPO
(`safe_reach/ppo.py`) trains: `sample_action`, `get_action_logprob`, `mean_action`, `get_value`,
and the learned `actor_logstd` among the actor's parameters.

The vision agent is asymmetric. Its observation is a dict: the actor sees `obs["actor"]`, what the
drone measures in flight (frames, gyro, accelerometer, the goal in the world frame, the last
command), and the critic sees `obs["critic"]`, the 25 state values of the state actor, which only
training has. The actor is the network of the DAgger baseline
(`core/agents/vision_agent.py:VisionPolicyNet`, built from core's `ImageEncoder`) with a learned
log std. Its state head predicts the drone state from the same features, and that prediction's L1
loss is added to the actor's PPO loss (`logprob_and_aux`), as `vision/train.py` adds it to
imitation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable

import flax.struct as struct
import jax
import jax.numpy as jp
import optax
from flax import linen as nn
from flax.linen.initializers import orthogonal, zeros
from flax.training import train_state

from crazyflow_experiments.core.agents.ppo_agent import Agent, CriticNet
from crazyflow_experiments.core.agents.vision_agent import ImageEncoder
from crazyflow_experiments.core.envs.vision_reach_env import VisionReachEnv
from crazyflow_experiments.safe_reach.ppo import make_agent, num_updates
from crazyflow_experiments.vision_obstacles.rl.envs import STATE_DIM

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.vision_obstacles.rl.config import Config

STATE_TARGET = 18  # pos 3, rotation matrix 9, vel 3, ang_vel 3: the first values of the state obs


@dataclass(frozen=True)
class VisionConfig:
    """The vision actor's network and inputs."""

    features: tuple[int, ...]
    """Channels of the strided conv layers of the image encoder."""
    embed_size: int
    """Size of the image embedding."""
    hidden_size: int
    """Width of the layer that joins the embedding with IMU, goal and command."""
    stack: int
    """Frames per observation."""
    stride: int
    """Steps between the stacked frames."""
    state_weight: float
    """Weight of the state head's L1 loss, added to the actor's PPO loss."""


class VisionActor(nn.Module):
    """Gaussian policy on the frames, IMU, goal and last command, with a state head."""

    features: tuple[int, ...]
    embed_size: int
    hidden_size: int
    act_dim: int = 4
    min_logstd: float | None = None
    """Lower limit of the log standard deviation of the actions, None without limit."""

    @nn.compact
    def __call__(self, obs: dict[str, Array]) -> tuple[Array, Array, Array]:
        """Action mean in [-1, 1], log std and predicted state of an observation batch."""
        frames = obs["frames"].astype(jp.float32) / 255.0  # Stored as bytes in the rollout
        embedding = ImageEncoder(features=self.features, embed_size=self.embed_size)(frames)
        inputs = [embedding, obs["ang_vel"], obs["acc"], obs["goal"], obs["actions"]]
        x = jp.concatenate(inputs, axis=-1)
        x = nn.relu(nn.Dense(self.hidden_size, kernel_init=orthogonal(), bias_init=zeros)(x))
        state = nn.Dense(STATE_TARGET, kernel_init=orthogonal(0.01), bias_init=zeros)(x)
        mean = nn.tanh(nn.Dense(self.act_dim, kernel_init=orthogonal(0.01), bias_init=zeros)(x))
        logstd = jp.broadcast_to(self.param("actor_logstd", zeros, (1, self.act_dim)), mean.shape)
        if self.min_logstd is not None:  # Below the limit the learned value gets no gradient
            logstd = jp.maximum(logstd, self.min_logstd)
        return mean, logstd, state


def actor_obs_spec(vision: VisionConfig, act_dim: int = 4) -> tuple[tuple[str, tuple, str], ...]:
    """Name, shape and dtype of every input of the vision actor, without the batch axis."""
    width, height = VisionReachEnv.RESOLUTION
    return (
        ("frames", (vision.stack, height, width), "uint8"),
        ("ang_vel", (3,), "float32"),
        ("acc", (3,), "float32"),
        ("goal", (3,), "float32"),
        ("actions", (act_dim,), "float32"),
    )


class VisionAgent(Agent):
    """Core's PPO agent with the CNN actor, the privileged critic and the state loss."""

    obs_spec: tuple = struct.field(pytree_node=False)
    """The actor inputs of `actor_obs_spec`, to initialize parameters."""
    logprob_and_aux: Callable = struct.field(pytree_node=False)
    """(actor params, obs, actions) -> (logprob, entropy, state loss, its metrics), from one
    forward pass; PPO adds the state loss to the actor's loss."""
    shared: Callable = struct.field(pytree_node=False)
    """Selects the encoder, the part PPO and the state loss share, from a tree of actor params."""

    def reinit(self, key: Array, obs_dim: int | None = None) -> VisionAgent:
        """A new agent with fresh parameters but the same networks, optimizers and closures.

        Args:
            key: Random key of the parameter initialization.
            obs_dim: Unused, the observation shapes are stored in the agent.
        """
        actor_key, critic_key = jax.random.split(key)
        obs = {name: jp.zeros((1, *shape), dtype) for name, shape, dtype in self.obs_spec}
        actor_params = self.actor.init(actor_key, obs)
        actor_params["params"]["actor_logstd"] = jp.full(
            (1, self.actor.act_dim), self.init_logstd, dtype=jp.float32
        )
        critic_params = self.critic.init(critic_key, jp.zeros((1, STATE_DIM)))
        actor_states = train_state.TrainState.create(
            apply_fn=self.actor.apply, params=actor_params, tx=self.actor_tx
        )
        critic_states = train_state.TrainState.create(
            apply_fn=self.critic.apply, params=critic_params, tx=self.critic_tx
        )
        return self.replace(actor_states=actor_states, critic_states=critic_states)


def vision_agent(key: Array, config: Config, act_dim: int = 4) -> VisionAgent:
    """Create the vision agent with its optimizers and learning rate decay.

    Optimizers, schedules and gradient clipping are those of `safe_reach/ppo.py:make_agent`.
    """
    ppo, train, vision = config.ppo, config.train, config.vision
    if train.batch_size % ppo.num_minibatches:
        raise ValueError(
            f"The batch of {train.batch_size} samples does not split into "
            f"{ppo.num_minibatches} minibatches"
        )
    min_logstd = math.log(ppo.min_std) if ppo.min_std > 0 else None
    actor = VisionActor(vision.features, vision.embed_size, vision.hidden_size, act_dim, min_logstd)
    critic = CriticNet(hidden_size=ppo.hidden_size, activation=ppo.activation)
    updates = num_updates(config)

    def optimizer(lr: float) -> optax.GradientTransformation:
        tx = optax.adamw(optax.linear_schedule(lr, lr * ppo.lr_end_fraction, updates), eps=1e-5)
        if ppo.max_grad_norm > 0:
            tx = optax.chain(optax.clip_by_global_norm(ppo.max_grad_norm), tx)
        return tx

    def sample_action(params: dict, obs: dict, key: Array) -> tuple[tuple[Array, ...], Array]:
        mean, logstd, _ = actor.apply(params, obs["actor"])
        key, sub = jax.random.split(key)
        eps = jax.random.normal(sub, mean.shape, dtype=mean.dtype)
        logp = jp.sum(-0.5 * (eps**2 + 2.0 * logstd + jp.log(2.0 * jp.pi)), axis=-1)
        entropy = jp.sum(0.5 * (1.0 + jp.log(2.0 * jp.pi)) + logstd, axis=-1)
        return (mean + jp.exp(logstd) * eps, logp, entropy), key

    def logprob(mean: Array, logstd: Array, action: Array) -> tuple[Array, Array]:
        z = (action - mean) / (jp.exp(logstd) + 1e-8)
        logp = jp.sum(-0.5 * (z**2 + 2.0 * logstd + jp.log(2.0 * jp.pi)), axis=-1)
        entropy = jp.sum(0.5 * (1.0 + jp.log(2.0 * jp.pi)) + logstd, axis=-1)
        return logp, entropy

    def get_action_logprob(params: dict, obs: dict, action: Array) -> tuple[Array, Array]:
        mean, logstd, _ = actor.apply(params, obs["actor"])
        return logprob(mean, logstd, action)

    def mean_action(params: dict, obs: dict) -> Array:
        return actor.apply(params, obs["actor"])[0]

    def get_value(params: dict, obs: dict) -> Array:
        return jp.squeeze(critic.apply(params, obs["critic"]))

    def logprob_and_aux(params: dict, obs: dict, action: Array) -> tuple[Array, ...]:
        """Log probability, entropy and the state head's weighted L1 loss from one forward pass.

        The state errors are those `vision/train.py` computes.
        """
        mean, logstd, predicted = actor.apply(params, obs["actor"])
        target = obs["critic"][:, :STATE_TARGET]
        pos = jp.mean(jp.abs(predicted[:, :3] - target[:, :3]))
        # Frobenius norm of the rotation difference, which grows with the angle between them
        rot = jp.mean(jp.linalg.norm(predicted[:, 3:12] - target[:, 3:12], axis=-1))
        vel = jp.mean(jp.abs(predicted[:, 12:15] - target[:, 12:15]))
        ang_vel = jp.mean(jp.abs(predicted[:, 15:] - target[:, 15:]))
        metrics = {"state_pos": pos, "state_rot": rot, "state_vel": vel, "state_ang_vel": ang_vel}
        state = vision.state_weight * (pos + rot + vel + ang_vel)
        return *logprob(mean, logstd, action), state, metrics

    # Placeholder states, replaced by the parameters `reinit` draws
    empty = train_state.TrainState.create(apply_fn=actor.apply, params={}, tx=optax.identity())
    template = VisionAgent(
        actor_states=empty,
        critic_states=empty,
        actor=actor,
        critic=critic,
        actor_tx=optimizer(ppo.actor_lr),
        critic_tx=optimizer(ppo.critic_lr),
        init_logstd=ppo.init_logstd,
        mean_action=jax.jit(mean_action),
        sample_action=jax.jit(sample_action),
        get_action_logprob=jax.jit(get_action_logprob),
        get_value=jax.jit(get_value),
        obs_spec=actor_obs_spec(vision, act_dim),
        logprob_and_aux=logprob_and_aux,
        shared=lambda tree: tree["params"]["ImageEncoder_0"],
    )
    return template.reinit(key)


def create_agent(key: Array, config: Config, act_dim: int = 4) -> Agent:
    """The agent of the run's actor type with freshly initialized parameters."""
    if config.actor == "vision":
        return vision_agent(key, config, act_dim)
    return make_agent(key, STATE_DIM, act_dim, config)
