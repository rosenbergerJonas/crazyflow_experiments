"""Proximal policy optimization on the safe reach environments, compiled end to end.

One training iteration collects `num_steps` steps in every world with the stochastic policy,
estimates advantages with GAE and updates actor and critic over `update_epochs` epochs of shuffled
minibatches. `make_train_chunk` scans `log_interval` such iterations inside one jitted function, so
a whole chunk runs as one program on the device and only hands back scalar metrics per iteration.

Episodes end in two ways. A crash terminates the return. A timeout only truncates it: the return
is bootstrapped with the value of the state the episode ended in, which the environment reports in
`info["final_obs"]`, because the policy cannot observe the remaining time. With
`bootstrap_truncation` off, timeouts count as terminal as well.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, Literal

import flax.struct as struct
import jax
import jax.numpy as jp
import optax

from crazyflow_experiments.core.agents.ppo_agent import Agent

if TYPE_CHECKING:
    from jax import Array

    from crazyflow_experiments.safe_reach.config import Config

ACTION_NAMES = ("roll", "pitch", "yaw", "thrust")  # Channels of the normalized action


# region Configuration
@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters of the PPO algorithm and its networks."""

    gamma: float
    """Discount factor."""
    gae_lambda: float
    """Bias-variance trade-off of the generalized advantage estimation."""
    clip_coef: float
    """Clip range of the probability ratio, also used for the value clipping."""
    ent_coef: float
    """Weight of the entropy bonus."""
    vf_coef: float
    """Weight of the value loss, which scales the critic gradient before its clipping."""
    update_epochs: int
    """Passes over the collected batch per iteration."""
    num_minibatches: int
    """Minibatches each pass is split into."""
    actor_lr: float
    """Initial learning rate of the actor."""
    critic_lr: float
    """Initial learning rate of the critic."""
    lr_end_fraction: float
    """Fraction of the initial learning rates reached by the linear decay at the end of training."""
    max_grad_norm: float
    """Global norm the gradient of each network is clipped to, 0 to not clip."""
    normalize_advantages: bool
    """Normalize the advantages of every minibatch to zero mean and unit variance."""
    bootstrap_truncation: bool
    """Bootstrap timeouts with the value of the final state instead of treating them as terminal."""
    activation: Literal["tanh", "relu"]
    """Activation of the hidden layers."""
    hidden_size: int
    """Width of the two hidden layers of actor and critic."""
    init_logstd: float
    """Initial log standard deviation of the normalized actions."""
    min_std: float
    """Lower limit of the standard deviation of the normalized actions, 0 without limit."""

    def __post_init__(self) -> None:
        """Check the ranges of the hyperparameters."""
        if not 0.0 <= self.lr_end_fraction <= 1.0:
            raise ValueError(f"ppo.lr_end_fraction must be in [0, 1], got {self.lr_end_fraction}")
        if self.max_grad_norm < 0:
            raise ValueError(f"ppo.max_grad_norm must not be negative, got {self.max_grad_norm}")
        if self.min_std < 0:
            raise ValueError(f"ppo.min_std must not be negative, got {self.min_std}")

    @property
    def min_logstd(self) -> float:
        """Lower limit of the log standard deviation, -inf without limit."""
        return math.log(self.min_std) if self.min_std > 0 else -math.inf


@dataclass(frozen=True)
class TrainConfig:
    """Size, length and evaluation schedule of a training run."""

    total_steps: int
    """Environment steps of the run, rounded down to whole chunks."""
    num_envs: int
    """Parallel worlds the policy collects experience in."""
    num_steps: int
    """Steps per world collected in every iteration."""
    log_interval: int
    """Iterations per compiled chunk. Metrics are logged after every chunk, one point each."""
    eval_interval: int
    """Environment steps between evaluations, rounded to whole chunks."""
    eval_episodes: int
    """Episodes of every evaluation, one per world of the evaluation environment."""
    device: str
    """Device of environments and networks, "gpu" or "cpu"."""

    @property
    def batch_size(self) -> int:
        """Samples collected per iteration."""
        return self.num_envs * self.num_steps

    @property
    def chunk_steps(self) -> int:
        """Environment steps per chunk."""
        return self.batch_size * self.log_interval

    @property
    def num_chunks(self) -> int:
        """Chunks of the run, at least one."""
        return max(1, self.total_steps // self.chunk_steps)

    @property
    def eval_every(self) -> int:
        """Chunks between evaluations, at least one."""
        return max(1, round(self.eval_interval / self.chunk_steps))


def num_updates(config: Config) -> int:
    """Gradient steps of a whole run, over which the learning rates decay."""
    ppo, train = config.ppo, config.train
    return train.num_chunks * train.log_interval * ppo.update_epochs * ppo.num_minibatches


def learning_rate(initial: float, update: int, config: Config) -> float:
    """Learning rate after `update` gradient steps of the linear decay."""
    progress = min(update / num_updates(config), 1.0)
    return initial * (1.0 - (1.0 - config.ppo.lr_end_fraction) * progress)


def make_agent(key: Array, obs_dim: int, act_dim: int, config: Config) -> Agent:
    """Create actor and critic with their optimizers and learning rate decay.

    Args:
        key: Random key of the parameter initialization.
        obs_dim: Size of the flat observation.
        act_dim: Size of the action.
        config: Configuration of the run.

    Returns:
        The agent with freshly initialized parameters.
    """
    ppo, train = config.ppo, config.train
    if train.batch_size % ppo.num_minibatches:
        raise ValueError(
            f"The batch of {train.batch_size} samples does not split into "
            f"{ppo.num_minibatches} minibatches"
        )
    updates = num_updates(config)

    def schedule(lr: float) -> optax.Schedule:
        return optax.linear_schedule(lr, lr * ppo.lr_end_fraction, updates)

    return Agent.create(
        key,
        obs_dim=obs_dim,
        act_dim=act_dim,
        hidden_size=ppo.hidden_size,
        actor_lr=schedule(ppo.actor_lr),
        critic_lr=schedule(ppo.critic_lr),
        init_logstd=ppo.init_logstd,
        activation=ppo.activation,
        max_grad_norm=ppo.max_grad_norm if ppo.max_grad_norm > 0 else None,
        min_std=ppo.min_std if ppo.min_std > 0 else None,
    )


# region Rollout
@struct.dataclass
class Rollout:
    """Samples of one iteration, each of shape (num_steps, num_envs, ...)."""

    obs: Array
    actions: Array
    logprobs: Array
    values: Array
    next_values: Array
    """Value of the state each step ended in, before an automatic reset."""
    rewards: Array
    terminals: Array
    """1 where the return ends without bootstrapping."""
    dones: Array
    """1 where the episode ended, so the advantage does not reach into the next one."""
    advantages: Array
    returns: Array


def _step_metrics(info: dict, done: Array, episode_return: Array) -> dict:
    """Metrics of one step: means over worlds and sums over the episodes that ended.

    The means cover the reward terms and, with a safety filter, its activity.
    """
    episode = info["episode"]
    reached = done & episode["reached"]
    return {
        "reward_terms": {name: jp.mean(term) for name, term in info["reward_terms"].items()},
        "filter": {name: jp.mean(value) for name, value in info.get("filter", {}).items()},
        "episodes": {
            "count": jp.sum(done),
            "return": jp.sum(jp.where(done, episode_return, 0.0)),
            "crash_obstacle": jp.sum(done & episode["crashed_obstacle"]),
            "crash_ground": jp.sum(done & episode["crashed_ground"]),
            "reached": jp.sum(reached),
            "reach_time": jp.sum(jp.where(reached, episode["reach_time"], 0.0)),
            "min_clearance": jp.sum(jp.where(done, episode["min_clearance"], 0.0)),
            "length": jp.sum(jp.where(done, episode["length"], 0.0)),
        },
    }


def collect_rollout(
    env: struct.PyTreeNode,
    agent: Agent,
    obs: Array,
    episode_return: Array,
    key: Array,
    config: Config,
) -> tuple[struct.PyTreeNode, Array, Array, Array, Rollout, dict]:
    """Collect `num_steps` steps in every world with the stochastic policy.

    Args:
        env: The wrapped environment.
        agent: The agent acting.
        obs: Observation to start from.
        episode_return: Return of the running episode of every world so far.
        key: Random key of the action sampling.
        config: Configuration of the run.

    Returns:
        The environment, observation, running returns and key after the rollout, the samples, and
        the metrics summed over the steps.
    """
    actor_params, critic_params = agent.actor_states.params, agent.critic_states.params
    bootstrap_truncation = config.ppo.bootstrap_truncation

    def step(carry: tuple, _: None) -> tuple[tuple, tuple[Rollout, dict]]:
        env, obs, episode_return, key = carry
        (action, logprob, _), key = agent.sample_action(actor_params, obs, key)
        value = agent.get_value(critic_params, obs)
        env, (next_obs, reward, terminated, truncated, info) = env.step(env, action)
        done = terminated | truncated
        # The final observation equals next_obs in every world that did not reset
        next_value = agent.get_value(critic_params, info["final_obs"])
        terminal = terminated if bootstrap_truncation else done
        episode_return = episode_return + reward
        metrics = _step_metrics(info, done, episode_return)
        episode_return = jp.where(done, 0.0, episode_return)
        sample = Rollout(
            obs=obs,
            actions=action,
            logprobs=logprob,
            values=value,
            next_values=next_value,
            rewards=reward,
            terminals=terminal.astype(jp.float32),
            dones=done.astype(jp.float32),
            advantages=jp.zeros_like(reward),
            returns=jp.zeros_like(reward),
        )
        return (env, next_obs, episode_return, key), (sample, metrics)

    carry = (env, obs, episode_return, key)
    carry, (rollout, metrics) = jax.lax.scan(step, carry, length=config.train.num_steps)
    env, obs, episode_return, key = carry
    metrics = jax.tree.map(lambda x: jp.sum(x, axis=0), metrics)
    for means in ("reward_terms", "filter"):
        metrics[means] = {k: v / config.train.num_steps for k, v in metrics[means].items()}
    return env, obs, episode_return, key, rollout, metrics


def compute_gae(rollout: Rollout, gamma: float, gae_lambda: float) -> Rollout:
    """Fill in the advantages by generalized advantage estimation and the value targets."""

    def step(advantage: Array, sample: tuple[Array, ...]) -> tuple[Array, Array]:
        reward, value, next_value, terminal, done = sample
        delta = reward + gamma * (1.0 - terminal) * next_value - value
        advantage = delta + gamma * gae_lambda * (1.0 - done) * advantage
        return advantage, advantage

    samples = (
        rollout.rewards,
        rollout.values,
        rollout.next_values,
        rollout.terminals,
        rollout.dones,
    )
    _, advantages = jax.lax.scan(step, jp.zeros_like(rollout.rewards[0]), samples, reverse=True)
    return rollout.replace(advantages=advantages, returns=advantages + rollout.values)


# region Update
def update_policy(
    agent: Agent, rollout: Rollout, key: Array, ppo: PPOConfig
) -> tuple[Agent, Array, dict[str, Array]]:
    """Update actor and critic on the rollout with the clipped PPO objectives.

    Args:
        agent: The agent to update.
        rollout: Samples of the iteration with advantages and value targets.
        key: Random key of the minibatch shuffling.
        ppo: PPO hyperparameters.

    Returns:
        The updated agent, the advanced key and the losses averaged over all minibatches.
    """

    def loss_fn(
        actor_params: dict, critic_params: dict, batch: Rollout
    ) -> tuple[Array, dict[str, Array]]:
        logprob, entropy = agent.get_action_logprob(actor_params, batch.obs, batch.actions)
        log_ratio = logprob - batch.logprobs
        ratio = jp.exp(log_ratio)
        advantages = batch.advantages
        if ppo.normalize_advantages:
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)
        clipped_ratio = jp.clip(ratio, 1.0 - ppo.clip_coef, 1.0 + ppo.clip_coef)
        pg_loss = jp.mean(jp.maximum(-advantages * ratio, -advantages * clipped_ratio))
        value = agent.get_value(critic_params, batch.obs)
        clipped_value = batch.values + jp.clip(value - batch.values, -ppo.clip_coef, ppo.clip_coef)
        v_loss = 0.5 * jp.mean(
            jp.maximum((value - batch.returns) ** 2, (clipped_value - batch.returns) ** 2)
        )
        loss = pg_loss - ppo.ent_coef * jp.mean(entropy) + ppo.vf_coef * v_loss
        return loss, {
            "policy": pg_loss,
            "value": v_loss,
            "entropy": jp.mean(entropy),
            "approx_kl": jp.mean((ratio - 1.0) - log_ratio),
            "clip_fraction": jp.mean(jp.abs(ratio - 1.0) > ppo.clip_coef),
        }

    grad_fn = jax.grad(loss_fn, argnums=(0, 1), has_aux=True)
    samples = jax.tree.map(lambda x: x.reshape(-1, *x.shape[2:]), rollout)

    def epoch(carry: tuple[Agent, Array], _: None) -> tuple[tuple[Agent, Array], dict]:
        agent, key = carry
        key, shuffle_key = jax.random.split(key)
        order = jax.random.permutation(shuffle_key, samples.rewards.shape[0])
        batches = jax.tree.map(
            lambda x: x[order].reshape(ppo.num_minibatches, -1, *x.shape[1:]), samples
        )

        def minibatch(agent: Agent, batch: Rollout) -> tuple[Agent, dict]:
            (actor_grads, critic_grads), losses = grad_fn(
                agent.actor_states.params, agent.critic_states.params, batch
            )
            agent = agent.replace(
                actor_states=agent.actor_states.apply_gradients(grads=actor_grads),
                critic_states=agent.critic_states.apply_gradients(grads=critic_grads),
            )
            return agent, losses

        agent, losses = jax.lax.scan(minibatch, agent, batches)
        return (agent, key), losses

    (agent, key), losses = jax.lax.scan(epoch, (agent, key), length=ppo.update_epochs)
    losses = jax.tree.map(jp.mean, losses)
    var = jp.var(samples.returns)
    losses["explained_variance"] = 1.0 - jp.var(samples.returns - samples.values) / (var + 1e-8)
    return agent, key, losses


# region Training
def make_train_chunk(config: Config) -> Callable:
    """Compile `log_interval` training iterations into one function.

    Args:
        config: Configuration of the run. Its values are compiled into the function.

    Returns:
        A jitted function `(env, agent, obs, episode_return, key) -> (carry, metrics)` that returns
        the advanced arguments and the metrics of every iteration, stacked along the first axis.
    """
    ppo = config.ppo

    def iteration(carry: tuple, _: None) -> tuple[tuple, dict]:
        env, agent, obs, episode_return, key = carry
        env, obs, episode_return, key, rollout, metrics = collect_rollout(
            env, agent, obs, episode_return, key, config
        )
        rollout = compute_gae(rollout, ppo.gamma, ppo.gae_lambda)
        agent, key, losses = update_policy(agent, rollout, key, ppo)
        logstd = agent.actor_states.params["params"]["actor_logstd"][0]
        logstd = jp.maximum(logstd, ppo.min_logstd)  # The one the actions are drawn with
        metrics |= {"losses": losses, "action_std": jp.exp(logstd)}
        return (env, agent, obs, episode_return, key), metrics

    @jax.jit
    def train_chunk(
        env: struct.PyTreeNode, agent: Agent, obs: Array, episode_return: Array, key: Array
    ) -> tuple[tuple, dict]:
        carry = (env, agent, obs, episode_return, key)
        return jax.lax.scan(iteration, carry, length=config.train.log_interval)

    return train_chunk
