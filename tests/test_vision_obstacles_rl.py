"""Configuration, reward terms and state observation of the RL runs on the vision task."""

from __future__ import annotations

import dataclasses
import math
import os
from typing import TYPE_CHECKING

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before anything imports scipy
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pytest

from tests.conftest import module_requires_env

module_requires_env("vision")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from crazyflow_experiments.vision import train as vision_train  # noqa: E402
from crazyflow_experiments.vision.controller import load_checkpoint  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl import dagger, policy, train  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl.agent import create_agent  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl.config import load_config, override  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl.envs import (  # noqa: E402
    STATE_DIM,
    make_env,
    reward_terms,
)

if TYPE_CHECKING:
    from pathlib import Path

N_ENVS = 16


def _state(pos: list, vel: list, yaw: float = 0.0, goal: list = (0.0, 0.0, 1.0)) -> dict:
    return {
        "pos": jp.array([pos], dtype=jp.float32),
        "quat": jp.array([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]]),  # xyzw, about z
        "vel": jp.array([vel], dtype=jp.float32),
        "ang_vel": jp.zeros((1, 3)),
        "goal": jp.array([goal], dtype=jp.float32),
    }


def test_config_loads_with_overlays_and_rejects_misspelled_keys():
    config = load_config()
    assert config.actor == "state" and config.reward.heading.weight == 0.0
    assert load_config("heading").reward.heading.weight > 0.0
    with pytest.raises(ValueError, match="reward.heading.wieght"):
        load_config(overrides={"reward.heading.wieght": 0.1})


def test_success_bonus_makes_ending_worth_staying_and_a_crash_replaces_every_term():
    config = load_config()
    gamma = config.ppo.gamma
    at_goal = _state([0.0, 0.0, 1.0], [0.0, 0.0, 0.0])
    no, yes = jp.array([False]), jp.array([True])
    terms = reward_terms(at_goal, yes, no, config.reward, gamma)
    assert float(terms["goal"][0]) == pytest.approx(1.0) and float(terms["goal_bonus"][0]) == 1.0
    assert float(terms["success"][0]) == pytest.approx(2.0 / (1.0 - gamma))
    crashed = reward_terms(at_goal, no, yes, config.reward, gamma)
    assert float(sum(crashed.values())[0]) == config.reward.crash


def test_heading_term_penalizes_flying_sideways_only_above_the_speed_ramp():
    reward = load_config("heading").reward
    sideways = reward_terms(
        _state([1.0, 0.0, 1.0], [0.0, 1.0, 0.0]), *[jp.array([False])] * 2, reward, 0.98
    )
    excess = math.radians(90.0 - reward.heading.dead_zone)
    assert float(sideways["heading"][0]) == pytest.approx(-reward.heading.weight * excess**2)
    slow = reward_terms(
        _state([1.0, 0.0, 1.0], [0.0, 0.1, 0.0]), *[jp.array([False])] * 2, reward, 0.98
    )
    forward = reward_terms(
        _state([1.0, 0.0, 1.0], [1.0, 0.0, 0.0]), *[jp.array([False])] * 2, reward, 0.98
    )
    assert float(slow["heading"][0]) == 0.0 and float(forward["heading"][0]) == 0.0


def test_speed_term_penalizes_only_the_speed_above_the_limit():
    reward = load_config("speed").reward
    limit = reward.speed.max_speed
    terms = [
        reward_terms(_state([1.0, 0.0, 1.0], [0.0, 0.0, v]), *[jp.array([False])] * 2, reward, 0.98)
        for v in (limit, limit + 0.5)
    ]
    assert float(terms[0]["speed"][0]) == 0.0
    assert float(terms[1]["speed"][0]) == pytest.approx(-reward.speed.weight * 0.25)


def test_configs_saved_before_the_speed_term_load_with_it_off():
    table = load_config().to_dict()
    del table["reward"]["speed"]
    assert override(table).reward.speed.weight == 0.0


@pytest.fixture(scope="module")
def env_and_obs() -> tuple:
    env = make_env(load_config("heading"), N_ENVS)
    env, (obs, _) = env.reset(env, seed=0)
    return env, obs


def test_state_task_reports_its_reward_terms_and_the_final_observation(env_and_obs: tuple):
    env, obs = env_and_obs
    assert obs.shape == (N_ENVS, STATE_DIM)
    action = jax.random.uniform(jax.random.key(1), (N_ENVS, 4), minval=-1.5, maxval=1.5)
    env, (next_obs, reward, terminated, truncated, info) = env.step(env, action)
    np.testing.assert_allclose(reward, sum(info["reward_terms"].values()), rtol=1e-6)
    done = np.asarray(terminated | truncated)
    np.testing.assert_allclose(info["final_obs"][~done], next_obs[~done])
    # The last command in the observation is the one applied, clipped to the action space
    np.testing.assert_allclose(next_obs[~done, -4:], np.clip(action, -1.0, 1.0)[~done])


VISION_SMOKE = {
    "env.episode_time": 0.2,
    "train.total_steps": 512,
    "train.num_envs": 16,
    "train.num_steps": 8,
    "train.eval_interval": 256,
    "train.eval_episodes": 8,
    "checkpoints.interval": 256,
}


def test_vision_task_observes_frames_for_the_actor_and_the_state_for_the_critic():
    config = load_config("vision", VISION_SMOKE)
    env = make_env(config, N_ENVS)
    env, (obs, _) = env.reset(env, seed=0)
    actor = obs["actor"]
    assert actor["frames"].dtype == jp.uint8 and actor["frames"].shape == (N_ENVS, 3, 64, 64)
    assert int(actor["frames"].max()) > 0  # Rendered, not the black frames of the state actor
    assert obs["critic"].shape == (N_ENVS, STATE_DIM)
    agent = create_agent(jax.random.key(0), config)
    (action, _, _), _ = agent.sample_action(agent.actor_states.params, obs, jax.random.key(1))
    assert action.shape == (N_ENVS, 4)
    env, (_, _, _, _, info) = env.step(env, action)
    assert set(info["final_obs"]) == {"critic"}  # What the value of the final state needs


def test_vision_run_logs_the_state_loss_and_keeps_intermediate_checkpoints(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(policy, "MODEL_DIR", tmp_path / "saves")
    monkeypatch.setattr(policy, "RECORDINGS_DIR", tmp_path / "results")
    run = train.main(name="smoke", overlays="vision", wandb_enabled=False, **VISION_SMOKE)
    history = pl.read_parquet(policy.results_dir("vision", run) / "train_s0.parquet")
    for key in ("losses/state_pos", "losses/grad_shared_policy", "losses/grad_shared_aux"):
        assert history[key].is_finite().all(), key
    assert history["losses/grad_shared_aux"].min() > 0.0
    files = sorted(p.name for p in policy.run_dir("vision", run).glob("*.ckpt"))
    assert files == ["s0.ckpt", "s0_0.000256M.ckpt", "s0_0.000512M.ckpt", "s0_best.ckpt"]
    config, agent, _ = policy.load_policy(run, actor="vision", step=256)
    assert config.actor == "vision" and agent.obs_spec[0][0] == "frames"

    # A run without learning rate keeps the weights it starts from
    frozen = {"ppo.actor_lr": 0.0, "ppo.critic_lr": 0.0, "checkpoints.init": run}
    child = train.main(overlays="vision", wandb_enabled=False, **VISION_SMOKE, **frozen)
    parent = policy.load_policy(run, actor="vision")[1].actor_states.params
    started = policy.load_policy(child, actor="vision")[1].actor_states.params
    assert all(jax.tree.leaves(jax.tree.map(np.array_equal, parent, started)))
    with pytest.raises(ValueError, match="other networks"):
        smaller = {**VISION_SMOKE, **frozen, "vision.hidden_size": 32}
        train.main(overlays="vision", wandb_enabled=False, **smaller)


STATE_SMOKE = {
    "env.episode_time": 0.2,
    "train.total_steps": 256,
    "train.num_envs": 16,
    "train.num_steps": 8,
    "train.eval_interval": 256,
    "train.eval_episodes": 8,
}
RANDOMIZE = [f.name for f in dataclasses.fields(vision_train.Args) if "randomize" in f.name]
DAGGER_SMOKE = {
    "wandb_enabled": False,
    "num_envs": 8,
    "rollout_steps": 10,
    "epochs": 2,
    "capacity": 1000,
    "batch_size": 8,
    "updates_per_epoch": 10,
    "eval_envs": 8,
    "eval_steps": 20,
    "eval_every": 1,
} | dict.fromkeys(RANDOMIZE, False)


def test_state_policy_teaches_vision_dagger_from_the_command_it_flew(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(policy, "MODEL_DIR", tmp_path / "saves")
    monkeypatch.setattr(policy, "RECORDINGS_DIR", tmp_path / "results")
    monkeypatch.setattr(vision_train, "MODEL_DIR", tmp_path / "vision")
    run = train.main(name="teacher", wandb_enabled=False, **STATE_SMOKE)
    _, expert = policy.make_expert(run, best=False)
    label = policy.make_teacher(run)

    args = vision_train.Args(**{k: v for k, v in DAGGER_SMOKE.items() if k != "wandb_enabled"})
    env = vision_train.build_env(args, 4)
    env, (obs, _) = env.reset(env, seed=0)
    flown = jp.tile(jp.array([0.1, -0.2, 0.05, 0.3]), (4, 1))
    env, (obs, *_) = env.step(env, flown)
    states = env.unwrapped.data.states
    state = {k: getattr(states, k)[:, 0, :] for k in ("pos", "quat", "vel", "ang_vel")}
    wanted = expert(state | {"goal": env.unwrapped.goal_pos}, flown)
    labels = label(env, obs, jp.zeros_like(flown), jp.zeros(4, bool))
    assert np.allclose(labels, wanted, atol=1e-6)  # The teacher sees the command flown last

    (tmp_path / "vision").mkdir()
    history = dagger.main(teacher=run, exp_name="taught", **DAGGER_SMOKE)
    assert len(history) == DAGGER_SMOKE["epochs"]
    _, config = load_checkpoint(tmp_path / "vision" / "reach_policy_taught.msgpack")
    assert config["teacher"] == f"state/{run} s0"
    with pytest.raises(ValueError, match="teacher"):
        vision_train.main(expert=label, **DAGGER_SMOKE)
