"""Train a small safe reach run and check its checkpoints, logs, evaluation and run IDs."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

import jax  # noqa: E402
import jax.numpy as jp  # noqa: E402
import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from crazyflow_experiments.safe_reach import evaluate, runs, train  # noqa: E402
from crazyflow_experiments.safe_reach.cbf.filter import FILTER_STATS  # noqa: E402
from crazyflow_experiments.safe_reach.config import load_config  # noqa: E402
from crazyflow_experiments.safe_reach.policy import load_checkpoint  # noqa: E402
from crazyflow_experiments.safe_reach.ppo import (  # noqa: E402
    Rollout,
    make_agent,
    min_logstd,
    num_updates,
    update_policy,
)
from crazyflow_experiments.safe_reach.sim import outcome  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

# Two chunks of two iterations with 32 worlds, evaluated after every chunk on 16 episodes. The
# episodes last 10 steps, so several of them end within every iteration.
SMOKE = {
    "env.max_episode_time": 0.2,
    "train.total_steps": 1024,
    "train.num_envs": 32,
    "train.num_steps": 8,
    "train.log_interval": 2,
    "train.eval_interval": 512,
    "train.eval_episodes": 16,
    "train.device": "cpu",
    "ppo.num_minibatches": 4,
    "ppo.update_epochs": 2,
}
REWARD_TERMS = (
    "goal",
    "goal_bonus",
    "proximity",
    "ang_vel",
    "crash",
    "cbf_velocity",
    "cbf_violation",
    "cbf_intervention",
    "angle",
    "action_magnitude",
    "action_rate",
)


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Redirect checkpoints and results of the module into a temporary folder."""
    root = tmp_path_factory.mktemp("safe_reach")
    patch = pytest.MonkeyPatch()
    for module in (runs, train):
        patch.setattr(module, "MODEL_DIR", root / "saves", raising=False)
    patch.setattr(runs, "RECORDINGS_DIR", root / "results")
    yield root
    patch.undo()


def _train_smoke(**kwargs: object) -> tuple[str, list[dict]]:
    """Train a smoke run without wandb and keep the logs of every iteration."""
    logs = []
    original = train.iteration_logs

    def recording(*args: object, **kwargs: object) -> list[dict]:
        logs.extend(result := original(*args, **kwargs))
        return result

    patch = pytest.MonkeyPatch()
    patch.setattr(train, "iteration_logs", recording)
    run = train.main(wandb_enabled=False, **kwargs, **SMOKE)
    patch.undo()
    return run, logs


@pytest.fixture(scope="module")
def trained(folders: Path) -> tuple[str, list[dict]]:
    """Train the smoke run with two seeds."""
    return _train_smoke(name="smoke", seeds=(0, 1))


def test_training_writes_checkpoints_of_every_seed(trained: tuple, folders: Path):
    run, _ = trained
    assert run == "001_smoke"
    folder = folders / "saves" / run
    for name in ("config.toml", "s0.ckpt", "s0_best.ckpt", "s1.ckpt", "s1_best.ckpt"):
        assert (folder / name).is_file(), name
    config, checkpoint = load_checkpoint(1, seed=1)
    assert config == load_config(overrides=SMOKE)
    assert checkpoint["run"] == run and checkpoint["seed"] == 1
    assert checkpoint["step"] == SMOKE["train.total_steps"]
    assert 0.0 <= checkpoint["metrics"]["crash_rate"] <= 1.0
    assert len(checkpoint["git"]["commit"]) == 40


def test_logs_cover_every_reward_term_and_are_finite(trained: tuple):
    _, logs = trained
    assert len(logs) == 2 * 2 * 2  # Seeds x chunks x iterations
    for log in logs:
        assert {f"reward/{term}" for term in REWARD_TERMS} <= set(log)
        assert all(np.isfinite(v) for k, v in log.items()), log
    assert any(log["episode/count"] > 0 for log in logs)  # Episodes ended and were averaged


def test_evaluation_records_one_episode_per_world(trained: tuple, folders: Path):
    run, _ = trained
    evaluate.main(1, seed=0, n_episodes=16, episode_seed=3, device="cpu")
    folder = folders / "results" / run
    table = pl.read_csv(folder / "eval_s0_n16_seed3.csv")
    with open(folder / "eval_s0_n16_seed3.json") as f:
        saved = json.load(f)
    summaries = saved["summaries"]
    assert table.height == 16
    assert saved["run"] == run and summaries["all"]["episodes"] == 16
    every = summaries["all"]
    assert np.isclose(
        every["crash_rate"], every["crash_obstacle_rate"] + every["crash_ground_rate"]
    )
    assert every["reach_rate"] <= every["reached_once_rate"]
    assert summaries["blocked"]["episodes"] + summaries["free"]["episodes"] == 16
    assert np.all(table["length"].to_numpy() > 0)


def test_training_with_filter_logs_and_evaluates_its_activity(trained: tuple, folders: Path):
    # Dual mode with every barrier term: velocity, order-3 violation and intervention
    overlays = ("reward_o3", "filter_o3", "intervention")
    run, logs = _train_smoke(name="filtered", overlays=overlays)
    names = [f"filter/{name}" for name in FILTER_STATS]
    assert all(set(names) <= set(log) and 0.0 <= log["filter/acting"] <= 1.0 for log in logs)
    assert all(
        log["reward/cbf_violation"] <= 0 and log["reward/cbf_intervention"] <= 0 for log in logs
    )
    # The evaluation during training flies the passive filter: it equals evaluate.py with one
    _, checkpoint = load_checkpoint(2, seed=0)
    n, seed = SMOKE["train.eval_episodes"], train.EVAL_SEED
    evaluate.main(2, n_episodes=n, episode_seed=seed, device="cpu", **train.EVAL_OVERRIDES)
    passive = folders / "results" / run / f"eval_s0_n{n}_seed{seed}_filter.intervene=False.json"
    with open(passive) as f:
        expected = json.load(f)["summaries"]["all"]
    for key in ("crash_rate", "reach_rate", "return", "filter_acting"):
        # Two separately compiled rollouts sum the float32 rewards in a different order
        assert np.isclose(checkpoint["metrics"][key], expected[key], rtol=1e-4), key
    # A policy trained without filter is evaluated with one through an overlay
    evaluate.main(1, n_episodes=16, episode_seed=3, device="cpu", overlays="filter_o3")
    with open(folders / "results" / "001_smoke" / "eval_s0_n16_seed3_filter_o3.json") as f:
        summary = json.load(f)["summaries"]["all"]
    assert 0.0 <= summary["filter_acting"] <= 1.0 and run == "002_filtered"


def test_min_std_floors_the_noise_of_the_actions():
    config = load_config(overrides={"ppo.min_std": 0.05})
    agent = make_agent(jax.random.key(0), obs_dim=26, act_dim=4, config=config)
    params = agent.actor_states.params
    params["params"]["actor_logstd"] = jp.full((1, 4), -10.0)  # Far below log(0.05)
    obs = jp.zeros((20000, 26))
    (action, _, _), _ = agent.sample_action(params, obs, jax.random.key(1))
    noise = action - agent.mean_action(params, obs)
    assert np.allclose(np.std(np.asarray(noise), axis=0), 0.05, rtol=0.05)

    def logprob(logstd: jax.Array) -> jax.Array:
        p = {"params": params["params"] | {"actor_logstd": logstd}}
        return jp.sum(agent.get_action_logprob(p, obs[:10], action[:10])[0])

    assert np.allclose(jax.grad(logprob)(jp.full((1, 4), -10.0)), 0.0)  # No push below the floor
    unbounded = make_agent(jax.random.key(0), obs_dim=26, act_dim=4, config=load_config())
    (action, _, _), _ = unbounded.sample_action(params, obs, jax.random.key(1))
    assert np.std(np.asarray(action - unbounded.mean_action(params, obs))) < 1e-3


def test_noise_on_the_floor_grows_again_when_wide_actions_pay():
    config = load_config(overrides={"ppo.min_std": 0.05})
    agent = make_agent(jax.random.key(0), obs_dim=26, act_dim=4, config=config)
    floor = config.ppo.min_logstd
    params = agent.actor_states.params
    params["params"]["actor_logstd"] = jp.full((1, 4), floor)
    agent = agent.replace(actor_states=agent.actor_states.replace(params=params))
    obs = jp.zeros((4096, 26))
    (action, logprob, _), _ = agent.sample_action(params, obs, jax.random.key(1))
    eps = (action - agent.mean_action(params, obs)) / 0.05
    wide = jp.sum(eps**2 - 1.0, axis=-1)  # Positive where the action lies far from the mean
    zeros = jp.zeros((1, 4096))

    def updated_logstd(advantages: jax.Array) -> np.ndarray:
        rollout = Rollout(
            obs=obs[None], actions=action[None], logprobs=logprob[None], values=zeros,
            next_values=zeros, rewards=zeros, terminals=zeros, dones=zeros,
            advantages=advantages[None], returns=zeros,
        )  # fmt: skip
        agent_after, _, _ = update_policy(agent, rollout, jax.random.key(2), config.ppo, floor)
        return np.asarray(agent_after.actor_states.params["params"]["actor_logstd"])

    assert np.all(updated_logstd(wide) > floor + 0.01)  # Leaves the floor
    assert np.allclose(updated_logstd(-wide), floor)  # Pushed down, it stays on the floor


@pytest.mark.parametrize("decay", ["exponential", "cosine"])
def test_noise_floor_decays_from_the_initial_std_to_min_std(decay: str):
    config = load_config(overrides={"ppo.min_std": 0.1, "ppo.min_std_decay": decay})
    start, end = np.exp(config.ppo.init_logstd), num_updates(config)
    stds = np.exp([min_logstd(u, config) for u in (0, end // 2, end, 2 * end)])
    middle = {"exponential": np.sqrt(start * 0.1), "cosine": (start + 0.1) / 2}[decay]
    assert np.allclose(stds, [start, middle, 0.1, 0.1], rtol=1e-4)


def test_blocked_line_and_widest_gap():
    obstacles = np.array([[0.0, 0.0], [1.0, 0.0]])
    assert evaluate.blocked(np.array([0.0, 1.0]), np.array([0.0, -1.0]), obstacles, 0.2)
    assert not evaluate.blocked(np.array([0.5, 1.0]), np.array([0.5, -1.0]), obstacles, 0.2)
    # Edge posts at -0.5 and 1.5 leave lanes of 0.1 beside the obstacles and 0.6 between them
    assert np.isclose(evaluate.widest_gap(np.array([0.0, 1.0]), 0.2, (-0.5, 1.5)), 0.6)
    # Overlapping obstacles in the middle, and the widest lane runs beside the fence
    assert np.isclose(evaluate.widest_gap(np.array([0.0, 0.3]), 0.2, (-1.5, 1.5)), 1.1)
    # Obstacles and edge posts overlap across the whole field
    assert evaluate.widest_gap(np.array([-0.3, 0.0, 0.3]), 0.2, (-0.5, 0.5)) == 0.0
    # Without a fence the field can be passed on its sides
    assert evaluate.widest_gap(np.array([0.0, 0.3]), 0.2, None) == np.inf


def test_run_ids_count_up_and_resolve_by_number(folders: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(runs, "MODEL_DIR", folders / "ids")
    assert runs.new_run("first") == "001_first"
    assert runs.new_run("second_try") == "002_second_try"
    assert runs.find_run(2) == runs.find_run("002") == runs.find_run("002_second_try")
    with pytest.raises(FileNotFoundError):
        runs.find_run(3)
    with pytest.raises(ValueError, match="Run names"):
        runs.new_run("with space")


def test_outcome_reports_return_and_terms():
    episode = {
        "crashed_obstacle": False,
        "crashed_ground": False,
        "reached": True,
        "reach_time": 2.5,
        "goal_distance": 0.05,
        "min_clearance": 0.2,
        "length": 6.0,
    }
    text = outcome(episode, {"goal": 100.0, "crash": 0.0, "angle": -2.0}, reach_radius=0.1)
    assert "ended at the goal" in text and "return 98.00" in text
    assert "goal 100.00" in text and "crash" not in text  # Terms that stayed 0 are left out
