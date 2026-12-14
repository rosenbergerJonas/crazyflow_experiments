"""Run a small training sweep of the vision task's RL runs through safe_reach's sweep engine."""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before anything imports scipy
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import logging
import sys
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

module_requires_env("vision")

import polars as pl  # noqa: E402
import toml  # noqa: E402

from crazyflow_experiments.safe_reach import sweep_train  # noqa: E402
from crazyflow_experiments.safe_reach.config import _unflatten  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl import policy  # noqa: E402
from crazyflow_experiments.vision_obstacles.rl.sweep_train import VISION_RL  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

SMOKE = {
    "env.episode_time": 0.2,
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
SWEEP = """
[sweep]
seeds = [0]
publish = false
wandb_offline = false
overlays = ["{smoke}"]
reference = "base"

[evaluate]
checkpoint = "final"
episode_seeds = [0, 1]
n_episodes = 16

[evaluate.conditions.trained]

[settings.base]

[grids.heading]
overrides = {{ "reward.heading.weight" = [0.3] }}
labels = {{ "reward.heading.weight" = "w" }}
"""


@pytest.fixture(scope="module")
def finished(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An unpublished sweep of two settings, trained and evaluated in temporary folders."""
    root = tmp_path_factory.mktemp("vision_rl_sweep")
    patch = pytest.MonkeyPatch()
    patch.setattr(policy, "MODEL_DIR", root / "saves")
    patch.setattr(policy, "RECORDINGS_DIR", root / "results")
    patch.setattr(sweep_train, "PLOTS_DIR", root / "plots")

    def command(
        experiment: sweep_train.Experiment,
        sweep: str,
        setting: str,
        train_policies: bool,
        device: str,
    ) -> list[str]:
        """The setting's process with the same folders as this one."""
        code = "\n".join(
            [
                "import logging",
                "from pathlib import Path",
                "from crazyflow_experiments.vision_obstacles.rl import policy, sweep_train",
                f"policy.MODEL_DIR = Path({str(root / 'saves')!r})",
                f"policy.RECORDINGS_DIR = Path({str(root / 'results')!r})",
                "logging.basicConfig(level=logging.INFO)",
                "from crazyflow_experiments.safe_reach.sweep_train import work",
                f"work({sweep!r}, {setting!r}, {train_policies}, {device!r}, "
                "experiment=sweep_train.VISION_RL)",
            ]
        )
        return [sys.executable, "-c", code]

    patch.setattr(sweep_train, "worker_command", command)
    with open(root / "smoke.toml", "w") as f:
        toml.dump(_unflatten(SMOKE), f)
    path = root / "tiny.toml"
    path.write_text(SWEEP.format(smoke=root / "smoke.toml"))
    sweep_train.run(path, device="cpu", experiment=VISION_RL)
    yield path
    patch.undo()


def test_sweep_trains_every_setting_into_the_folders_of_its_actor(finished: Path):
    definition = sweep_train.load_sweep(finished, experiment=VISION_RL)
    table = sweep_train.run_table(definition)
    assert table == {
        "base": "state/sweeps/tiny/base",
        "heading_w0.3": "state/sweeps/tiny/heading_w0.3",
    }
    for setting in definition.settings:
        assert sweep_train.missing(definition, setting) == ([], [])
    # The settings resolve as <sweep>/<setting> wherever a run is loaded, e.g. as an expert
    config, _, _ = policy.load_policy("tiny/heading_w0.3", 0, actor="state")
    assert config.reward.heading.weight == 0.3


def test_results_hold_every_episode_seed_and_the_vision_metrics(finished: Path):
    definition = sweep_train.load_sweep(finished, experiment=VISION_RL)
    rows = pl.read_csv(definition.folder / "results.csv")
    assert rows.height == 2 * 2  # Settings times episode seeds
    assert {"crashed", "success", "heading mean", "std_yaw", "train_time"} <= set(rows.columns)
    readme = (definition.folder / "README.md").read_text()
    assert "vision_obstacles/rl/sweep_train.py" in readme and "Success [%]" in readme


def test_status_and_report(finished: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger=sweep_train.__name__)
    sweep_train.status(finished, experiment=VISION_RL)
    assert "done" in caplog.text
    sweep_train.report(finished, plot="eval/return", experiment=VISION_RL)
    assert "heading_w0.3" in caplog.text
