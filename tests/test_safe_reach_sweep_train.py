"""Run small training sweeps and check their definition, processes, results and resumption."""

from __future__ import annotations

import logging
import re
import sys
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

import polars as pl  # noqa: E402
import toml  # noqa: E402

from crazyflow_experiments.safe_reach import runs, sweep_train, train  # noqa: E402
from crazyflow_experiments.safe_reach.config import _unflatten  # noqa: E402
from crazyflow_experiments.safe_reach.policy import load_checkpoint  # noqa: E402
from tests.test_safe_reach_train import SMOKE  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

SWEEP = """
[sweep]
seeds = [0, 1]
publish = {publish}
wandb_offline = {offline}
overlays = ["{smoke}"]
reference = "baseline"

[evaluate]
checkpoint = "final"
episode_seeds = [3, 4]
n_episodes = 16

[evaluate.conditions.none]
overrides = {{ "filter.enabled" = false }}

[settings.baseline]
{grid}
"""
GRID = '[grids.crash]\noverrides = { "reward.crash" = [-10.0] }'
SETTINGS = ("baseline", "crash_crash-10")


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Redirect saves, results and plots into a temporary folder, in the setting processes too."""
    root = tmp_path_factory.mktemp("safe_reach_sweep_train")
    patch = pytest.MonkeyPatch()
    for module in (runs, train):
        patch.setattr(module, "MODEL_DIR", root / "saves", raising=False)
    patch.setattr(runs, "RECORDINGS_DIR", root / "results")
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
                "from crazyflow_experiments.safe_reach import runs, sweep_train, train",
                f"runs.MODEL_DIR = train.MODEL_DIR = Path({str(root / 'saves')!r})",
                f"runs.RECORDINGS_DIR = Path({str(root / 'results')!r})",
                "logging.basicConfig(level=logging.INFO)",
                f"sweep_train.work({sweep!r}, {setting!r}, {train_policies}, {device!r})",
            ]
        )
        return [sys.executable, "-c", code]

    patch.setattr(sweep_train, "worker_command", command)
    # The smoke settings as an overlay every setting of the test sweeps starts from
    with open(root / "smoke.toml", "w") as f:
        toml.dump(_unflatten(SMOKE), f)
    yield root
    patch.undo()


def _write_sweep(
    folder: Path,
    name: str,
    root: Path,
    publish: bool = False,
    offline: bool = False,
    grid: str = "",
) -> Path:
    """Write a sweep file of the smoke settings and return its path."""
    path = folder / f"{name}.toml"
    text = SWEEP.format(
        publish=str(publish).lower(),
        offline=str(offline).lower(),
        smoke=root / "smoke.toml",
        grid=grid,
    )
    path.write_text(text)
    return path


@pytest.fixture(scope="module")
def finished(folders: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """An unpublished sweep of two settings, trained and evaluated by two processes at a time."""
    path = _write_sweep(tmp_path_factory.mktemp("definitions"), "tiny", folders, grid=GRID)
    sweep_train.run(path, workers=2, device="cpu")
    return path


def test_grids_expand_into_named_settings(tmp_path: Path):
    (tmp_path / "smoke.toml").write_text("")  # An overlay that changes nothing
    grid = '[grids.g]\noverrides = { "reward.crash" = [-1.0, -2.5], "ppo.gamma" = [0.98, 0.99] }'
    grid += '\nlabels = { "ppo.gamma" = "gam" }'
    definition = sweep_train.load_sweep(_write_sweep(tmp_path, "grid", tmp_path, grid=grid))
    assert definition.name == "grid"
    assert list(definition.settings) == [
        "baseline",
        "g_crash-1_gam0.98",
        "g_crash-1_gam0.99",
        "g_crash-2.5_gam0.98",
        "g_crash-2.5_gam0.99",
    ]
    overrides = definition.settings["g_crash-2.5_gam0.99"].overrides
    assert overrides == {"reward.crash": -2.5, "ppo.gamma": 0.99}
    assert definition.config("g_crash-1_gam0.99").ppo.gamma == 0.99


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (
            ("wandb_offline = false", "wandb_offline = true", "publish = false", "publish = true"),
            "published sweep",
        ),
        (('"filter.enabled" = false', "filter.enabled = false"), "quoted dotted keys"),
        (('reference = "baseline"', 'reference = "other"'), "not a setting"),
        (('"filter.enabled" = false', '"filter.enabeld" = false'), "Unknown keys"),
        (("[settings.baseline]", "[setting.baseline]"), "Unknown tables"),
        (("[settings.baseline]", '[settings.baseline]\noverlays = "nominal"'), "array of overlay"),
        (("[settings.baseline]", '[grids.g]\noverrides = { "reward.crash" = -1.0 }'), "array of"),
    ],
)
def test_invalid_sweep_files_raise(tmp_path: Path, change: tuple[str, ...], match: str):
    path = _write_sweep(tmp_path, "bad", tmp_path)
    (tmp_path / "smoke.toml").write_text("")
    text = path.read_text()
    for old, new in zip(change[::2], change[1::2]):
        text = text.replace(old, new)
    path.write_text(text)
    with pytest.raises((ValueError, TypeError), match=match):
        sweep_train.load_sweep(path)


def test_unpublished_sweep_trains_and_evaluates_every_setting(finished: Path, folders: Path):
    definition = sweep_train.load_sweep(finished)
    table = sweep_train.run_table(definition)
    assert table == {s: f"sweeps/tiny/{s}" for s in SETTINGS}
    for setting in SETTINGS:
        for seed in (0, 1):
            assert (folders / "saves" / "sweeps" / "tiny" / setting / f"s{seed}.ckpt").is_file()
        assert (definition.folder / setting / "log.txt").is_file()
        assert sweep_train.missing(definition, setting) == ([], [])
    # The settings are found by the sweep and their name, as evaluation and simulation take them
    assert runs.find_run("tiny/crash_crash-10") == "sweeps/tiny/crash_crash-10"
    config, checkpoint = load_checkpoint("tiny/crash_crash-10", seed=1)
    assert config.reward.crash == -10.0 and checkpoint["seed"] == 1
    rows = pl.read_csv(definition.folder / "results.csv")
    assert rows.height == 2 * 2 * 2  # Settings x seeds x episode seeds
    assert set(rows["setting"]) == set(SETTINGS) and set(rows["condition"]) == {"none"}
    assert "filter.enabled" not in rows.columns  # The condition's definition is not a result
    mean = pl.read_csv(definition.folder / "results_mean.csv")
    assert mean.height == 2 and mean["evaluations"].to_list() == [4, 4]
    assert {"crash_s0", "crash_s1", "reach_s0", "crash_spread"} <= set(mean.columns)
    assert (mean["train_time"] > 0).all() and (mean["std_roll"] > 0).all()
    readme = (definition.folder / "README.md").read_text()
    assert "## Results: none" in readme and "`reward.crash` -10" in readme
    assert readme.rstrip().endswith("## Learnings\n\nOpen.")
    assert (definition.folder / "sweep.toml").read_text() == finished.read_text()
    assert (definition.folder / "sweep.log").is_file()


def test_training_writes_a_history_of_every_seed(finished: Path):
    definition = sweep_train.load_sweep(finished)
    history = pl.read_parquet(definition.folder / "baseline" / "train_s1.parquet")
    assert history.height == 4  # Iterations of the smoke training
    assert history["step"].is_sorted() and history["time"].is_sorted()
    assert {"policy/std_roll", "reward/goal", "episode/count", "eval/reach_rate"} <= set(
        history.columns
    )
    assert history["eval/reach_rate"].drop_nulls().len() == 2  # After each of the two chunks
    assert history["policy/std_roll"].dtype == pl.Float32


def test_status_and_report(finished: Path, folders: Path, caplog: pytest.LogCaptureFixture):
    caplog.set_level(logging.INFO, logger=sweep_train.__name__)
    sweep_train.status(finished)
    assert len(re.findall(r"\| done +\|", caplog.text)) == 2
    sweep_train.report(finished, sort="reach_rate", descending=True, plot="policy/std_roll")
    assert "tiny, none:" in caplog.text and re.search(r"\| +ref \|", caplog.text)
    assert (folders / "plots" / "safe_reach" / "sweeps" / "tiny" / "policy_std_roll.png").is_file()


def test_result_tables_keep_the_order_of_the_definition(finished: Path):
    definition = sweep_train.load_sweep(finished)
    mean = pl.read_csv(definition.folder / "results_mean.csv")
    for rows in (mean, mean.reverse()):  # Whatever order the settings finished in
        lines = sweep_train.results_table(definition, rows, "none")
        assert [line.split("|")[1].strip() for line in lines[2:]] == list(SETTINGS)
    lines = sweep_train.results_table(definition, mean, "none", sort="crash_rate")
    names = [line.split("|")[1].strip() for line in lines[2:]]
    crash = dict(zip(mean["setting"], mean["crash_rate"]))
    assert [crash[name] for name in names] == sorted(crash.values())


def test_interrupted_sweep_continues_without_training_again(finished: Path):
    definition = sweep_train.load_sweep(finished)
    path = sweep_train.rows_path(definition, "baseline")
    rows = pl.read_parquet(path)
    rows.filter(pl.col("seed") == 0).write_parquet(path)  # Seed 1 was not evaluated
    checkpoint = runs.checkpoint_path("sweeps/tiny/baseline", 1)
    trained_at = checkpoint.stat().st_mtime
    assert sweep_train.missing(definition, "baseline") == ([], [("none", 1)])
    sweep_train.run(finished, device="cpu")
    assert sweep_train.missing(definition, "baseline") == ([], [])
    assert checkpoint.stat().st_mtime == trained_at
    assert pl.read_parquet(path).height == rows.height


def test_added_condition_is_evaluated_without_training(finished: Path):
    with open(finished, "a") as f:
        f.write('\n[evaluate.conditions.O3]\noverlays = ["filter_o3"]\n')
    checkpoint = runs.checkpoint_path("sweeps/tiny/crash_crash-10", 0)
    trained_at = checkpoint.stat().st_mtime
    sweep_train.evaluate(finished, device="cpu")
    definition = sweep_train.load_sweep(finished)
    rows = pl.read_csv(definition.folder / "results.csv")
    assert rows.height == 2 * 2 * 2 * 2  # Two conditions now
    o3 = rows.filter(pl.col("condition") == "O3")
    assert o3.height == 8 and o3["filter_acting"].is_not_null().all()
    assert checkpoint.stat().st_mtime == trained_at
    assert "## Results: O3" in (definition.folder / "README.md").read_text()


def test_learnings_survive_the_regeneration_of_the_readme(finished: Path):
    definition = sweep_train.load_sweep(finished)
    path = definition.folder / "README.md"
    path.write_text(path.read_text().replace("Open.", "The crash penalty helps."))
    sweep_train.write_outputs(definition)
    text = path.read_text()
    assert "The crash penalty helps." in text and "Open." not in text
    assert text.count("## Learnings") == 1 and "## Results: none" in text


def test_changes_to_parts_with_results_raise(finished: Path, tmp_path: Path):
    changes = [
        ("[settings.baseline]", '[settings.baseline]\noverrides = { "reward.crash" = -3.0 }'),
        ("seeds = [0, 1]", "seeds = [0, 1, 2]"),
        ("n_episodes = 16", "n_episodes = 32"),
        ('overlays = ["filter_o3"]', 'overlays = ["filter_o3a"]'),
    ]
    for old, new in changes:
        changed = tmp_path / finished.name  # Same name, so it is checked against the sweep's folder
        changed.write_text(finished.read_text().replace(old, new))
        with pytest.raises(ValueError, match="changed since"):
            sweep_train.run(changed, dry_run=True)
    # A new setting may be added
    changed.write_text(finished.read_text() + '\n[settings.new]\noverlays = ["nominal"]\n')
    sweep_train.run(changed, dry_run=True)


@pytest.mark.parametrize("publish", [True, False])
def test_wandb_follows_publish_and_offline(
    folders: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, publish: bool
):
    name = "pub" if publish else "offline"
    path = _write_sweep(tmp_path, name, folders, publish=publish, offline=not publish)
    path.write_text(path.read_text().replace("seeds = [0, 1]", "seeds = [0]"))
    definition = sweep_train.load_sweep(path)
    calls = []
    original = train.main

    def recording(**kwargs: object) -> str:
        """Record the training call and train without wandb."""
        calls.append(kwargs)
        return original(**(kwargs | {"wandb_enabled": False}))

    monkeypatch.setattr(train, "main", recording)
    sweep_train._freeze(definition, path)
    run = sweep_train.claim(definition, "baseline")
    sweep_train.work(name, "baseline", device="cpu")
    kwargs = calls[0]
    assert kwargs["wandb_enabled"] and kwargs["tags"] == (f"sweep:{name}",)
    assert kwargs["run"] == run and kwargs["seeds"] == [0]
    if publish:  # A run of its own number in the usual folder, wandb online
        assert runs.RUN_ID.fullmatch(run) and run.endswith("_pub_baseline")
        assert runs.find_run(run.split("_")[0]) == run
        assert not kwargs["wandb_offline"] and kwargs["wandb_dir"] is None
    else:  # The sweep's folder, offline wandb runs next to its results
        assert run == "sweeps/offline/baseline"
        assert kwargs["wandb_offline"] and kwargs["wandb_dir"] == definition.folder
    assert runs.find_run(f"{name}/baseline") == run
    assert (runs.results_dir(run) / "train_s0.parquet").is_file()
    assert sweep_train.missing(definition, "baseline") == ([], [])
