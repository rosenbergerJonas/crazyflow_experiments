"""Train and evaluate a sweep of settings defined in a TOML file.

A sweep file in `sweeps/`, e.g. `sweeps/example.toml`, holds four kinds of tables:

- `[sweep]`: the training seeds, whether the sweep is published, whether an unpublished sweep logs
  offline wandb runs, overlays applied to every setting and the reference setting that the results
  are compared with.
- `[evaluate]`: the checkpoint that is evaluated, the episodes and episode seeds, and the conditions
  every policy is evaluated under, `[evaluate.conditions.<name>]` with overlays and overrides.
- `[settings.<name>]`: one setting, its overlays and overrides of `config.toml`.
- `[grids.<name>]`: one setting per combination of the override values it lists, named after the
  grid and the values, e.g. `crash_x_velocity_crash-100_weight2`.

Overrides take quoted dotted keys, e.g. `overrides = { "reward.crash" = -100.0 }`.

A published sweep trains every setting as a run of its own, with the next free run number, e.g.
`021_example_crash100`, its checkpoints in their usual folder and wandb online, tagged with the
sweep. An unpublished sweep trains into `saves/safe_reach/sweeps/<sweep>/<setting>/`, without wandb
or with offline wandb runs in the sweep's results folder, which `wandb sync` uploads later. Either
way `runs.toml` in the results folder lists the run of every setting, and evaluation and simulation
find it as `<sweep>/<setting>`.

Every setting trains and is evaluated in a process of its own, since one process would keep the
compiled programs of all settings in memory. A setting counts as trained when the final checkpoints
of all seeds exist, and as evaluated under a condition when its rows are written, so an interrupted
sweep continues where it stopped. Settings and conditions can be added to the file later. Those
that already have results must not change, and neither must `[sweep]` and `[evaluate]`.

The results folder `results/safe_reach/sweeps/<sweep>/` holds:
- the definition as it ran, `sweep.toml`;
- one row per setting, condition, seed and episode seed, `results.csv`;
- their means with the crash and reach rate of every seed, `results_mean.csv`;
- a `README.md` with the setup, the settings and the result tables. It is regenerated after every
  setting and keeps its section `## Learnings`. Its tables list the settings in the order of the
  definition, the settings of a grid one below the other in the order of their values.

Every setting's own folder holds its rows and the log of its process.

The sweeps of other experiments run on this module too: an `Experiment` tells it how that
experiment configures, numbers, trains and evaluates its runs and which columns its result tables
show, and the experiment's own `sweep_train.py` passes it to the commands here, as
`vision_obstacles/rl/sweep_train.py` does. Without one the commands run safe_reach's sweeps.

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py run <sweep>
        [--dry_run] [--workers 1]
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py status <sweep>
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py report <sweep>
        [--condition <name>] [--sort <column>] [--descending] [--plot policy/std_roll]
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py evaluate <sweep>
`evaluate` evaluates the trained settings under conditions added since, without training.
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported
# This process only validates configurations, the GPU memory belongs to the processes it starts
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import functools
import itertools
import logging
import re
import shutil
import subprocess
import sys
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ClassVar, Literal, override

import fire
import matplotlib.pyplot as plt
import numpy as np
import polars as pl
import toml

from crazyflow_experiments.safe_reach import runs, train
from crazyflow_experiments.safe_reach.config import load_config, parse
from crazyflow_experiments.safe_reach.config import override as override_config
from crazyflow_experiments.safe_reach.policy import load_checkpoint
from crazyflow_experiments.safe_reach.ppo import ACTION_NAMES
from crazyflow_experiments.safe_reach.sweep import evaluate_points
from crazyflow_experiments.utils.paths import PLOTS_DIR

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from crazyflow_experiments.safe_reach.config import Config

logger = logging.getLogger(__name__)

LEARNINGS = "## Learnings"


# region Experiments
@dataclass(frozen=True)
class Column:
    """A column of the result tables: a mean of the evaluation rows, scaled and rounded."""

    header: str
    key: str
    """Column of the evaluation rows."""
    scale: float = 1.0
    digits: int = 2
    optional: bool = False
    """Shown only where some setting has a value, e.g. the filter activity."""


class Experiment(ABC):
    """What a sweep needs of an experiment: its configuration, runs, training and evaluation.

    A run is identified by the string `new_run` or `sweep_run` returns, which the sweep stores in
    `runs.toml` and hands back to the other methods.
    """

    name: ClassVar[str]
    """Folder of the experiment below the package, e.g. `safe_reach`, also of its plots."""
    script: ClassVar[Path]
    """The experiment's sweep script, which runs the `work` of every setting in its process."""
    crash: ClassVar[str]
    """Column of the evaluation rows with the crash rate, compared with the reference."""
    reach: ClassVar[str]
    """Column with the rate of reaching the goal, listed per seed in `results_mean.csv`."""
    columns: ClassVar[tuple[Column, ...]]
    """Columns of the result tables between the crash rates and the training time."""
    outcome: ClassVar[tuple[Column, ...]]
    """Columns logged with the crash rate when a setting finishes."""
    seconds: ClassVar[tuple[float, float, float]]
    """Durations for the estimate of a dry run: environments and compilation of a training call,
    the training of one seed, and one evaluation of a seed under a condition."""

    @property
    def sweep_files(self) -> Path:
        """Folder of the sweep files, `sweeps/` next to the script."""
        return self.script.parent / "sweeps"

    @abstractmethod
    def sweep_dir(self, sweep: str) -> Path:
        """Results folder of a sweep."""

    @abstractmethod
    def load_config(self, overlays: Sequence[str], overrides: Mapping[str, Any]) -> Any:
        """Training configuration with overlays and dotted overrides; it has a `flat()`."""

    @abstractmethod
    def change_config(
        self, config: Any, overrides: Mapping[str, Any], overlays: Sequence[str]
    ) -> Any:
        """A configuration with overlays and then dotted overrides applied."""

    @abstractmethod
    def new_run(self, config: Any, name: str) -> str:
        """Claim a numbered run for a setting of a published sweep."""

    @abstractmethod
    def sweep_run(self, config: Any, sweep: str, setting: str) -> str:
        """Create the run of a setting of an unpublished sweep, in a folder of the sweep."""

    @abstractmethod
    def checkpoint_path(self, run: str, seed: int) -> Path:
        """Final checkpoint of one seed, which marks the seed as trained."""

    @abstractmethod
    def history_path(self, run: str, seed: int) -> Path:
        """Training history of one seed, with the columns `step` and `time`."""

    @abstractmethod
    def train(
        self,
        run: str,
        overlays: Sequence[str],
        seeds: Sequence[int],
        wandb_enabled: bool,
        wandb_offline: bool,
        wandb_dir: Path | None,
        tags: Sequence[str],
        overrides: Mapping[str, Any],
    ) -> None:
        """Train seeds of a setting into its existing run."""

    @abstractmethod
    def evaluate(
        self, run: str, variant: Variant, seed: int, options: EvaluateOptions, device: str
    ) -> list[dict[str, Any]]:
        """Evaluate one seed under a condition, one row per episode seed.

        Every row holds `run`, `seed`, `episode_seed` and `episodes` and the metrics.
        """

    @abstractmethod
    def load_checkpoint(self, run: str, seed: int, best: bool) -> tuple[Any, dict]:
        """Training configuration and checkpoint of one seed."""


class SafeReach(Experiment):
    """The safe reach runs: `config.toml` of this folder, `runs.py`, `train.py`, `sweep.py`."""

    name = "safe_reach"
    script = Path(__file__)
    crash, reach = "crash_rate", "reach_rate"
    columns = (
        Column("Reach [%]", "reach_rate", 100, 1),
        Column("t [s]", "reach_time_median", 1, 2),
        Column("Tilt p99 [°]", "max_tilt_deg_p99", 1, 0),
        Column("Speed p99 [m/s]", "max_speed_p99", 1, 2),
        Column("Std roll", "std_roll", 1, 3),
        Column("Std thrust", "std_thrust", 1, 3),
        Column("Acting [%]", "filter_acting", 100, 1, optional=True),
    )
    outcome = (Column("reach [%]", "reach_rate", 100, 1), Column("t [s]", "reach_time_median"))
    # On the laptop GPU, with seeds of 60 M steps
    seconds = (12.0, 40.0, 4.0)

    @override
    def sweep_dir(self, sweep: str) -> Path:
        return runs.sweep_dir(sweep)

    @override
    def load_config(self, overlays: Sequence[str], overrides: Mapping[str, Any]) -> Config:
        return load_config(overlays, overrides)

    @override
    def change_config(
        self, config: Config, overrides: Mapping[str, Any], overlays: Sequence[str]
    ) -> Config:
        return override_config(config, overrides, overlays)

    @override
    def new_run(self, config: Config, name: str) -> str:
        return runs.new_run(name)

    @override
    def sweep_run(self, config: Config, sweep: str, setting: str) -> str:
        run = runs.sweep_run(sweep, setting)
        (runs.MODEL_DIR / run).mkdir(parents=True, exist_ok=True)
        return run

    @override
    def checkpoint_path(self, run: str, seed: int) -> Path:
        return runs.checkpoint_path(run, seed)

    @override
    def history_path(self, run: str, seed: int) -> Path:
        return runs.results_dir(run) / f"train_s{seed}.parquet"

    @override
    def train(
        self,
        run: str,
        overlays: Sequence[str],
        seeds: Sequence[int],
        wandb_enabled: bool,
        wandb_offline: bool,
        wandb_dir: Path | None,
        tags: Sequence[str],
        overrides: Mapping[str, Any],
    ) -> None:
        train.main(
            run=run,
            overlays=overlays,
            seeds=seeds,
            wandb_enabled=wandb_enabled,
            wandb_offline=wandb_offline,
            wandb_dir=wandb_dir,
            tags=tags,
            **overrides,
        )

    @override
    def evaluate(
        self, run: str, variant: Variant, seed: int, options: EvaluateOptions, device: str
    ) -> list[dict[str, Any]]:
        best = options.checkpoint == "best"
        return evaluate_points(
            run,
            [variant.overrides],
            seed,
            best,
            variant.overlays,
            options.episode_seeds,
            options.n_episodes,
            device,
        )

    @override
    def load_checkpoint(self, run: str, seed: int, best: bool) -> tuple[Config, dict]:
        return load_checkpoint(run, seed, best)


SAFE_REACH = SafeReach()


# region Definition
@dataclass(frozen=True)
class SweepOptions:
    """The `[sweep]` table."""

    seeds: tuple[int, ...]
    """Training seeds of every setting."""
    publish: bool
    """Train every setting as a run of its own number, with wandb online."""
    wandb_offline: bool
    """Log offline wandb runs into the sweep's results folder, only without `publish`."""
    overlays: tuple[str, ...]
    """Overlays applied to every setting, before its own."""
    reference: str
    """Setting the results are compared with."""

    def __post_init__(self) -> None:
        """Check the seeds and that the wandb modes do not contradict each other."""
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError(f"sweep.seeds must be distinct and not empty, got {self.seeds}")
        if self.publish and self.wandb_offline:
            raise ValueError("A published sweep logs to wandb online, set wandb_offline false")


@dataclass(frozen=True)
class EvaluateOptions:
    """The `[evaluate]` table without its conditions."""

    checkpoint: Literal["final", "best"]
    """Checkpoint evaluated, the final one or the one with the best evaluation during training."""
    episode_seeds: tuple[int, ...]
    """Seeds of the episode layouts, every seed is evaluated on each."""
    n_episodes: int
    """Episodes per evaluation."""


@dataclass(frozen=True)
class Variant:
    """Overlays and dotted overrides of a configuration, of a setting or an evaluation condition."""

    overlays: tuple[str, ...] = ()
    overrides: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Sweep:
    """A sweep: its options, evaluation conditions and settings, with the grids expanded."""

    name: str
    options: SweepOptions
    evaluate: EvaluateOptions
    conditions: dict[str, Variant]
    settings: dict[str, Variant]
    experiment: Experiment

    @property
    def folder(self) -> Path:
        """Results folder of the sweep."""
        return self.experiment.sweep_dir(self.name)

    def overlays(self, setting: str) -> tuple[str, ...]:
        """Overlays of a setting, those of the sweep first."""
        return self.options.overlays + self.settings[setting].overlays

    def config(self, setting: str) -> Any:
        """Training configuration of a setting."""
        return self.experiment.load_config(self.overlays(setting), self.settings[setting].overrides)


def sweep_file(sweep: str | Path, experiment: Experiment = SAFE_REACH) -> Path:
    """Locate a sweep by its name in the experiment's `sweeps/` or by the path to a TOML file."""
    path = Path(sweep)
    if path.suffix != ".toml":
        path = experiment.sweep_files / f"{sweep}.toml"
    if not path.is_file():
        raise FileNotFoundError(f"No sweep file at {path}")
    return path


def load_sweep(
    sweep: str | Path, name: str | None = None, experiment: Experiment = SAFE_REACH
) -> Sweep:
    """Read a sweep file and check every setting and condition by building its configuration.

    Args:
        sweep: Name of the sweep in the experiment's `sweeps/` or path to its file.
        name: Name of the sweep, the file's stem by default.
        experiment: Experiment the sweep trains.

    Returns:
        The sweep.
    """
    path = sweep_file(sweep, experiment)
    name = path.stem if name is None else name
    table = toml.load(path)
    if unknown := sorted(set(table) - {"sweep", "evaluate", "settings", "grids"}):
        raise ValueError(f"Unknown tables {unknown} in {path}")
    if missing := [t for t in ("sweep", "evaluate") if t not in table]:
        raise ValueError(f"{path} has no table {missing}")
    options = parse(SweepOptions, table["sweep"], "sweep")
    evaluation = dict(table["evaluate"])
    conditions = evaluation.pop("conditions", {})
    evaluate = parse(EvaluateOptions, evaluation, "evaluate")
    if not conditions:
        raise ValueError(f"{path} defines no [evaluate.conditions.<name>]")
    conditions = {c: _variant(t, f"evaluate.conditions.{c}") for c, t in conditions.items()}
    settings = {s: _variant(t, f"settings.{s}") for s, t in table.get("settings", {}).items()}
    for grid, grid_table in table.get("grids", {}).items():
        for setting, variant in _grid(grid, grid_table, f"grids.{grid}").items():
            if setting in settings:
                raise ValueError(f"Setting {setting!r} of grids.{grid} is defined twice")
            settings[setting] = variant
    for label in (name, *settings, *conditions):
        if not re.fullmatch(runs.RUN_NAME, label):
            raise ValueError(f"Names consist of letters, digits, '_', '.' and '-', got {label!r}")
    if options.reference not in settings:
        raise ValueError(f"sweep.reference {options.reference!r} is not a setting of {path}")
    definition = Sweep(name, options, evaluate, conditions, settings, experiment)
    reference = definition.config(options.reference)
    for setting in settings:
        definition.config(setting)  # Raises for unknown overlays, keys and values
    for condition in conditions.values():
        experiment.change_config(reference, condition.overrides, condition.overlays)
    return definition


def _variant(table: Any, key: str, extra: Sequence[str] = ()) -> Variant:
    """Read the overlays and overrides of a setting or condition."""
    if not isinstance(table, dict):
        raise TypeError(f"{key} must be a table, got {table!r}")
    if unknown := sorted(set(table) - {"overlays", "overrides", *extra}):
        raise ValueError(f"Unknown keys {unknown} in {key}, it takes overlays and overrides")
    overlays = table.get("overlays", [])
    if not isinstance(overlays, list) or not all(isinstance(o, str) for o in overlays):
        raise TypeError(f"{key}.overlays must be an array of overlay names, got {overlays!r}")
    overrides = table.get("overrides", {})
    if not isinstance(overrides, dict):
        raise TypeError(f"{key}.overrides must be a table, got {overrides!r}")
    for dotted, value in overrides.items():
        if isinstance(value, dict):
            raise ValueError(
                f"{key}.overrides takes quoted dotted keys, e.g. "
                f'{{ "{dotted}.<key>" = <value> }}, got the table {dotted!r}'
            )
    return Variant(tuple(overlays), dict(overrides))


def _grid(name: str, table: Mapping[str, Any], key: str) -> dict[str, Variant]:
    """Expand a grid into one setting per combination of its override values.

    The setting's name joins the grid's name with a label and the value of every key, the label
    being the last part of the key unless `labels` names another one.
    """
    base = _variant(table, key, extra=("labels",))
    axes, labels = base.overrides, table.get("labels", {})
    if not axes:
        raise ValueError(f"{key}.overrides lists no values")
    for dotted, values in axes.items():
        if not isinstance(values, list) or not values:
            raise TypeError(f"{key}.overrides.{dotted} must be an array of values, got {values!r}")
    if unknown := sorted(set(labels) - set(axes)):
        raise ValueError(f"{key}.labels names keys {unknown} the grid does not vary")
    settings = {}
    for values in itertools.product(*axes.values()):
        parts = [
            f"{labels.get(dotted, dotted.rsplit('.', 1)[-1])}{_label(value)}"
            for dotted, value in zip(axes, values)
        ]
        settings["_".join([name, *parts])] = Variant(base.overlays, dict(zip(axes, values)))
    return settings


def _label(value: Any) -> str:
    """Short form of a value in a setting's name, e.g. 2 for 2.0."""
    if isinstance(value, float):
        return f"{value:g}"
    if isinstance(value, (list, tuple)):
        return "-".join(_label(v) for v in value)
    return str(value)


# region State
def run_table(sweep: Sweep) -> dict[str, str]:
    """Run ID of every setting that started, from `runs.toml`."""
    path = sweep.folder / "runs.toml"
    return toml.load(path) if path.is_file() else {}


def claim(sweep: Sweep, setting: str) -> str:
    """The run of a setting, claimed and entered into `runs.toml` when the setting first starts."""
    table = run_table(sweep)
    if setting in table:
        return table[setting]
    config, experiment = sweep.config(setting), sweep.experiment
    if sweep.options.publish:
        run = experiment.new_run(config, f"{sweep.name}_{setting}")
    else:
        run = experiment.sweep_run(config, sweep.name, setting)
    sweep.folder.mkdir(parents=True, exist_ok=True)
    with open(sweep.folder / "runs.toml", "w") as f:
        toml.dump(table | {setting: run}, f)
    return run


def rows_path(sweep: Sweep, setting: str) -> Path:
    """Evaluation rows of one setting."""
    return sweep.folder / setting / "eval.parquet"


def trained(sweep: Sweep, setting: str) -> list[int]:
    """Seeds of a setting whose final checkpoint exists."""
    run = run_table(sweep).get(setting)
    if run is None:
        return []
    return [s for s in sweep.options.seeds if sweep.experiment.checkpoint_path(run, s).is_file()]


def evaluated(sweep: Sweep, setting: str) -> set[tuple[str, int]]:
    """Conditions and seeds of a setting that are evaluated on every episode seed."""
    path = rows_path(sweep, setting)
    if not path.is_file():
        return set()
    rows = pl.read_parquet(path, columns=["condition", "seed", "episode_seed"])
    done = rows.group_by("condition", "seed").agg(pl.col("episode_seed"))
    episode_seeds = set(sweep.evaluate.episode_seeds)
    return {
        (row["condition"], row["seed"])
        for row in done.iter_rows(named=True)
        if episode_seeds <= set(row["episode_seed"])
    }


def missing(sweep: Sweep, setting: str) -> tuple[list[int], list[tuple[str, int]]]:
    """Seeds of a setting still to train and conditions and seeds still to evaluate."""
    done = evaluated(sweep, setting)
    trained_seeds = set(trained(sweep, setting))
    seeds = [s for s in sweep.options.seeds if s not in trained_seeds]
    pairs = itertools.product(sweep.conditions, sweep.options.seeds)
    return seeds, [pair for pair in pairs if pair not in done]


def check_unchanged(sweep: Sweep) -> None:
    """Raise if a part of the sweep that already has results differs from the version that ran."""
    path = sweep.folder / "sweep.toml"
    if not path.is_file():
        return
    frozen = load_sweep(path, sweep.name, sweep.experiment)
    if (sweep.options, sweep.evaluate) != (frozen.options, frozen.evaluate):
        raise ValueError(
            f"[sweep] or [evaluate] of {sweep.name} changed since it started, which would mix "
            f"results of different setups. Start a new sweep instead, the old one is {path}"
        )
    for setting in run_table(sweep):
        old, new = frozen.settings.get(setting), sweep.settings.get(setting)
        if old is not None and new is not None and old != new:
            raise ValueError(f"Setting {setting!r} changed since it started: {old} -> {new}")
    rows = collect(frozen)
    for condition in set(rows["condition"]) if rows.height else ():
        old, new = frozen.conditions.get(condition), sweep.conditions.get(condition)
        if old is not None and new is not None and old != new:
            raise ValueError(f"Condition {condition!r} changed since evaluated: {old} -> {new}")


# region Work of one setting
def work(
    sweep: str,
    setting: str,
    train_policies: bool = True,
    device: str = "gpu",
    experiment: Experiment = SAFE_REACH,
) -> None:
    """Train the missing seeds of one setting and evaluate the missing conditions.

    Runs in a process of its own, started by `run` or `evaluate`, on the definition the sweep
    froze when it started.

    Args:
        sweep: Name of the sweep.
        setting: Name of the setting.
        train_policies: Train missing seeds, otherwise only evaluate trained ones.
        device: Device of the evaluations.
        experiment: Experiment the sweep trains.
    """
    definition = load_sweep(experiment.sweep_dir(sweep) / "sweep.toml", sweep, experiment)
    options, run = definition.options, run_table(definition)[setting]
    seeds, evaluations = missing(definition, setting)
    if seeds and train_policies:
        experiment.train(
            run,
            definition.overlays(setting),
            seeds,
            wandb_enabled=options.publish or options.wandb_offline,
            wandb_offline=options.wandb_offline,
            wandb_dir=definition.folder if options.wandb_offline else None,
            tags=(f"sweep:{sweep}",),
            overrides=definition.settings[setting].overrides,
        )
    trained_seeds = set(trained(definition, setting))
    for condition, seed in evaluations:
        if seed in trained_seeds:
            rows = evaluate_condition(definition, setting, run, condition, seed, device)
            append_rows(rows_path(definition, setting), rows)


def evaluate_condition(
    sweep: Sweep, setting: str, run: str, condition: str, seed: int, device: str
) -> list[dict[str, Any]]:
    """Evaluate one seed of a setting under a condition on every episode seed.

    The rows hold the evaluation summary, the exploration std of every action dimension of the
    checkpoint, floored at `ppo.min_std` as in training, and the training time of the seed.
    """
    variant, options, experiment = sweep.conditions[condition], sweep.evaluate, sweep.experiment
    rows = experiment.evaluate(run, variant, seed, options, device)
    config, checkpoint = experiment.load_checkpoint(run, seed, options.checkpoint == "best")
    logstd = np.asarray(checkpoint["actor"]["params"]["actor_logstd"]).reshape(-1)
    std = np.maximum(np.exp(logstd), config.ppo.min_std)
    extra = {
        "setting": setting,
        "condition": condition,
        "train_time": train_time(experiment, run, seed),
    }
    extra |= {f"std_{name}": float(s) for name, s in zip(ACTION_NAMES, std)}
    # The condition's overrides are its definition, not results
    return [extra | {k: v for k, v in row.items() if k not in variant.overrides} for row in rows]


def train_time(experiment: Experiment, run: str, seed: int) -> float:
    """Wall time of the training of one seed, from its history, NaN without one."""
    path = experiment.history_path(run, seed)
    if not path.is_file():
        return float("nan")
    return float(pl.read_parquet(path, columns=["time"])["time"][-1])


def append_rows(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Add rows to a setting's rows file, keeping the rows already there."""
    frame = pl.DataFrame(rows, infer_schema_length=None)
    if path.is_file():
        frame = pl.concat([pl.read_parquet(path), frame], how="diagonal_relaxed")
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.write_parquet(path)


# region Running
def run(
    sweep: str,
    dry_run: bool = False,
    workers: int = 1,
    device: str = "gpu",
    experiment: Experiment = SAFE_REACH,
) -> None:
    """Train and evaluate every setting of a sweep that is not done yet.

    Args:
        sweep: Name of the sweep in `sweeps/` or path to its file.
        dry_run: Only list the settings, the work left and an estimate of its duration.
        workers: Settings trained at the same time. Two share the GPU about 15 % faster than one
            after the other, at twice the memory.
        device: Device of the evaluations.
        experiment: Experiment the sweep trains.
    """
    definition = load_sweep(sweep, experiment=experiment)
    check_unchanged(definition)
    plan = {setting: missing(definition, setting) for setting in definition.settings}
    logger.info(plan_table(definition, plan))
    if dry_run:
        return
    _freeze(definition, sweep_file(sweep, experiment))
    pending = [s for s, (seeds, evaluations) in plan.items() if seeds or evaluations]
    _execute(definition, pending, workers, device, train_policies=True)


def evaluate(
    sweep: str, workers: int = 1, device: str = "gpu", experiment: Experiment = SAFE_REACH
) -> None:
    """Evaluate the trained settings of a sweep under conditions they lack, without training.

    Args:
        sweep: Name of the sweep in `sweeps/` or path to its file.
        workers: Settings evaluated at the same time.
        device: Device of the evaluations.
        experiment: Experiment the sweep trains.
    """
    definition = load_sweep(sweep, experiment=experiment)
    check_unchanged(definition)
    _freeze(definition, sweep_file(sweep, experiment))
    pending = []
    for setting in definition.settings:
        seeds, evaluations = missing(definition, setting)
        if trained(definition, setting) and evaluations:
            pending.append(setting)
        if seeds:
            logger.info(f"{setting}: seeds {seeds} are not trained, `run` trains them")
    _execute(definition, pending, workers, device, train_policies=False)


def _freeze(sweep: Sweep, path: Path) -> None:
    """Copy the definition into the results folder, the version the setting processes read."""
    sweep.folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(path, sweep.folder / "sweep.toml")


def _execute(
    sweep: Sweep, pending: Sequence[str], workers: int, device: str, train_policies: bool
) -> None:
    """Work off the pending settings in processes of their own, `workers` at a time."""
    handler = logging.FileHandler(sweep.folder / "sweep.log")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logging.getLogger().addHandler(handler)
    env = dict(os.environ)
    if workers > 1:  # Each process takes its share of the GPU memory instead of most of it
        env["XLA_PYTHON_CLIENT_MEM_FRACTION"] = f"{0.9 / workers:.2f}"
    queue, running, failed = list(pending), {}, []
    logger.info(f"{sweep.name}: {len(queue)} settings to work off, {workers} at a time")
    while queue or running:
        while queue and len(running) < workers:
            setting = queue.pop(0)
            run_id = claim(sweep, setting)
            folder = sweep.folder / setting
            folder.mkdir(parents=True, exist_ok=True)
            log = open(folder / "log.txt", "a")  # noqa: SIM115, closed when the process ends
            command = worker_command(sweep.experiment, sweep.name, setting, train_policies, device)
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env)
            running[setting] = (process, log, time.perf_counter())
            logger.info(f"{setting}: started as {run_id}")
        time.sleep(1.0)
        for setting in [s for s, (process, _, _) in running.items() if process.poll() is not None]:
            process, log, start = running.pop(setting)
            log.close()
            if process.returncode:
                failed.append(setting)
                logger.error(f"{setting}: failed, see {sweep.folder / setting / 'log.txt'}")
            else:
                duration = time.perf_counter() - start
                logger.info(f"{setting} ({duration:.0f} s): {outcome(sweep, setting)}")
            write_outputs(sweep)
    logging.getLogger().removeHandler(handler)
    handler.close()
    if failed:
        raise RuntimeError(f"Settings {failed} of {sweep.name} failed, see their log.txt")
    logger.info(f"{sweep.name}: done, results in {sweep.folder}")


def worker_command(
    experiment: Experiment, sweep: str, setting: str, train_policies: bool, device: str
) -> list[str]:
    """Command of the process that works off one setting, the `work` of the experiment's script."""
    command = [sys.executable, str(experiment.script), "work", sweep, setting]
    return command + [f"--train_policies={train_policies}", f"--device={device}"]


def outcome(sweep: Sweep, setting: str) -> str:
    """Mean crash rate and the experiment's outcome columns of a setting under every condition."""
    path = rows_path(sweep, setting)
    if not path.is_file():
        return "no evaluations"
    experiment = sweep.experiment
    columns = (Column("crash [%]", experiment.crash, 100, 1), *experiment.outcome)
    rows = pl.read_parquet(path)
    mean = rows.group_by("condition", maintain_order=True).agg(
        pl.col(c.key).mean() for c in columns
    )
    return "  ".join(
        f"{r['condition']}: "
        + " ".join(f"{c.header} {_number(r[c.key], c.scale, c.digits)}" for c in columns)
        for r in mean.iter_rows(named=True)
    )


def markdown_table(
    columns: Sequence[str], rows: Sequence[Sequence[str]], right: Sequence[int] = ()
) -> list[str]:
    """Lines of a markdown table whose cells are padded to the width of their column.

    The padding lines the columns up in the terminal and in the raw file, and markdown ignores it.

    Args:
        columns: Header of every column.
        rows: Cells of every row, as text.
        right: Indices of the columns aligned to the right, those of numbers.
    """
    widths = [max(3, len(c), *(len(r[i]) for r in rows)) for i, c in enumerate(columns)]

    def line(cells: Sequence[str]) -> str:
        padded = [
            cell.rjust(w) if i in right else cell.ljust(w)
            for i, (cell, w) in enumerate(zip(cells, widths))
        ]
        return "| " + " | ".join(padded) + " |"

    # The colon of a right-aligned column must touch its closing pipe
    rules = ["-" * (w + 1) + (":" if i in right else "-") for i, w in enumerate(widths)]
    return [line(columns), "|" + "|".join(rules) + "|", *(line(r) for r in rows)]


def plan_table(sweep: Sweep, plan: Mapping[str, tuple[list[int], list]]) -> str:
    """The settings of a sweep with their run, the work left and its estimated duration."""
    table = run_table(sweep)
    n_evaluations = len(sweep.conditions) * len(sweep.options.seeds)
    columns = ["Setting", "Run", "Seeds to train", "Evaluations left", "Overlays"]
    columns.append("Changes to the base")
    rows, seconds = [], 0.0
    setup_seconds, seed_seconds, evaluation_seconds = sweep.experiment.seconds
    for setting, (seeds, evaluations) in plan.items():
        if seeds:
            seconds += setup_seconds + seed_seconds * len(seeds)
        seconds += evaluation_seconds * len(evaluations)
        rows.append(
            [
                setting,
                table.get(setting, "new"),
                str(seeds) if seeds else "–",
                f"{len(evaluations)} of {n_evaluations}",
                ", ".join(sweep.overlays(setting)) or "–",
                _changes(sweep, setting),
            ]
        )
    trainings = sum(len(seeds) for seeds, _ in plan.values())
    evaluations = sum(len(e) for _, e in plan.values())
    lines = [
        f"Sweep {sweep.name}: {len(sweep.settings)} settings, seeds {list(sweep.options.seeds)}, "
        f"{mode(sweep)}, conditions {list(sweep.conditions)}",
        *markdown_table(columns, rows),
        f"{trainings} seeds to train and {evaluations} evaluations, about "
        f"{seconds / 60:.0f} min with one worker",
    ]
    return "\n".join(lines)


def mode(sweep: Sweep) -> str:
    """Where a sweep saves its runs and what it logs to wandb."""
    if sweep.options.publish:
        return "published (run numbers, wandb online)"
    if sweep.options.wandb_offline:
        return "unpublished (sweep folder, wandb offline)"
    return "unpublished (sweep folder, no wandb)"


def status(sweep: str, experiment: Experiment = SAFE_REACH) -> None:
    """Log the state of every setting of a sweep: its run, trained seeds and evaluations.

    Args:
        sweep: Name of the sweep in `sweeps/` or path to its file.
        experiment: Experiment the sweep trains.
    """
    definition = load_sweep(sweep, experiment=experiment)
    table = run_table(definition)
    n_seeds = len(definition.options.seeds)
    n_evaluations = len(definition.conditions) * n_seeds
    rows = []
    for setting in definition.settings:
        seeds, evaluations = missing(definition, setting)
        if setting not in table:
            state = "not started"
        elif seeds:
            state = "training left"
        elif evaluations:
            state = "evaluations left"
        else:
            state = "done"
        rows.append(
            [
                setting,
                table.get(setting, "–"),
                f"{n_seeds - len(seeds)} of {n_seeds}",
                f"{n_evaluations - len(evaluations)} of {n_evaluations}",
                state,
            ]
        )
    columns = ["Setting", "Run", "Trained seeds", "Evaluations", "State"]
    logger.info("\n".join(markdown_table(columns, rows)))


# region Results
def collect(sweep: Sweep) -> pl.DataFrame:
    """Rows of every setting, condition, seed and episode seed the definition contains."""
    frames = [
        pl.read_parquet(rows_path(sweep, s))
        for s in sweep.settings
        if rows_path(sweep, s).is_file()
    ]
    if not frames:
        return pl.DataFrame()
    rows = pl.concat(frames, how="diagonal_relaxed")
    return rows.filter(
        pl.col("condition").is_in(list(sweep.conditions))
        & pl.col("seed").is_in(list(sweep.options.seeds))
        & pl.col("episode_seed").is_in(list(sweep.evaluate.episode_seeds))
    )


def means(sweep: Sweep, rows: pl.DataFrame) -> pl.DataFrame:
    """Mean of every metric per setting and condition, with the crash and reach rate per seed.

    `crash_spread` is the difference between the largest and the smallest crash rate of the seeds.
    """
    skip = ("seed", "episode_seed", "episodes")
    numeric = [c for c, dtype in rows.schema.items() if dtype.is_numeric() and c not in skip]
    metrics = ((sweep.experiment.crash, "crash"), (sweep.experiment.reach, "reach"))
    per_seed = [
        pl.col(metric).filter(pl.col("seed") == seed).mean().alias(f"{short}_s{seed}")
        for metric, short in metrics
        for seed in sweep.options.seeds
    ]
    mean = rows.group_by("setting", "condition", maintain_order=True).agg(
        pl.col("run").first(), pl.len().alias("evaluations"), pl.col(numeric).mean(), *per_seed
    )
    crash = [f"crash_s{seed}" for seed in sweep.options.seeds]
    return mean.with_columns(crash_spread=pl.max_horizontal(crash) - pl.min_horizontal(crash))


def write_outputs(sweep: Sweep) -> None:
    """Write the rows, their means and the README of a sweep from the rows of its settings."""
    rows = collect(sweep)
    if rows.is_empty():
        return
    rows.write_csv(sweep.folder / "results.csv")
    mean = means(sweep, rows)
    mean.write_csv(sweep.folder / "results_mean.csv")
    path = sweep.folder / "README.md"
    old = path.read_text() if path.is_file() else ""
    learnings = old[old.index(LEARNINGS) :] if LEARNINGS in old else f"{LEARNINGS}\n\nOpen.\n"
    path.write_text(readme(sweep, mean) + "\n" + learnings)


def readme(sweep: Sweep, mean: pl.DataFrame) -> str:
    """Setup, settings and result tables of a sweep, everything of its README but the learnings."""
    options, evaluation = sweep.options, sweep.evaluate
    n_trained = sum(len(trained(sweep, s)) == len(options.seeds) for s in sweep.settings)
    n_evaluations = len(sweep.settings) * len(sweep.conditions) * len(options.seeds)
    done = sum(len(evaluated(sweep, s)) for s in sweep.settings)
    conditions = "; ".join(f"`{c}`: {_variant_text(v)}" for c, v in sweep.conditions.items())
    lines = [
        f"# Sweep {sweep.name}",
        "",
        f"Generated by `{sweep.experiment.name}/sweep_train.py` from `sweep.toml`, last updated "
        f"{datetime.now():%Y-%m-%d %H:%M}. {n_trained} of {len(sweep.settings)} settings trained, "
        f"{done} of {n_evaluations} evaluations done.",
        "",
        "## Setup",
        "",
        f"- Seeds {list(options.seeds)}, {mode(sweep)}, overlays of every setting: "
        f"{', '.join(options.overlays) or 'none'}. Reference setting `{options.reference}`.",
        f"- Evaluation of the {evaluation.checkpoint} checkpoint on {evaluation.n_episodes} "
        f"episodes per episode seed {list(evaluation.episode_seeds)}, under {conditions}.",
        "- Every number is the mean over the seeds and episode seeds. *Seeds* lists the crash rate "
        "of every seed, *Δ ref* the difference of the crash rate to the reference in points, "
        "marked ≈ where it is not larger than the spread between the seeds of either setting.",
        "",
        "## Settings",
        "",
        "Changes to the base, `config.toml` with the overlays of every setting.",
        "",
    ]
    table = run_table(sweep)
    rows = [
        [
            f"**{setting}**" if setting == options.reference else setting,
            table.get(setting, "–"),
            ", ".join(variant.overlays) or "–",
            _changes(sweep, setting),
        ]
        for setting, variant in sweep.settings.items()
    ]
    lines += markdown_table(["Setting", "Run", "Overlays", "Changes to the base"], rows)
    for condition, variant in sweep.conditions.items():
        lines += ["", f"## Results: {condition}", "", f"Evaluated {_variant_text(variant)}.", ""]
        lines += results_table(sweep, mean, condition)
    return "\n".join(lines) + "\n"


def results_table(
    sweep: Sweep,
    mean: pl.DataFrame,
    condition: str,
    sort: str | None = None,
    descending: bool = False,
) -> list[str]:
    """Lines of the markdown table of one condition.

    Without `sort` the settings keep the order of the definition, which is the order they run in:
    the settings of a grid stand one below the other in the order of their values.
    """
    rows = mean.filter(pl.col("condition") == condition)
    if rows.is_empty():
        return ["No results yet."]
    if sort is None:
        order = {setting: i for i, setting in enumerate(sweep.settings)}
        rows = rows.sort(pl.col("setting").replace_strict(order, return_dtype=pl.Int64))
    else:
        rows = rows.sort(sort, descending=descending, nulls_last=True)
    reference = rows.filter(pl.col("setting") == sweep.options.reference)
    ref = reference.row(0, named=True) if reference.height else None
    crash = sweep.experiment.crash
    shown = [
        c
        for c in sweep.experiment.columns
        if not c.optional or (c.key in rows.columns and rows[c.key].drop_nulls().len() > 0)
    ]
    columns = ["Setting", "Crash [%]", "Seeds [%]", "Δ ref", *(c.header for c in shown)]
    columns += ["Train [s]"]
    seeds = [f"crash_s{seed}" for seed in sweep.options.seeds]
    cell_rows = []
    for r in rows.iter_rows(named=True):
        if r["setting"] == sweep.options.reference:
            delta = "ref"
        elif ref is None:
            delta = "–"
        else:
            d = r[crash] - ref[crash]
            close = abs(d) <= max(r["crash_spread"], ref["crash_spread"])
            delta = f"{'≈ ' if close else ''}{100 * d:+.1f}"
        cells = [
            r["setting"],
            _number(r[crash], 100, 1),
            " / ".join(_number(r[s], 100, 1) for s in seeds),
            delta,
            *(_number(r.get(c.key), c.scale, c.digits) for c in shown),
            _number(r["train_time"], 1, 0),
        ]
        cell_rows.append(cells)
    lines = markdown_table(columns, cell_rows, right=range(1, len(columns)))
    if pending := [s for s in sweep.settings if s not in set(rows["setting"])]:
        lines += ["", f"No results yet: {', '.join(pending)}."]
    return lines


def _number(value: float | None, scale: float, digits: int) -> str:
    """A value scaled and rounded for a table, – where it is missing."""
    if value is None or not np.isfinite(value):
        return "–"
    return f"{value * scale:.{digits}f}"


def _changes(sweep: Sweep, setting: str) -> str:
    """Keys in which a setting's configuration differs from the base, as table text."""
    base = sweep.experiment.load_config(sweep.options.overlays, {}).flat()
    changed = {k: v for k, v in sweep.config(setting).flat().items() if base.get(k) != v}
    return ", ".join(f"`{k}` {_label(v)}" for k, v in changed.items()) or "–"


def _variant_text(variant: Variant) -> str:
    """Overlays and overrides of a condition as text."""
    parts = [f"overlays {', '.join(variant.overlays)}"] if variant.overlays else []
    parts += [f"`{k}` {_label(v)}" for k, v in variant.overrides.items()]
    return ", ".join(parts) or "as trained"


def report(
    sweep: str,
    condition: str | None = None,
    sort: str | None = None,
    descending: bool = False,
    plot: str | None = None,
    experiment: Experiment = SAFE_REACH,
) -> None:
    """Log the result tables of a sweep and plot a quantity over the training of every setting.

    Args:
        sweep: Name of the sweep in `sweeps/` or path to its file.
        condition: Only this condition, all by default.
        sort: Column of `results_mean.csv` the table is sorted by, e.g. `crash_rate`. By default
            the settings keep the order of the definition, as in the README.
        descending: Sort from the largest value.
        plot: Column of the training histories to plot, e.g. `policy/std_roll`.
        experiment: Experiment the sweep trains.
    """
    definition = load_sweep(sweep, experiment=experiment)
    rows = collect(definition)
    if rows.is_empty():
        raise ValueError(f"Sweep {definition.name} has no results yet")
    mean = means(definition, rows)
    for name in [condition] if condition else definition.conditions:
        lines = results_table(definition, mean, name, sort, descending)
        logger.info("\n".join([f"{definition.name}, {name}:", *lines]))
    if plot:
        logger.info(f"Wrote {plot_history(definition, plot)}")


def plot_history(sweep: Sweep, key: str) -> Path:
    """Plot a column of the training histories per setting, the mean over its seeds."""
    table = run_table(sweep)
    fig, ax = plt.subplots(figsize=(10, 6))
    for setting in sweep.settings:
        if setting not in table:
            continue
        paths = [sweep.experiment.history_path(table[setting], s) for s in sweep.options.seeds]
        histories = [pl.read_parquet(p) for p in paths if p.is_file()]
        histories = [h.select("step", key) for h in histories if key in h.columns]
        if not histories:
            continue
        curve = pl.concat(histories).drop_nulls().group_by("step").agg(pl.col(key).mean())
        curve = curve.sort("step")
        ax.plot(curve["step"], curve[key], label=setting, lw=1.2)
    ax.set_xlabel("Training step")
    ax.set_ylabel(key)
    ax.set_title(f"{sweep.name}: {key}, mean over seeds")
    ax.legend(fontsize=7, ncol=2)
    folder = PLOTS_DIR / sweep.experiment.name / "sweeps" / sweep.name
    path = folder / f"{key.replace('/', '_')}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def commands(experiment: Experiment) -> dict[str, Callable[..., None]]:
    """The command line commands of an experiment's sweeps, for `fire`."""
    functions = (run, evaluate, status, report, work)
    return {f.__name__: functools.partial(f, experiment=experiment) for f in functions}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    fire.Fire(commands(SAFE_REACH))
