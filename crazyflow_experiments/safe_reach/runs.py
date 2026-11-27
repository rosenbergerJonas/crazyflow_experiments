"""Run IDs of the safe reach experiment, shared by wandb, checkpoints and evaluations.

Every training call gets the next free number in the checkpoint folder and the name it was started
with, e.g. `017_dual_aggr`. All seeds of the call share this ID: wandb names the runs
`017_dual_aggr_s0`, `017_dual_aggr_s1` in the group `017_dual_aggr`, the checkpoints are
`saves/safe_reach/017_dual_aggr/s0.ckpt`, and evaluations write to
`results/safe_reach/017_dual_aggr/`. Scripts find a run by its number alone.

The settings of a training sweep (`sweep_train.py`) are found as `<sweep>/<setting>`. Their run IDs
are listed in the sweep's `runs.toml`: a published sweep trains every setting as a run of its own
number, e.g. `021_tuning2_crash100`, an unpublished one trains it into the sweep's own folder, with
the run ID `sweeps/<sweep>/<setting>`.
"""

from __future__ import annotations

import fcntl
import re
from typing import TYPE_CHECKING

import toml

from crazyflow_experiments.safe_reach import MODEL_DIR, RECORDINGS_DIR

if TYPE_CHECKING:
    from pathlib import Path

RUN_NAME = r"[A-Za-z0-9][A-Za-z0-9_.-]*"
RUN_ID = re.compile(rf"(\d{{3,}})_({RUN_NAME})")


def new_run(name: str) -> str:
    """Claim the next run number for `name` and create the run's checkpoint folder.

    The number is claimed under a file lock, so runs started in parallel never share one.

    Args:
        name: Name of the run, letters, digits, `_`, `.` and `-`.

    Returns:
        The run ID, e.g. `017_dual_aggr`.
    """
    if not re.fullmatch(RUN_NAME, name):
        raise ValueError(f"Run names consist of letters, digits, '_', '.' and '-', got {name!r}")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(MODEL_DIR / ".lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)  # Released when the file closes
        numbers = [int(match.group(1)) for match in _run_ids()]
        run = f"{max(numbers, default=0) + 1:03d}_{name}"
        (MODEL_DIR / run).mkdir()
    return run


def find_run(run: int | str) -> str:
    """Resolve a run given by its number, e.g. 17 or "017", its full ID or its sweep setting.

    Args:
        run: Number or ID of the run, or `<sweep>/<setting>` of a training sweep.

    Returns:
        The run ID.
    """
    if "/" in str(run):
        return _find_sweep_run(str(run))
    if str(run).isdigit():
        matches = [m.group(0) for m in _run_ids() if int(m.group(1)) == int(run)]
    else:
        matches = [m.group(0) for m in _run_ids() if m.group(0) == run]
    if not matches:
        raise FileNotFoundError(f"No run {run!r} in {MODEL_DIR}")
    if len(matches) > 1:
        raise ValueError(f"Run number {run} is ambiguous: {matches}")
    return matches[0]


def checkpoint_path(run: str, seed: int, best: bool = False) -> Path:
    """Checkpoint of one seed of a run, the final one or the one with the best evaluation."""
    return MODEL_DIR / run / f"s{seed}{'_best' if best else ''}.ckpt"


def results_dir(run: str) -> Path:
    """Folder of a run's evaluations and videos, created on first use."""
    path = RECORDINGS_DIR / run
    path.mkdir(parents=True, exist_ok=True)
    return path


def sweep_dir(sweep: str) -> Path:
    """Results folder of a training sweep, e.g. `results/safe_reach/sweeps/tuning2/`."""
    return RECORDINGS_DIR / "sweeps" / sweep


def sweep_run(sweep: str, setting: str) -> str:
    """Run ID of a setting of an unpublished sweep, its folder below the checkpoint folder."""
    return f"sweeps/{sweep}/{setting}"


def _find_sweep_run(run: str) -> str:
    """Run ID of `<sweep>/<setting>`, or of the ID `sweeps/<sweep>/<setting>` itself."""
    parts = run.removeprefix("sweeps/").split("/")
    if len(parts) != 2:
        raise ValueError(f"A sweep run is given as <sweep>/<setting>, got {run!r}")
    sweep, setting = parts
    path = sweep_dir(sweep) / "runs.toml"
    table = toml.load(path) if path.is_file() else {}
    if setting not in table:
        raise FileNotFoundError(f"No setting {setting!r} in {path}")
    return table[setting]


def _run_ids() -> list[re.Match]:
    """Matches of every run folder in the checkpoint folder."""
    if not MODEL_DIR.is_dir():
        return []
    return [
        m for path in MODEL_DIR.iterdir() if path.is_dir() and (m := RUN_ID.fullmatch(path.name))
    ]
