"""Check the evaluation sweeps: grids, shared compilation, result files and the preset selection."""

from __future__ import annotations

import json
import shutil
from typing import TYPE_CHECKING

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

import numpy as np  # noqa: E402
import polars as pl  # noqa: E402

from crazyflow_experiments.safe_reach import runs, sweep, sweep_filter, train  # noqa: E402
from crazyflow_experiments.safe_reach.config import load_config  # noqa: E402
from tests.test_safe_reach_train import SMOKE  # noqa: E402

if TYPE_CHECKING:
    from pathlib import Path

N_EPISODES = 16
# Two order-3 points that differ in runtime values only, and one order-2 point. The smoke episodes
# last 10 steps, and only the margin of 1 m puts the drones inside the safe boundary from the start,
# so that the filter acts at all within them.
POINTS = [
    {"filter.order": 3, "filter.alpha1": 2.0, "filter.alpha2": 2.0},
    {"filter.order": 3, "filter.alpha1": 4.0, "filter.alpha2": 6.0, "filter.margin": 1.0},
    {"filter.order": 2, "filter.alpha1": 2.5, "filter.alpha2": 2.5},
]
# A small stage 1 of the filter sweep, its order-3 points with every key `stage1_points` sets
STAGE1 = [
    {**POINTS[0], "filter.alpha3_tau": 2.0, "filter.lag_tau_scale": 1.0},
    {**POINTS[0], "filter.alpha3_tau": 3.0, "filter.lag_tau_scale": 0.8},
    POINTS[2],
]


@pytest.fixture(scope="module")
def folders(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Redirect checkpoints, results and sweeps of the module into a temporary folder."""
    root = tmp_path_factory.mktemp("safe_reach_sweep")
    patch = pytest.MonkeyPatch()
    for module in (runs, train):
        patch.setattr(module, "MODEL_DIR", root / "saves", raising=False)
    patch.setattr(runs, "RECORDINGS_DIR", root / "results")
    for module in (sweep, sweep_filter):
        patch.setattr(module, "SWEEP_DIR", root / "sweeps")
    yield root
    patch.undo()


@pytest.fixture(scope="module")
def trained(folders: Path) -> str:
    """A smoke run with two seeds, trained without filter."""
    return train.main(name="smoke", seeds=(0, 1), wandb_enabled=False, **SMOKE)


def _copy_run(run: str, name: str) -> str:
    """Copy the checkpoints of a run under a new run ID, to stand in for another policy."""
    copy = runs.new_run(name)
    shutil.copytree(runs.MODEL_DIR / run, runs.MODEL_DIR / copy, dirs_exist_ok=True)
    return copy


def test_grid_points_are_every_combination_in_order():
    points = sweep.grid_points({"a": [1, 2], "b": [3, 4, 5]})
    assert len(points) == 6
    assert points[0] == {"a": 1, "b": 3} and points[-1] == {"a": 2, "b": 5}
    assert sweep.grid_points({}) == [{}]  # The configuration itself


def test_structure_ignores_runtime_filter_values_only():
    base = load_config(overlays="filter_o3")
    runtime = load_config("filter_o3", {"filter.alpha1": 5.0, "filter.margin": 0.2})
    assert sweep.structure(base) == sweep.structure(runtime)
    for compiled in ({"filter.order": 2}, {"filter.n_constraints": 4}, {"env.n_obstacles": 5}):
        assert sweep.structure(base) != sweep.structure(load_config("filter_o3", compiled))


def test_write_rows_keeps_rows_with_different_keys(folders: Path):
    rows = [
        {"run": "a", "filter.order": 2, "crash_rate": 0.1},
        {"run": "b", "filter.order": 3, "filter.alpha3_tau": 2.0, "crash_rate": 0.0},
    ]
    path = sweep.write_rows(rows, "mixed")
    assert path == folders / "sweeps" / "mixed.csv"
    table = pl.read_csv(path)
    assert table.height == 2 and table["filter.alpha3_tau"].to_list() == [None, 2.0]


def test_points_with_runtime_changes_share_one_compiled_environment(
    trained: str, monkeypatch: pytest.MonkeyPatch
):
    built = []
    original = sweep.make_env

    def counting(*args: object, **kwargs: object) -> object:
        built.append(args[0].filter.order)
        return original(*args, **kwargs)

    monkeypatch.setattr(sweep, "make_env", counting)
    args = {"overlays": "filter_o3", "n_episodes": N_EPISODES, "device": "cpu"}
    rows = sweep.evaluate_points(trained, POINTS, episode_seeds=(3, 4), **args)
    assert built == [3, 2]  # One environment per filter order
    assert len(rows) == len(POINTS) * 2
    assert all(row["run"] == trained and row["episodes"] == N_EPISODES for row in rows)
    assert all(0.0 <= row["filter_acting"] <= 1.0 for row in rows)
    # The runtime values reach the shared environment: the two order-3 points filter differently
    assert rows[0]["filter_correction"] != rows[2]["filter_correction"]
    # The shared environment evaluates a point exactly as one built for it alone
    alone = sweep.evaluate_points(trained, POINTS[1:2], episode_seeds=(3, 4), **args)
    np.testing.assert_equal(alone, rows[2:4])  # NaN where no episode reached counts as equal


def test_sweep_main_writes_every_run_seed_and_point(trained: str, folders: Path):
    grid = {"filter.alpha1": [2.0, 3.0], "filter.alpha2": [3.0]}
    sweep.main(
        "grid",
        trained,
        grid,
        seeds=[0, 1],
        overlays="filter_o3",
        episode_seeds=[3, 4],
        n_episodes=N_EPISODES,
        device="cpu",
    )
    table = pl.read_csv(folders / "sweeps" / "grid.csv")
    assert table.height == 2 * 2 * 2  # Seeds x points x episode seeds
    assert set(table["filter.alpha1"]) == {2.0, 3.0} and set(table["seed"]) == {0, 1}


def test_stage1_points_cover_the_grid_without_unused_values():
    points = sweep_filter.stage1_points()
    order2 = [p for p in points if p["filter.order"] == 2]
    assert len(order2) == len(sweep_filter.PAIRS)
    expected = len(sweep_filter.PAIRS) * len(sweep_filter.ALPHA3_TAU)
    assert len(points) - len(order2) == expected * len(sweep_filter.LAG_TAU_SCALES)
    assert all(set(p) == set(sweep_filter.POINT_KEYS) for p in order2)  # Order 2 has no lag
    assert len({json.dumps(p) for p in points}) == len(points)
    row = {**order2[0], "filter.alpha3_tau": 2.0, "filter.lag_tau_scale": 1.0, "run": "x"}
    assert sweep_filter.point_of(row) == order2[0]


def test_means_average_every_role_over_seeds():
    point = {"filter.order": 2, "filter.alpha1": 2.0, "filter.alpha2": 2.0}
    metrics = {"reach_time_median": 2.0, "filter_acting": 0.5}
    rows = [
        {**point, "run": "r1", "crash_rate": 0.0, "reach_rate": 0.8, **metrics},
        {**point, "run": "r1", "crash_rate": 0.2, "reach_rate": 0.6, **metrics},
        {**point, "run": "r2", "crash_rate": 0.5, "reach_rate": 0.4, **metrics},
        {**point, "run": "other", "crash_rate": 1.0, "reach_rate": 0.0, **metrics},
    ]
    results = sweep_filter.means(rows, {"velocity": "r1", "blind": "r2"})
    by_role = results[json.dumps(point)]
    assert set(by_role) == {"velocity", "blind"}  # Runs without a role are left out
    assert by_role["velocity"]["crash_rate"] == pytest.approx(0.1)
    assert by_role["velocity"]["reach_rate"] == pytest.approx(0.7)


def _result(crash: dict[str, float], reach: float) -> dict[str, dict]:
    metrics = {"reach_rate": reach, "reach_time_median": 2.0, "filter_acting": 0.3}
    return {role: {"crash_rate": c, **metrics} for role, c in crash.items()}


def test_select_applies_the_requirements_of_every_tier_and_ranks_by_reach():
    def key(order: int, alpha: float) -> str:
        return json.dumps({"filter.order": order, "filter.alpha1": alpha, "filter.alpha2": alpha})

    results = {
        key(2, 1.0): _result({"velocity": 0.0, "blind": 0.0}, reach=0.7),
        key(2, 2.0): _result({"velocity": 0.0, "blind": 0.0}, reach=0.8),
        key(2, 3.0): _result({"velocity": 0.0, "blind": 0.001}, reach=0.9),  # Blind crashes
        key(3, 2.0): _result({"velocity": 0.0, "blind": 0.0, "nominal": 0.0}, reach=0.8),
        key(3, 4.0): _result({"velocity": 0.005, "blind": 0.002, "nominal": 0.01}, reach=0.85),
        key(3, 6.0): _result({"velocity": 0.02, "blind": 0.05, "nominal": 0.1}, reach=0.95),
    }
    selected = sweep_filter.select(results, n=3)
    alphas = {tier: [p["filter.alpha1"] for p in points] for tier, points in selected.items()}
    assert alphas["order 2"] == [2.0, 1.0]  # Best reach first, the crashing point dropped
    assert alphas["conservative"] == [2.0]
    assert alphas["moderate"] == [4.0, 2.0]  # Below 0.3 %, a strict limit
    assert alphas["aggressive"] == [4.0, 2.0]
    assert [p["filter.alpha1"] for p in sweep_filter.select(results, n=1)["order 2"]] == [2.0]
    # Stage 1 has no nominal policy, its requirement is skipped there
    stage1 = {key(3, 4.0): _result({"velocity": 0.0, "blind": 0.0}, reach=0.8)}
    assert len(sweep_filter.select(stage1, n=3)["conservative"]) == 1
    text = sweep_filter.report(results, {"conservative": [], "order 2": selected["order 2"]})
    assert "conservative: no point meets the requirements" in text and "blind" in text


def test_filter_sweep_writes_both_stages_and_the_selection(
    trained: str, folders: Path, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setattr(sweep_filter, "stage1_points", lambda: STAGE1)
    blind, nominal = _copy_run(trained, "blind"), _copy_run(trained, "nominal")
    sweep_filter.main(trained, blind, nominal, name="presets", n_episodes=N_EPISODES, device="cpu")
    stage1 = pl.read_csv(folders / "sweeps" / "presets_stage1.csv")
    assert stage1.height == 2 * len(STAGE1)  # Velocity and blind policy, seed 0, one episode seed
    assert set(stage1["run"]) == {trained, blind}
    stage2 = pl.read_csv(folders / "sweeps" / "presets_stage2.csv")
    with open(folders / "sweeps" / "presets_selected.json") as f:
        saved = json.load(f)
    assert set(saved["proposed"]) == set(saved["selected"]) == set(sweep_filter.TIERS)
    finalists = {json.dumps(p) for points in saved["proposed"].values() for p in points}
    # Three policies x two training seeds x finalists x two episode seeds
    assert stage2.height == 3 * 2 * len(finalists) * 2
    assert set(stage2["run"]) == {trained, blind, nominal} and set(stage2["seed"]) == {0, 1}
    for tier, points in saved["selected"].items():
        assert all(p["filter.order"] == sweep_filter.TIERS[tier][0] for p in points)
