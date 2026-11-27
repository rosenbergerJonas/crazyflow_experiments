"""Sweep the parameters of the safety filter on trained policies and select its presets.

Stage 1 evaluates two policies at every point: the velocity policy, which avoids the obstacles by
itself, and the blind policy, trained without observing the obstacles, which only the filter keeps
safe. The points are 9 pairs (alpha1, alpha2), each of order 2 and of order 3 with every
combination of alpha3 tau and the lag scale. Margin, number of constraints, vertical rule and floor
barrier stay those of `config.toml`.

Every tier requires crash rates of some policies and ranks its points by the mean reach rate of
the velocity and the blind policy:

- order 2: the blind policy never crashes with an order-2 filter (preset F2)
- conservative: neither the blind nor the nominal policy crashes with an order-3 filter (preset O3)
- moderate: the blind policy crashes in less than 0.3 % of the episodes
- aggressive: the velocity policy crashes in less than 1 % of the episodes (preset O3A)

Stage 1 proposes the candidates of every tier under the requirements on its two policies. A point
that passes "no crash" on one training seed and 1000 episodes often does so by chance, and with a
smooth blind policy almost every point does, so by default every candidate goes on to stage 2. It
evaluates them on all policies, both training seeds and two episode seeds, and the tiers select
again on these means. The blind policy has to change its commands smoothly, e.g.
trained with `reward.ang_vel`: against one that switches between the extremes in every step, no
point keeps it safe.

The stages are written to `results/safe_reach/sweeps/<name>_stage<k>.csv`, the selection to
`<name>_selected.json`.

Run with
    pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_filter.py
        --velocity <run> --blind <run> --nominal <run> [--others "[<run>, ...]"]
        [--candidates <per tier>] [--name filter_presets]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import itertools
import json
import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any

import fire
import numpy as np

from crazyflow_experiments.safe_reach.runs import find_run
from crazyflow_experiments.safe_reach.sweep import SWEEP_DIR, evaluate_points, write_rows

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

logger = logging.getLogger(__name__)

PAIRS = ((1.5, 1.5), (2, 2), (2, 3), (2.5, 2.5), (3, 3), (3, 4.5), (4, 4), (4, 6), (6, 6))
ALPHA3_TAU = (0.5, 1.0, 1.5, 2.0, 3.0)
LAG_TAU_SCALES = (0.6, 0.8, 1.0, 1.25, 1.5)
# Tier: order of its filters and the largest crash rate of each policy it requires, 0 for no crash
TIERS = {
    "order 2": (2, {"blind": 0.0}),
    "conservative": (3, {"blind": 0.0, "nominal": 0.0}),
    "moderate": (3, {"blind": 0.003}),
    "aggressive": (3, {"velocity": 0.01}),
}
RANKED_BY = ("velocity", "blind")  # Policies whose mean reach rate ranks the points of a tier
POINT_KEYS = ("filter.order", "filter.alpha1", "filter.alpha2")
ORDER3_KEYS = ("filter.alpha3_tau", "filter.lag_tau_scale")
METRICS = ("crash_rate", "reach_rate", "reach_time_median", "filter_acting")


def stage1_points() -> list[dict[str, Any]]:
    """Order 2 at every pair, order 3 at every pair, alpha3 tau and lag scale."""
    points = [dict(zip(POINT_KEYS, (2, a1, a2))) for a1, a2 in PAIRS]
    for (a1, a2), a3_tau, scale in itertools.product(PAIRS, ALPHA3_TAU, LAG_TAU_SCALES):
        points.append(dict(zip(POINT_KEYS + ORDER3_KEYS, (3, a1, a2, a3_tau, scale))))
    return points


def point_of(row: Mapping[str, Any]) -> dict[str, Any]:
    """The point of a result row, without the values order 2 does not use."""
    keys = POINT_KEYS + (ORDER3_KEYS if row["filter.order"] == 3 else ())
    return {key: row[key] for key in keys}


def means(rows: Sequence[Mapping[str, Any]], roles: Mapping[str, str]) -> dict[str, dict]:
    """Mean of every metric per point and policy role over all training and episode seeds.

    Args:
        rows: Result rows of a stage.
        roles: Run ID of every role, e.g. {"blind": "006_blind_angvel"}.

    Returns:
        {point as JSON: {role: {metric: mean}}}.
    """
    role_of = {run: role for role, run in roles.items()}
    grouped = defaultdict(lambda: defaultdict(list))
    for row in rows:
        if row["run"] in role_of:
            grouped[json.dumps(point_of(row))][role_of[row["run"]]].append(row)
    return {
        key: {
            role: {m: float(np.mean([r[m] for r in rs])) for m in METRICS}
            for role, rs in by.items()
        }
        for key, by in grouped.items()
    }


def select(results: Mapping[str, dict], n: int) -> dict[str, list[dict]]:
    """The best n points of every tier, by the requirements on the policies evaluated.

    Requirements on a policy without results, e.g. the nominal policy in stage 1, are skipped.

    Args:
        results: Means per point and role, see `means`.
        n: Number of points per tier.

    Returns:
        The selected points of every tier, the best first.
    """
    selected = {}
    for tier, (order, required) in TIERS.items():
        candidates = []
        for key, by_role in results.items():
            point = json.loads(key)
            if point["filter.order"] != order:
                continue
            crash = {role: by_role[role]["crash_rate"] for role in required if role in by_role}
            limits = {role: required[role] for role in crash}
            if all(c < limits[r] if limits[r] > 0 else c == 0 for r, c in crash.items()):
                reach = np.mean([by_role[role]["reach_rate"] for role in RANKED_BY])
                candidates.append((reach, point))
        candidates.sort(key=lambda c: -c[0])
        selected[tier] = [point for _, point in candidates[:n]]
    return selected


def report(results: Mapping[str, dict], selected: Mapping[str, list[dict]]) -> str:
    """Mean crash rate, reach rate, time to reach and filter activity of the selected points."""
    lines = []
    for tier, points in selected.items():
        if not points:
            lines.append(f"{tier}: no point meets the requirements")
        for point in points:
            lines.append(f"{tier}: {point}")
            for role, m in results[json.dumps(point)].items():
                lines.append(
                    f"    {role:<10s} crash {m['crash_rate']:6.2%}  reach {m['reach_rate']:6.1%}  "
                    f"t {m['reach_time_median']:.2f} s  acting {m['filter_acting']:5.1%}"
                )
    return "\n".join(lines)


def main(
    velocity: int | str,
    blind: int | str,
    nominal: int | str,
    others: int | str | Sequence[int | str] = (),
    candidates: int = 1000,
    name: str = "filter_presets",
    n_episodes: int = 1000,
    device: str = "gpu",
) -> None:
    """Run both stages of the sweep and report the selected points.

    Args:
        velocity: Run of the velocity policy.
        blind: Run of the blind policy.
        nominal: Run of the nominal policy, evaluated from stage 2 on.
        others: Further runs evaluated in stage 2 and reported, not selected by, e.g. a stress test.
        candidates: Points per tier that stage 1 passes on to stage 2, the best by reach.
        name: Name of the sweep, the stem of its result files.
        n_episodes: Episodes per evaluation.
        device: Device of the evaluation.
    """
    others = others if isinstance(others, (list, tuple)) else (others,)
    roles = {"velocity": find_run(velocity), "blind": find_run(blind)}
    args = {"overlays": "filter_o3", "n_episodes": n_episodes, "device": device}
    rows = [row for run in roles.values() for row in evaluate_points(run, stage1_points(), **args)]
    logger.info(f"Wrote {write_rows(rows, f'{name}_stage1')}")
    proposed = select(means(rows, roles), candidates)

    roles |= {"nominal": find_run(nominal)} | {find_run(run): find_run(run) for run in others}
    finalists = list({json.dumps(p): p for ps in proposed.values() for p in ps}.values())
    rows = []
    for run, seed in itertools.product(roles.values(), (0, 1)):
        rows += evaluate_points(run, finalists, seed, episode_seeds=(42, 7), **args)
    logger.info(f"Wrote {write_rows(rows, f'{name}_stage2')}")
    results = means(rows, roles)
    selected = select(results, 3)
    with open(SWEEP_DIR / f"{name}_selected.json", "w") as f:
        json.dump({"proposed": proposed, "selected": selected}, f, indent=2)
    logger.info(
        "Selected points, means over training and episode seeds:\n" + report(results, selected)
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    fire.Fire(main)
