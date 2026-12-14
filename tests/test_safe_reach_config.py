"""Load the safe reach configuration and check that malformed configurations are rejected."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import pytest

from tests.conftest import module_requires_env

module_requires_env("safe-reach")

from crazyflow_experiments.safe_reach.config import (  # noqa: E402
    Config,
    load_config,
    overlay_path,
    override,
    parse,
    upgrade,
)

if TYPE_CHECKING:
    from pathlib import Path


@dataclass(frozen=True)
class Inner:
    """Nested table of the test schema."""

    weight: float
    mode: Literal["a", "b"]


@dataclass(frozen=True)
class Outer:
    """Test schema covering every supported field type."""

    count: int
    flag: bool
    name: str
    vector: tuple[float, float, float]
    values: tuple[int, ...]
    inner: Inner


TABLE = {
    "count": 3,
    "flag": True,
    "name": "x",
    "vector": [0, 1.5, 2],
    "values": [1, 2],
    "inner": {"weight": 1, "mode": "a"},
}


def _with(key: str, value: Any) -> dict:
    """TABLE with one dotted key replaced, or removed if value is ...."""
    table = {k: dict(v) if isinstance(v, dict) else v for k, v in TABLE.items()}
    *parents, last = key.split(".")
    node = table
    for parent in parents:
        node = node[parent]
    if value is ...:
        del node[last]
    else:
        node[last] = value
    return table


def test_parse_converts_values():
    parsed = parse(Outer, TABLE)
    assert parsed.vector == (0.0, 1.5, 2.0)
    assert all(isinstance(v, float) for v in parsed.vector)
    assert parsed.values == (1, 2)
    assert isinstance(parsed.inner.weight, float)
    hash(parsed)  # Hashable, so sections can be static arguments of jitted functions


@pytest.mark.parametrize(
    ("table", "error", "match"),
    [
        (_with("extra", 1), ValueError, r"Unknown keys \['extra'\]"),
        (_with("inner.weigth", 1.0), ValueError, r"inner\.weigth"),
        (_with("count", ...), ValueError, r"Missing keys \['count'\]"),
        (_with("count", "3"), TypeError, "count must be a int"),
        (_with("count", 3.0), TypeError, "count must be a int"),
        (_with("inner.weight", True), TypeError, "inner.weight must be a float"),
        (_with("flag", 1), TypeError, "flag must be a bool"),
        (_with("inner.mode", "c"), ValueError, "inner.mode must be one of"),
        (_with("vector", [1.0, 2.0]), ValueError, "vector must have 3 entries"),
        (_with("values", [1, "2"]), TypeError, r"values\[1\] must be a int"),
        (_with("inner", 1.0), TypeError, "inner must be a table"),
    ],
)
def test_parse_rejects_malformed_tables(table: dict, error: type[Exception], match: str):
    with pytest.raises(error, match=match):
        parse(Outer, table)


def test_base_config_round_trips():
    config = load_config()
    assert Config.from_dict(config.to_dict()) == config
    assert load_config(overrides=config.flat()) == config
    hash(config)


def test_overlays_and_overrides_apply_in_order(tmp_path: Path):
    base = load_config()
    overlay = tmp_path / "variant.toml"
    overlay.write_text('[drone]\nmodel = "cf2x_L250"\n')
    from_overlay = load_config(overlay)
    assert from_overlay.drone.model == "cf2x_L250"
    assert from_overlay.drone.dynamics == base.drone.dynamics  # Keys the overlay omits stay
    overridden = load_config(overlay, {"drone.model": base.drone.model})
    assert overridden == base


def test_repo_ppo_overlay_switches_the_algorithm():
    base, repo = load_config(), load_config("ppo_experiment_repo_original")
    assert repo.ppo.activation == "relu" and not repo.ppo.normalize_advantages
    assert repo.ppo.gamma == base.ppo.gamma  # Task-specific values stay those of the base


@pytest.mark.parametrize("preset", ["filter_f2", "filter_o3", "filter_o3a"])
def test_filter_presets_enable_the_filter(preset: str):
    base, config = load_config(), load_config(preset)
    assert not base.filter.enabled and config.filter.enabled
    assert config.filter.margin == base.filter.margin  # Presets only change what they name


@pytest.mark.parametrize("overlay", ["reward_p0", "reward_p3", "reward_o3", "intervention"])
def test_reward_overlays_switch_their_term_on(overlay: str):
    config = load_config(overlay).cbf_reward
    assert config.violation.weight > 0 or config.intervention.weight > 0
    assert config.velocity == load_config().cbf_reward.velocity  # The velocity term stays on


def test_passive_filter_and_presets_set_whether_the_filter_intervenes():
    passive = load_config(["filter_o3", "filter_passive"])
    assert passive.filter.enabled and not passive.filter.intervene
    assert override(passive, overlays="filter_o3a").filter.intervene  # Presets intervene again


@pytest.mark.parametrize("preset", ["filter_f2", "filter_o3", "filter_o3a"])
def test_presets_intervene_in_every_world_of_a_policy_trained_with_a_share(preset: str):
    trained = load_config(overrides={"filter.fraction": 0.25})
    assert override(trained, overlays=preset).filter.fraction == 1.0
    assert load_config(preset, {"filter.fraction": 0.25}).filter.fraction == 0.25  # Training grids


def test_upgrade_fills_in_only_keys_added_later():
    saved = load_config().to_dict()
    del saved["filter"]["intervene"], saved["filter"]["fraction"], saved["cbf_reward"]["violation"]
    saved["filter"]["alpha1"] = 5.0
    upgraded = Config.from_dict(upgrade(saved))
    assert upgraded.filter.intervene and upgraded.cbf_reward.violation.weight == 0.0
    assert upgraded.filter.fraction == 1.0  # Older runs intervened in every world
    assert upgraded.filter.alpha1 == 5.0 and "intervene" not in saved["filter"]  # Saved untouched
    del saved["filter"]["margin"]  # Not a key added later, so it is still missing
    with pytest.raises(ValueError, match=r"filter\.margin"):
        Config.from_dict(upgrade(saved))


def test_overlay_over_a_loaded_configuration():
    trained = load_config(overrides={"env.n_obstacles": 12})
    config = override(trained, {"filter.alpha1": 5.0}, overlays="filter_o3")
    assert config.env.n_obstacles == 12 and config.filter.enabled and config.filter.alpha1 == 5.0


def test_misspelled_override_is_rejected():
    with pytest.raises(ValueError, match=r"drone\.modle"):
        load_config(overrides={"drone.modle": "cf2x_L250"})


def test_missing_overlay_is_rejected():
    with pytest.raises(FileNotFoundError, match="no_such_variant"):
        overlay_path("no_such_variant")


def test_unknown_dynamics_and_drone_are_rejected():
    with pytest.raises(ValueError, match="drone.dynamics must be one of"):
        load_config(overrides={"drone.dynamics": "sys_id"})
    with pytest.raises((ValueError, KeyError)):
        load_config(overrides={"drone.model": "no_such_drone"})
