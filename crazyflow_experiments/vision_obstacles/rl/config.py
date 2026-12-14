"""Configuration of the RL runs on the vision task.

A run is described by `config.toml` in this folder, changed by overlay files in `configs/` and
single values under dotted keys, as in safe_reach: every table is read into a frozen dataclass
whose fields are exactly its keys, so a misspelled or missing key fails on loading. Parsing and
merging are those of `safe_reach/config.py`.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import toml

from crazyflow_experiments.safe_reach.config import _flatten, _merge, _unflatten, parse

# The section types are resolved at runtime by `parse`, so they cannot move into TYPE_CHECKING
from crazyflow_experiments.safe_reach.ppo import PPOConfig, TrainConfig  # noqa: TC001
from crazyflow_experiments.vision_obstacles.rl.agent import VisionConfig  # noqa: TC001
from crazyflow_experiments.vision_obstacles.rl.envs import (  # noqa: TC001
    RandomizationConfig,
    RewardConfig,
    TaskConfig,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

BASE_CONFIG = Path(__file__).parent / "config.toml"
OVERLAY_DIR = Path(__file__).parent / "configs"
# Keys added after runs were saved, with the value that keeps those runs' behaviour; a saved
# configuration gets them filled in where it lacks them
ADDED_KEYS: dict[str, Any] = {
    "reward.speed": {"weight": 0.0, "max_speed": 1.0},
    "checkpoints": {"interval": 0, "init": "", "init_step": 0},
    "vision": {
        "features": [48, 96, 192, 192],
        "embed_size": 384,
        "hidden_size": 384,
        "stack": 3,
        "stride": 4,
        "state_weight": 1.0,
    },
}


@dataclass(frozen=True)
class CheckpointConfig:
    """Checkpoints kept besides the final one and the one of the best evaluation, and the start."""

    interval: int
    """Environment steps between intermediate checkpoints, 0 keeps none."""
    init: str
    """Run of the same actor type whose weights every seed starts from, empty starts fresh."""
    init_step: int
    """Intermediate checkpoint of `init` at this many steps, 0 takes its final one."""


@dataclass(frozen=True)
class Config:
    """Configuration of a run, one field per table of `config.toml`."""

    actor: Literal["state", "vision"]
    """What the policy sees: `state`, the simulator state, without rendering, or `vision`, the
    camera frames, the IMU, the goal and the last command."""
    env: TaskConfig
    randomization: RandomizationConfig
    reward: RewardConfig
    ppo: PPOConfig
    train: TrainConfig
    checkpoints: CheckpointConfig
    vision: VisionConfig
    """The vision actor's network and inputs, unused by the state actor."""

    @classmethod
    def from_dict(cls, table: Mapping[str, Any]) -> Config:
        """Read a configuration from nested tables, e.g. the dict saved with a checkpoint."""
        return parse(cls, table)

    def to_dict(self) -> dict[str, Any]:
        """Nested tables of the configuration, which `from_dict` reads back."""
        return dataclasses.asdict(self)

    def flat(self) -> dict[str, Any]:
        """Configuration under dotted keys, e.g. `reward.heading.weight`, as wandb logs it."""
        return _flatten(self.to_dict())


def load_config(
    overlays: str | Path | Sequence[str | Path] = (), overrides: Mapping[str, Any] | None = None
) -> Config:
    """Load `config.toml` with overlays merged over it in order and then the overrides.

    Args:
        overlays: Names of files in `configs/`, e.g. "heading", or paths to TOML files.
        overrides: Single values under dotted keys, e.g. {"reward.heading.weight": 0.1}.

    Returns:
        The checked configuration.
    """
    return override(toml.load(BASE_CONFIG), overrides, overlays)


def override(
    config: Config | Mapping[str, Any],
    overrides: Mapping[str, Any] | None = None,
    overlays: str | Path | Sequence[str | Path] = (),
) -> Config:
    """Apply overlays and then overrides to a configuration or its nested tables."""
    table = (
        config.to_dict() if isinstance(config, Config) else _merge(_unflatten(ADDED_KEYS), config)
    )
    for overlay in (overlays,) if isinstance(overlays, (str, Path)) else overlays:
        path = Path(overlay)
        path = path if path.suffix == ".toml" else OVERLAY_DIR / f"{overlay}.toml"
        if not path.is_file():
            raise FileNotFoundError(f"No overlay at {path}")
        table = _merge(table, toml.load(path))
    return Config.from_dict(_merge(table, _unflatten(overrides or {})))
