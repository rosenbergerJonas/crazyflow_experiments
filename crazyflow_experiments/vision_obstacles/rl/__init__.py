"""Reinforcement learning of the vision reach task with PPO.

The task is the one `vision/train.py` learns by imitation: reach a goal in the lab splat and settle
there. `config.toml` describes a run, overlays in `configs/` change it. The actor type separates the
runs: a state actor sees the simulator state and the renderer is switched off, a vision actor sees
the camera frames. Checkpoints go to `saves/vision_obstacles/rl/<actor>/<run>/`, results to
`results/vision_obstacles/rl/<actor>/<run>/`. Runs in the `vision` Pixi environment.
"""

from crazyflow_experiments.utils.paths import RESULTS_DIR
from crazyflow_experiments.vision_obstacles import MODEL_DIR as EXPERIMENT_DIR

MODEL_DIR = EXPERIMENT_DIR / "rl"
RECORDINGS_DIR = RESULTS_DIR / "vision_obstacles" / "rl"
