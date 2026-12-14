"""DAgger of `vision/train.py` with a trained state policy of `rl/` as the teacher.

The training is `vision/train.py`'s, with every argument of its `Args`; only the labels come from
the state policy (`policy.make_teacher`) instead of the analytic expert. The checkpoint names the
teacher in its `teacher` field. The state policies train without randomization, so the vision
training here should run without it as well, e.g. with the arguments of the baseline trained that
way (`--like attitude_250_norand`).

Run with
    pixi run -e vision python crazyflow_experiments/vision_obstacles/rl/dagger.py --teacher <run>
        [--teacher_seed <seed>] [--best] --like attitude_250_norand --exp_name <name>
        [--<vision/train.py argument> <value>]
"""

from __future__ import annotations

import os

os.environ["SCIPY_ARRAY_API"] = "1"  # Must be set before scipy is imported

import logging
from typing import Any

import fire

from crazyflow_experiments.vision import train as vision_train
from crazyflow_experiments.vision_obstacles.rl.policy import find_run, make_teacher


def main(
    teacher: int | str, teacher_seed: int = 0, best: bool = False, **kwargs: Any
) -> list[dict[str, float]]:
    """Train a vision policy by DAgger with a state policy as the teacher.

    Args:
        teacher: Number or ID of the state run, or `<sweep>/<setting>`.
        teacher_seed: Training seed of the state run.
        best: Teach with the checkpoint of the best evaluation instead of the final one.
        **kwargs: Arguments of `vision/train.py`.

    Returns:
        The evaluation history of `vision/train.py`.
    """
    run = find_run("state", teacher)
    name = f"state/{run} s{teacher_seed}{' best' if best else ''}"
    label = make_teacher(teacher, teacher_seed, best)
    return vision_train.main(expert=label, teacher=name, **kwargs)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    fire.Fire(main)
