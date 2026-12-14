# Safe reach with control barrier functions
A drone flies from a start to a goal behind a field of cylindrical obstacles, commanding attitude
and collective thrust. Control barrier functions keep it away from the obstacles, as a safety filter
on the policy's commands and as reward terms during training.

## Task
Ten cylinders are placed at random in a field between start and goal, and a fence of fixed posts
continues the field on both sides with gaps narrower than the drone, so it has to fly through. An
episode ends when the drone touches an obstacle or the floor, or after `max_episode_time`. The
reward is the sum of task terms (goal, goal bonus, proximity, angular velocity, crash), penalties on
tilt and action, and barrier terms (velocity, violation, intervention), and every term is logged on
its own.

## Training, evaluation and simulation
```bash
pixi run -e safe-reach python crazyflow_experiments/safe_reach/train.py --name velocity --seeds "[0, 1]"
pixi run -e safe-reach python crazyflow_experiments/safe_reach/evaluate.py 2 --seed 1
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sim.py 2 --seed 1 --episodes 5
```

Every training call gets a run ID from the next free number and its name, e.g. `002_velocity`, and
all of its seeds share it: wandb runs `002_velocity_s0` and `002_velocity_s1` in the group
`002_velocity`, checkpoints `saves/safe_reach/002_velocity/s0.ckpt` with the resolved `config.toml`
next to them, and evaluations and videos in `results/safe_reach/002_velocity/`. Evaluation and
simulation find a run by its number and take the training seed with `--seed`. `--best` selects the
checkpoint of the best evaluation during training instead of the final one, and `--episode_seed`
the episode layouts.

Training runs at about 1.7 million steps per second on a laptop GPU, so a run of 60 million steps
takes about a minute. wandb shows every reward term (`reward/`), the outcome of the episodes that
ended (`episode/`), the losses, the action standard deviations and the periodic evaluation
(`eval/`). The policies are meant to be safe without a filter at deployment, so the periodic
evaluation, which also picks the `--best` checkpoint (highest reach, then fewest crashes), flies a
run trained with a filter with that filter passive: the policy's command passes unchanged, the
reward terms stay those of training, and `eval/filter_*` reports how often and how strongly the
filter would have intervened. Before this change (runs up to 024 and the sweeps up to
`categories_fp_120m`) a filter-trained run was evaluated with its filter intervening. The same values are written per seed to `results/safe_reach/<run>/train_s<seed>.parquet`
with the step and the wall time, about 100 KB for 60 million steps, so the course of a training can
be read without wandb. `evaluate.py` flies 1000 fixed episodes and writes the summaries over all,
blocked and free episodes as JSON and the per-episode table as CSV. `sim.py` opens the viewer, or writes an MP4
with `--video`, and prints the outcome, the return and the sum of every reward term per episode.

## Safety filter
The filter converts the policy's attitude command into the acceleration it settles at and keeps the
closest acceleration that satisfies the barrier constraints of the 8 nearest obstacles, then lifts
the vertical acceleration to the bound of a floor barrier. The model comes from the `so_rpy`
parameters of the drone, including the attitude lag tau = 2 zeta / omega = 0.104 s of the
cf21B_500. Order 2 treats the command as reached at once, order 3 keeps the current tilt as a state
that follows the command with the lag. The filter is switched on with `filter.enabled` and its
presets are overlays, in training as in evaluation and simulation:

```bash
pixi run -e safe-reach python crazyflow_experiments/safe_reach/evaluate.py 2 --overlays filter_o3
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sim.py 2 --overlays filter_o3 --draw_filter
pixi run -e safe-reach python crazyflow_experiments/safe_reach/train.py --name filtered --overlays filter_o3
```

`--draw_filter` shows the commanded acceleration (orange arrow), the filtered one where the filter
acts (green), the constrained obstacles (orange) and those whose constraint is active (red).
Training logs the filter's activity as `filter/*`, evaluations per episode as `filter_*`, e.g.
`filter_acting`, the share of steps in which it changed the command.

`sweep.py` evaluates runs over a grid of dotted overrides into one CSV in
`results/safe_reach/sweeps/`. Points that only change the filter's rates, margin or lag share the
compiled rollout, so one evaluation of 1000 episodes takes about 0.2 s. `sweep_filter.py` selected
the presets at 234 points (9 pairs alpha1 / alpha2, order 2, and order 3 with alpha3 tau in 0.5–3 and
the lag scaled by 0.6–1.5). Stage 1 evaluates the velocity policy `002` and the blind policy `006`
on one training seed. With 1000 episodes almost every point keeps the blind policy crash-free there
by chance, so stage 2 evaluates all candidates on both training seeds and the episode seeds 42 and
7, adding the nominal policy `001` and the stress test `005`, and the tiers select on these means:
F2 is the best order-2 point by mean reach without a crash of the blind policy, O3 the best order-3
point without a crash of the blind and the nominal policy, O3A the best order-3 point with less than
1 % crashes of the velocity policy. Means over 4000 episodes per policy:

| Preset | Setting | `002_velocity` crash / reach / t / acting | `006_blind_angvel` | `001_nominal` | `005_blind` |
|---|---|---|---|---|---|
| none | | 14.6 % / 83.2 % / 1.94 s | 74.0 % / 26.1 % / 1.11 s | 33.0 % / 66.9 % / 1.28 s | 74.1 % / 25.9 % / 1.04 s |
| `filter_f2` | order 2, alpha 2.5/2.5 | 0 / 85.3 % / 2.59 s / 42 % | 0 / 71.2 % / 2.68 s | 2.0 % / 82.5 % / 2.34 s | 11.7 % / 67.1 % / 2.65 s |
| `filter_o3` | alpha 3/3, alpha3 tau 2.0, lag 1.0 tau | 0 / 86.1 % / 2.33 s / 32 % | 0 / 71.0 % / 2.46 s | 0 / 84.8 % / 2.08 s | 1.6 % / 71.8 % / 2.34 s |
| `filter_o3a` | alpha 6/6, alpha3 tau 3.0, lag 0.8 tau | 0.8 % / 87.0 % / 2.03 s / 12 % | 1.9 % / 73.7 % / 2.12 s | 5.7 % / 87.3 % / 1.59 s | 25.0 % / 71.8 % / 1.75 s |

The blind policy must change its commands smoothly to serve as the reference. `005_blind` switches
its roll and pitch command between the extremes in almost every step, and against such commands
order 2 lets the drone creep past the safe boundary while it slides along it: the filter ignores
the attitude lag, so the drone reaches less than the filtered acceleration towards the obstacle.
Order 3 removes most of these crashes. Selected on `005` instead, no point keeps it crash-free, and
a stage 1 with a "no crash" rule on a single seed picks aggressive points that crash in stage 2.
The rule ranks O3 at lag scale 0.6 first, by 0.1 % reach, one episode. O3 takes lag scale 1.0, the
model's own lag, which is safer on `005` (1.6 instead of 3.1 %). GPU evaluations are not
bit-reproducible, so a rerun can flip single episodes.

## Barrier reward terms and modes
Three terms reward the barrier conditions, each with its own weight, rates and margin:

- `cbf_reward.velocity` penalizes approaching an obstacle faster than the first barrier condition
  h_dot + alpha h >= 0 allows, on the state each step ends in.
- `cbf_reward.violation` rates the policy's command in the state it is given in against the
  barrier constraints of the 8 nearest obstacles. Of order 2 it takes the acceleration the command
  settles at (P0, `reward_p0`) or the one it gives 3 control steps ahead through the attitude
  dynamics (P3, `reward_p3`). Of order 3 (`reward_o3`) the constraint contains the current tilt and
  the lag, and with the rates of `filter_o3` the filtered command has no violation.
- `cbf_reward.intervention` penalizes the correction of the safety filter (`intervention`).

The velocity term stays on next to the violation term, and every term is 0 on a crash step. The
four modes of CBF-RL are overlay combinations:

| Mode | Overlays |
|---|---|
| nominal | `nominal` |
| reward only | none (velocity term), `reward_p3` or `reward_o3` |
| filter only | `[nominal, filter_o3]` |
| dual | `[reward_p3, filter_o3]` or `[reward_o3, filter_o3]`, optionally with `intervention` |

`filter_passive` after a filter preset keeps the filter from intervening: it reports what it would
do, so reward-only training can log the filter's activity or penalize it with `intervention`.
`filter.fraction` (default 1) lets the filter intervene in only that share of the training worlds,
fixed for the whole run, and stay passive in the others, so a dual policy also learns in the states
it reaches without the filter. The policy does not observe which kind of world it flies in, and
`filter/intervening` logs the share. `episode/crash` then counts the crashes of the passive worlds.
The presets set the fraction back to 1, so `--overlays filter_o3` flies such a policy with the
filter in every world; a training share goes after the preset as a dotted override.

## Exploration noise under the filter
When the filter intervenes during training, the policy's roll and pitch noise keeps falling. After
60 million steps it ends at a standard deviation of 0.004–0.015 of the normalized action. Without
filter, or with `filter_passive`, it falls to about 0.1 and rises again. The collapsed policies are
safe with the filter, but they reach less often and more slowly. The cause is still open. The
diagnostic runs rule out three candidates:
- the filter making noise more costly;
- advantage normalization;
- bootstrapping at timeouts.

`ppo.min_std` sets a floor under the standard deviation of every action dimension. It is applied
where the actions are sampled and where their log probability is evaluated, so the gradient does
not push the noise below the floor. 0 switches it off and keeps the learned noise unchanged, the
default. The learned value itself is held on the floor after every update, so the noise grows again
when the gradient says so. Runs trained before 2026-12-04 let the value sink just below the floor,
where it gets no gradient: their noise stayed on the floor from about iteration 40 of 912 on,
whatever the gradient said, which also holds for the sweep `dual_fraction`. With
`ppo.min_std_decay` set to `exponential` or `cosine` the floor is not constant but decays over the
run from the initial noise, exp(`init_logstd`), to `min_std`; `none` keeps it constant.

In the tuning sweep of 2026-11-23 (2 seeds), a floor of 0.05–0.1 stopped the collapse. With O3,
filter only reached 84.4 % in 2.09 s instead of 75.2 % in 2.36 s, and dual 83.4 % in 2.43 s instead
of 80.5 % in 3.06 s, still without a crash. A larger entropy coefficient lets the noise recover as
well, but at 0.01 the policy learns to lean on the filter and crashes in 4 % of the episodes with
O3. In reward-only training the learned noise stays above 0.05, so the floor does not act there,
and a floor of 0.1 raises the crash rate. The sweeps and their analysis are in
`results/safe_reach/sweeps/`, `summary.md` and `tuning_2026-11-23/README.md`.

## Training sweeps
`sweep_train.py` trains and evaluates a set of settings that a TOML file in `sweeps/` defines.
`sweeps/example.toml` shows every part:

- `[sweep]`: seeds, the switch `publish`, the overlays of every setting and the reference setting.
- `[evaluate]`: the checkpoint, the episodes and the conditions every policy is evaluated under.
- `[settings.<name>]`: a setting, with overlays and overrides under quoted dotted keys.
- `[grids.<name>]`: one setting per combination of the listed values.

```bash
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py run example --dry_run
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py run example
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py status example
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sweep_train.py report example --condition none --plot policy/std_roll
pixi run -e safe-reach python crazyflow_experiments/safe_reach/sim.py example/baseline --seed 1
```

`--dry_run` lists the settings with their changes to the base, the work left and its duration.
`publish` decides where the runs go:

| `[sweep]` | Checkpoints | wandb |
|---|---|---|
| `publish = true` | A run of its own number per setting, e.g. `saves/safe_reach/021_example_baseline/` | Online, as single runs, tagged `sweep:example` |
| `publish = false` | `saves/safe_reach/sweeps/example/<setting>/` | None |
| `publish = false`, `wandb_offline = true` | As above | Offline runs in the results folder, `wandb sync` uploads them later, about 2.4 MB per seed |

`results/safe_reach/sweeps/example/runs.toml` lists the run of every setting, and `evaluate.py` and
`sim.py` find it as `example/<setting>`. The results folder also holds:

- `sweep.toml`: the definition as it ran.
- `results.csv`: one row per setting, condition, seed and episode seed. Besides the evaluation it has
  the exploration std of every action dimension and the training time.
- `results_mean.csv`: the means, with the crash and reach rate of every seed.
- `README.md`: the setup, the settings and one result table per condition.

The README is regenerated after every setting, and the text under its `## Learnings` is kept. Its
tables compare every setting with the reference and mark crash rate differences that are not
larger than the spread between the seeds. `report --plot <column>` draws a column of the training
histories, the mean over the seeds of every setting, into `plots/safe_reach/sweeps/<sweep>/`.

Every setting trains and is evaluated in a process of its own. A setting is trained once the final
checkpoints of all seeds exist, and evaluated once its rows are written, so an interrupted sweep
continues with `run` where it stopped. Settings and conditions can be added to the file later, and
`evaluate` evaluates the trained settings under new conditions without training. Settings and
conditions with results, `[sweep]` and `[evaluate]` must stay as they are, and a changed one raises
an error. `--workers 2` trains two settings at the same time on the GPU, which is about 15 % faster
than one after the other (three: 20 %), at twice the memory.

## Configuration
`config.toml` describes a run. Every table is checked when it is loaded, so misspelled or missing
keys raise an error instead of falling back to a default. Variants of a run are overlay files in
`configs/` that hold only the keys they change, and single values can be overridden on the command
line with their dotted key, booleans as `True` and `False`:

```bash
pixi run -e safe-reach python crazyflow_experiments/safe_reach/train.py --name nominal --overlays nominal --ppo.ent_coef 0.005
```

Overlays are given by their name in `configs/` or as a path to a TOML file, several as a list
(`--overlays "[nominal, ppo_experiment_repo_original]"`), and apply in that order before the
overrides. Evaluation and simulation read the configuration saved with the checkpoint, and dotted
keys there change it on purpose, e.g. `--env.n_obstacles 20`. Keys added after a run was trained
are filled in on loading with the value that keeps its behaviour (`ADDED_KEYS` in `config.py`).

| Overlay | Variant |
|---|---|
| `nominal` | Task reward only, without barrier reward terms |
| `ppo_experiment_repo_original` | The PPO algorithm of `figure8/train_ppo.py` instead of the default one |
| `filter_f2`, `filter_o3`, `filter_o3a` | Safety filter of order 2, order 3 conservative and order 3 aggressive |
| `filter_passive` | The filter reports what it would do and passes the policy's command on |
| `reward_p0`, `reward_p3`, `reward_o3` | Violation term next to the velocity term: order 2 settled, order 2 predicted, order 3 |
| `intervention` | Penalty on the filter's correction, needs a filter |

## Reference results
60 million steps, evaluated on 1000 episodes with episode seed 42 (seeds 0 / 1):

| Run | Crash | Reach | Median time to reach |
|---|---|---|---|
| `001_nominal` | 29.8 / 36.4 % | 70.2 / 63.5 % | 1.40 / 1.16 s |
| `002_velocity` | 12.8 / 16.1 % | 84.5 / 82.1 % | 1.92 / 1.96 s |
| `005_blind` (nominal, `--env.observe_obstacles False`) | 73.1 / 73.7 % | 26.9 / 26.3 % | 1.08 / 1.00 s |
| `006_blind_angvel` (as 005 with `--reward.ang_vel 0.01`) | 74.0 % (both seeds) | 26.1 % | 1.11 s |

`005_blind` switches its roll and pitch command between the extremes almost every step (mean change
2.3 of the normalized range per step), `006_blind_angvel` changes it smoothly (0.026 per step).
`006` is the blind reference of the filter presets, `005` serves as a stress test of the filters
against bang-bang commands.
