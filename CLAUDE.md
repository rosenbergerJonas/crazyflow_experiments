# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Experiment codebase for [Crazyflow](https://github.com/learnsyslab/crazyflow). It covers simulator speed benchmarks, sim-to-real validation, system identification, learned controllers, sampling-based obstacle avoidance, drone racing, and vision policies from Gaussian splats.

## Environment Setup

The project uses **Pixi** for environment management (conda-based). No single environment can hold
every dependency, so each experiment domain has its own environment, defined in `pyproject.toml`.

| Environment | Experiments |
|---|---|
| `crazyflow` | `benchmarks/` |
| `sim2real` | `sim2real/` |
| `sysid` | `sysid/` |
| `racing` | `racing/` |
| `mppi` | `mppi_obstacles/` |
| `figure8`, `learn2fly`, `throw` | `figure8/`, `learn2fly/`, `throw/` |
| `safe-reach` | `safe_reach/` (Pixi environment names cannot contain underscores) |
| `vision` | `vision/`, `vision_obstacles/` |
| `pybullet`, `l2f`, `flightmare`, `diff-aero`, `aerial-gym` | Baselines for `benchmarks/` and `sim2real/` |

Most scripts document the environment they need in their module docstring, in the form
`pixi run -e <env> python <path/to/script.py>`. The environments built on the `kilted` feature run
`tools/setup_mocap.sh` and `tools/setup_acados.sh` on shell entry.

## Common Commands

### Tests

```bash
pixi run test       # runs the suite in the active environment
pixi run test-all   # run all tests in their respective environments
```

Each test module declares the environment it needs through `tests/conftest.py` and skips itself
elsewhere, so the same suite covers every environment without failing for the wrong one.

### Running Experiments

Training, simulation, deployment and evaluation scripts all follow the pattern from their module
docstring, so only the cases that deviate are listed here.

- `sim2real/sim_pybullet.py` runs in the `pybullet` environment rather than in `sim2real`, and
  `sim2real/sim_crazysim.py` runs inside the container, not under pixi.
- `sim2real/deploy.py` and `sysid/collect_data.py` share their flight through `deploy/experiment.py`:
  a Crazyflie flies over the radio, any other drone model is a PX4 vehicle flown through MAVROS on
  its companion computer via `deploy/px4.py`. The mass, pwm range and thrust curve of every model live
  in `sysid/config_drones.toml`, the Crazyflie radio settings under `[drone.cf]`,
  the MAVROS settings of the PX4 vehicle under `[drone.px4]` of the config. The
  pilot starts the script, then arms and switches to OFFBOARD, from where the script flies to the
  start and holds position at the end until the pilot takes over and lands. `localization` in
  `[drone.px4]` picks the estimate, `"gps"` on an RTK fix or `"mocap"`, and a stale measurement
  aborts the flight into PX4's landing mode.
- `control/trajectory_visualizer.py <config.toml>` plots the trajectory a config describes, a single
  curve from `trajectory` or a set from `trajectories` in its experiment section.
- `sim2real/sim_automation.py` sweeps the grid of models, physics backends and trajectory scalings
  defined in `sim2real/utils.py` instead of reading `config.toml` once.
- Every sim2real simulation script repeats its rollout `n_rollouts` times (`[sim]` in `config.toml`)
  and numbers the recordings like the deployments, `<experiment>_<physics>_NN.pkl`, in
  `results/sim2real/<model>/`, one folder per drone model that also holds its RMSE and stats tables.
  Recordings are timed in trajectory time, zero where the trajectory starts and the soft start
  before it. `sim2real/compute_rmses.py` pairs rollout k with real flight k over the middle run of the trajectory, and `sim2real/compute_stats.py`
  runs the paired one-sided t-tests and the intersection-union test on those RMSEs.
- The sysid scripts form a pipeline. `collect_data.py` flies the trajectory set that `config.toml`
  names among the `[trajectory_sets]` of `config_trajectories.toml` while a rosbag records, and stores the firmware variables of
  `log_variables`, resampled to the control frequency, as csv in `results/sysid/` for the low-level
  identification. `data_converter_mocap.py` turns the Crazyflie bags into csv;
  `data_converter_px4.py` does the same from the PX4 ulog in `results/sysid/ulogs/` (needs
  `vehicle_local_position` at full rate via the logger topics file), finds the trajectory as the
  offboard stretch flown with attitude setpoints, widened half a second on both sides because
  `vehicle_control_mode` is logged at 2 Hz and the flight hovers on both sides, and cuts estimator
  resets and losses of the measurements that hurt the estimate into separate csvs. It reads the
  localization off the estimator's fusion flags rather than a flag: with `"gps"` the origin is the
  home position and RTK fix losses are cut, with `"mocap"` the origin is the estimator origin, which
  is the motion capture origin, and dropouts of the motion capture pose are cut instead. Then
  `fit_simplified_model.py`
  or `lol_sysid.py` fits the model. Their input paths are constants at the top of the file rather
  than CLI arguments. `fit_simplified_model.py` writes the identified table to
  `results/sysid/params_<model>_<dynamics>_<date>.toml` in the format of crazyflow's
  `dynamics/<dynamics>/params.toml`, so it can be pasted there.
- `sysid/extract_thrust_from_video.py` reads a thrust-stand screen recording in `results/sysid/`.
  The user marks the terminal pane and the display digits, the script detects every printed
  `d.dd` command line, reads its digits (grouped by appearance, the user labels each digit once),
  decodes the seven-segment display before the next command and writes `<video>.csv` after a
  paged review step for correcting unreadable values.
- `throw/collect.py` replays the recorded throws through the training checkpoints and writes
  success curves for evaluating recovery rate.
- `learn2fly/export.py` writes the trained actor as a C header for the onboard firmware.
- `safe_reach/evaluate.py <run>` and `safe_reach/sim.py <run>` take the run number of a training
  call, e.g. `2` for `002_velocity`, and the training seed with `--seed`. `--overlays filter_o3`
  flies the policy with that safety filter, `sim.py --draw_filter` shows what the filter does.
- `safe_reach/sweep.py` evaluates runs over a grid of dotted overrides into one CSV in
  `results/safe_reach/sweeps/`, and `safe_reach/sweep_filter.py` is the two-stage sweep that
  selected the filter presets. Booleans are given to fire as `True` and `False`.
- `safe_reach/sweep_train.py run <sweep>` trains and evaluates the settings of a sweep file in
  `safe_reach/sweeps/` (`example.toml` shows the format), each in a process of its own, and continues
  an interrupted sweep where it stopped. `--dry_run` lists the work first. With `publish = true` every
  setting is a run of its own number with wandb online; otherwise it trains into
  `saves/safe_reach/sweeps/<sweep>/<setting>/`, optionally with offline wandb runs. Results, means and
  a regenerated README (its `## Learnings` kept) go to `results/safe_reach/sweeps/<sweep>/`, and
  `evaluate.py` and `sim.py` take a setting as `<sweep>/<setting>`.
- `vision_obstacles/rl/sweep_train.py` runs the same sweeps for the vision RL runs, with sweep files
  in `vision_obstacles/rl/sweeps/` and results in `results/vision_obstacles/rl/sweeps/<sweep>/`.
  The engine stays in `safe_reach/sweep_train.py`; an experiment plugs in through its
  `Experiment` class (configuration, runs, training, evaluation and table columns).

**Real drone deployment** requires launching in separate terminals first:
```bash
ros2 launch motion_capture_tracking launch.py
python -m drone_estimators.ros_nodes.ros2_node --drone_name cf<drone_id> --legacy
```

A PX4 vehicle takes its pose from MAVROS instead, which the motion capture node feeds directly
through the Holybro launch option of `motion_capture_tracking`:
```bash
pixi run -e sim2real ros2 launch motion_capture_tracking holybro_launch.py
```
It publishes the pose of the `hb1` rigid body straight to `/mavros/vision_pose/pose`, so no relay
node stands between the motion capture system and MAVROS, and leaves the tf tree off, which MAVROS
does not read. The motion capture type, the hostname and the body to topic mapping are
`config/holybro_cfg.yaml` of the package, and the plain `launch.py` still comes up on the tf tree
alone for the Crazyflies. Both launch files pin `ROS_AUTOMATIC_DISCOVERY_RANGE` to `LOCALHOST`, so
the poses stay on the machine that runs the node. The companion computer builds the package as well
(`linux-aarch64` runs `setup_mocap.sh` and `setup_mavros_msgs.sh`, no acados), so the node can run
right next to MAVROS; from a ground station it reaches that MAVROS only with `SUBNET`.

## Architecture

### Module Structure

```
crazyflow_experiments/
├── control/         # Trajectories, controllers, config dataclasses, takeoff and loop timing
├── deploy/          # Radio link to the real Crazyflie and its takeoff routine
├── core/            # Shared RL environments and agents
├── utils/           # Shared paths, ROS helpers and position errors
├── benchmarks/      # Simulator speed benchmarking
├── sim2real/        # Sim-to-real validation pipeline
├── sysid/           # System identification
├── figure8/         # Figure-8 tracking policies (BPTT, PPO)
├── learn2fly/       # Reach-position policies (TD3)
├── throw/           # Throw-and-stabilize policies (BPTT)
├── safe_reach/      # Goal reaching through obstacles with CBF safety filters and rewards (PPO)
├── mppi_obstacles/  # MPPI obstacle avoidance
├── racing/          # Trajectory planning & drone racing
├── vision/          # Vision training, simulation, deployment and scene reconstruction
└── vision_obstacles/ # The vision reach task among randomly placed poles in the splat scene
```

### Shared control and deployment

`control/` holds everything the trajectory-flying experiments have in common. `trajectories.py`
defines the periodic curves registered in `TRAJECTORIES` and `CompositeTrajectory`, which plays
several of them one after another with linear transitions where they lie apart. `config.py`
parses the drone, controller and experiment sections that every config file shares, builds single
trajectories and trajectory sets from them, and maps a controller type to the Crazyflow control
interface it commands. The controllers all implement `controller.py`: `mellinger_controller.py` and
`model_predictive_controller.py` command attitude and collective thrust, `state_controller.py`
plays the trajectory through the state interface. `takeoff.py` builds the ramp to the hover pose,
`loop.py` keeps the control loop on frequency, and `trajectory_visualizer.py` plots a config's
trajectory.

`deploy/` wraps the drones. `crazyflie.py` owns the cflib connection and the ROS state feed,
`deploy/takeoff.py` flies the `control/takeoff.py` trajectory on hardware. `px4.py` is the same
interface for a PX4 vehicle through MAVROS: it streams position or attitude setpoints, converts the
thrust with the measured thrust curve, and reads the onboard estimate, all in a global frame anchored
at the takeoff position with `localization = "gps"` or at the motion capture origin with `"mocap"`,
x north, y west and z up. It watches whichever measurements the estimate rests on, the RTK fix or the
motion capture pose, and lands when they go stale. `experiment.py` runs a flight on either drone:
connect, start take off, track a controller, finish. The takeoff ends in a hover at the start pose, and
`track` records the flight in trajectory time, zero where the trajectory starts. The trajectory sets of `sysid/collect_data.py` end with a zero-size trajectory, a final hover.
The simulation counterpart is `control/simulator.py`, which builds the same observation dict from
the sim state, so controllers see identical inputs in simulation and on the drone.

### Key Dependencies

- `crazyflow`: Core JAX differentiable simulator.
  Also provides the drone dynamics (`crazyflow.dynamics`), onboard controllers
  (`crazyflow.control`) and hardware parameters (`crazyflow.drones`)
- `lsy_drone_racing`: Racing environment & utilities, pinned to an exact commit from GitHub
- `submodules/drone-estimators`: State estimation for real drones
- `acados`: Cloned and built by `tools/setup_acados.sh` for the MPC controllers

The remaining submodules are benchmark baselines, installed as editable packages within their
respective Pixi environments.

### RL Experiments

The RL experiments share their building blocks through `core/`. The gymnasium tasks in
`core/envs/` all build on the common `drone_env.py` base, and `core/envs/wrappers.py` supplies
action normalization, observation flattening and action penalties. The Flax policies in
`core/agents/` cover BPTT in a stochastic and a deterministic variant, PPO and TD3.

Each experiment owns its training and deployment code and keeps its checkpoints and
recordings under `saves/<experiment>/` and `results/<experiment>/`, resolved through the constants
in `utils/paths.py` so that no module builds an output path of its own. `figure8/` trains figure-8
tracking with one `train_*.py` per algorithm, `learn2fly/` trains reach-position policies through
`train.py` and exports the actor as a C header with `export.py`, and `throw/` trains
throw-and-stabilize policies through `train.py`.

`safe_reach/` reads its whole run from `config.toml` through `safe_reach/config.py`: every table
becomes a frozen dataclass whose fields are exactly the table's keys, so unknown or missing keys
raise on load and the values live only in the TOML file. Variants of a run are overlay files in
`safe_reach/configs/` holding just the keys they change, merged over the base in order, and single
values are overridden with dotted keys, which fire passes through from the command line
(`--drone.dynamics first_principles`). `Config.flat()` gives the same dotted keys for wandb. The
section dataclasses live next to the code that reads them: `[env]` and `[reward]` are
`ObstacleReachParams` and `ObstacleReachReward` of `core/envs/obstacle_reach_env.py`, `[penalties]`
is `PenaltyConfig` of `safe_reach/envs.py`, `[cbf_reward]` is `CBFRewardConfig` of
`safe_reach/cbf/reward.py`, `[filter]` is `FilterConfig` of `safe_reach/cbf/filter.py`.

`ObstacleReachEnv` places random cylinders in a field and fixed fence posts on both sides of it,
which the drone cannot pass, and resets finished worlds within the step. Every reward term is
reported per world in `info["reward_terms"]`, and the outcome of each episode (crash cause, whether
and when it came within `reach_radius` of the goal, smallest clearance, length) in `info["episode"]`,
valid where an episode ends. Wrappers that change the reward add their terms through
`core.envs.wrappers.add_reward_terms`, as `AngleReward` and `ActionPenalty` do, so a step's reward is
always the sum of its reported terms. `safe_reach/envs.py` builds the wrapper stack of the runs.
`safe_reach/cbf/barrier.py` defines the barrier h = d - (r_obstacle + r_drone + margin) of the
obstacles once, and every barrier reward term and the safety filter evaluate it with their own
margin; `CBFReward` adds the barrier reward terms on top of the task reward.

The safety filter works in accelerations. `cbf/model.py` reads the acceleration model from the
`so_rpy` parameters of the drone, whatever dynamics the simulator integrates, including the
attitude lag tau = 2 zeta / omega. `cbf/constraints.py` turns the barrier into linear constraints
n^T a_cmd >= b on the commanded acceleration, of order 2 or of order 3 with the lag, and
`check_command` rates a command against the K nearest obstacles, the building block of the filter
and of reward terms on the barrier conditions. `CBFFilter` in `cbf/filter.py` sits directly on the
environment when `filter.enabled`, solves the 2-D QP of the K constraints exactly by enumerating
its candidates, adds the floor barrier and reports its activity in `info["filter"]`, which training
logs as `filter/*` and evaluation per episode. Its rates, margin and lag are array leaves
(`FilterParams`), so `set_filter_params` changes them without compiling again. The presets F2, O3
and O3A are overlays in `safe_reach/configs/`, and with `filter.intervene` off the filter only
reports what it would do. `filter.fraction` restricts the intervention to a fixed share of the
worlds (world i of n where (i + 0.5) / n < fraction), the others report only.

`CBFReward` in `cbf/reward.py` sits above the filter and adds three terms: the velocity term on
the state a step ends in, the violation term on the policy's command in the state it is given in
(order 2 with the settled or the predicted acceleration of `cbf/model.py:predicted_acc`, or order 3,
whose constraints with the filter's rates the filtered command satisfies), and the intervention
term on the filter's correction. The four CBF-RL modes (nominal, reward only, filter only, dual)
are overlay combinations, listed in the safe_reach README.

`safe_reach/ppo.py` holds the PPO algorithm with its `[ppo]` and `[train]` sections:
`make_train_chunk` compiles `train.log_interval` iterations (rollout, GAE, update) into one jitted
function that returns only scalar metrics per iteration. Crashes terminate the return, timeouts are
bootstrapped with the value of `info["final_obs"]` unless `ppo.bootstrap_truncation` is off.
`ppo.min_std` floors the action noise in the core `ActorNet` (0 = off, the default), against the
noise collapse that an intervening filter causes in training (safe_reach README), and
`update_policy` holds the learned log std on the floor, where its gradient stays alive.
`ppo.min_std_decay` (`exponential`, `cosine`) lets that floor decay from the initial std to
`min_std` over the run, computed per iteration by `ppo.min_logstd`.
`train.py` loops over the chunks, logs every iteration to wandb and to
`results/safe_reach/<run>/train_s<seed>.parquet`, evaluates every `train.eval_interval` steps,
with a training filter made passive (`train.EVAL_OVERRIDES`) since the policies are meant to fly
without one, and keeps the final and the best checkpoint per seed. `runs.py` gives
every training call a run ID, the next free number and its name (`017_dual_aggr`), shared by the
wandb runs (`017_dual_aggr_s0`, group `017_dual_aggr`), the checkpoints in
`saves/safe_reach/<run>/s<seed>[_best].ckpt` and the evaluations in `results/safe_reach/<run>/`.
`policy.py` saves checkpoints with the full configuration, run ID, wandb run and git commit, and
loads them back into the training configuration, which overlays and dotted overrides can change
on purpose. Keys added to the configuration later are listed in `config.ADDED_KEYS` with the value
that keeps an older run's behaviour, and `config.upgrade` fills them in on loading, so new keys
need an entry there. `evaluate.py` and `sim.py` take a run by its number and the training seed with
`--seed`. The settings of a training sweep are runs as well: `runs.toml` in the sweep's results
folder maps every setting to its run ID, a numbered one when the sweep is published, otherwise
`sweeps/<sweep>/<setting>`, a folder below `saves/safe_reach/`, and `runs.find_run` resolves
`<sweep>/<setting>` through it. `sweep_train.py` starts one process per setting, since a single
process keeps the compiled programs of every setting and runs out of memory.

`vision_obstacles/` is the vision reach task of `vision/` with upright poles in the splat scene.
Its environment `VisionObstacleEnv` lives in `vision_obstacles/env.py` rather than in `core/envs/`,
so `vision/` and `core/` stay untouched: it derives from `VisionReachEnv` for the constants the
expert reads, and its `create` is a copy of `VisionReachEnv.create` with the obstacles added. Every
world draws `ObstacleParams.n_obstacles` poles at each reset, clear of start and goal
(`obstacles.py`), and touching one ends the episode, decided by the exact distance to the capped
cylinder, `cylinder_sdf`. The poles are gaussians built once in the pole frame, and
`env.build_render_fn` appends one block per pole to the scene and moves block k onto pole k of each
world through the `gaussian_transforms` of `splax.render`. The pole positions stay in the
environment state as privileged information; the policy sees the poles only in its frames.
`view.py` flies the expert of `vision/expert.py` among the poles in the splat viewer, or a policy:
of `vision/` (`--policy`), a state run (`--state_run`) or a vision run of `rl/` (`--vision_run`,
in the environment of its configuration with the number of poles changed).

`vision_obstacles/rl/` learns the vision task with safe_reach's PPO (`safe_reach/ppo.py`), configured
like safe_reach through `rl/config.toml` and overlays in `rl/configs/`. The `actor` key separates the
runs: the state actor (`StateTask` in `rl/envs.py`) sees 25 state values and runs with the renderer
switched off (`render_frames=False` of `VisionObstacleEnv.create`), so it trains at the speed of
safe_reach. Its reward terms are computed on `info["final"]`, the state a step ended in before the
automatic reset, and it acts in the vision policy's action space, so `rl/policy.py:make_expert` can
use a trained state policy as an expert. `rl/dagger.py --teacher <run>` trains `vision/train.py`'s
DAgger with that policy labelling in place of the analytic expert (`make_teacher`, which hands it
the true state and the command flown last). Runs are numbered, stored and logged per actor type:
`saves/vision_obstacles/rl/<actor>/<run>/`, `results/vision_obstacles/rl/<actor>/<run>/`, wandb
project `vision-obstacles-rl-<actor>`. The evaluation scores the first episode of 1024 worlds with
`vision/train.py:score` on the episode seed of the DAgger baseline's evaluation.

The vision actor (overlay `vision`) is asymmetric: `StateTask(frames=True)` observes a dict with
`actor` (the frame stack as uint8, gyro, accelerometer, goal in the world frame, last command) and
`critic` (the 25 state values). `rl/agent.py` builds it as core's PPO agent with the baseline's CNN,
a learned log std and the state head, whose L1 loss enters PPO through the optional
`logprob_and_aux` hook of `safe_reach/ppo.py:update_policy`, which also logs the gradient norms of
both losses on the encoder. `checkpoints.interval` keeps intermediate checkpoints
(`s<seed>_10M.ckpt`, `load_policy(..., step=)`), and `checkpoints.init` (with `init_step`) starts
every seed from the weights of a trained run of the same actor type, with fresh optimizers, for
fine-tuning.

Experiments that run on hardware follow the same convention, where `controller.py` wraps the trained
policy, `deploy.py` flies it and `sim.py` runs it in simulation.

### Errors

`utils/errors.py` is the one place that defines position errors: `tracking_error` and
`tracking_rmse` of a flight against its trajectory, `sim2real_rmse` between a simulated flight,
interpolated onto the real flight's timestamps, and the real one, and `run_mask` to select the
tracked runs of a periodic trajectory.
Evaluation scripts and tests that report such an error call these instead of computing their own.

### Configuration Files

| File | Purpose |
|---|---|
| `crazyflow_experiments/sim2real/config.toml` | Drone model in `[drone]`, radio settings in `[drone.cf]`, MAVROS settings in `[drone.px4]`, physics backend, controller type, trajectory, experiment params |
| `crazyflow_experiments/figure8/config.toml` | Crazyflie, controller (`ppo`, `bptt` or `mpc`) and trajectory of the figure-8 flights |
| `crazyflow_experiments/learn2fly/config.toml` | Crazyflie and trajectory of the reach-position flights, in simulation and with the onboard TD3 policy |
| `crazyflow_experiments/throw/config.toml` | Drone and control frequency for the throw experiment |
| `crazyflow_experiments/safe_reach/config.toml` | Drone model and dynamics, obstacle layout and episodes, task reward, penalties, barrier reward terms, safety filter, PPO and training schedule of the safe reach runs; variants and filter presets as overlays in `safe_reach/configs/` |
| `crazyflow_experiments/safe_reach/sweeps/*.toml` | Training sweeps of `sweep_train.py`: seeds, publishing, evaluation conditions, settings and grids |
| `crazyflow_experiments/mppi_obstacles/config.toml` | MPPI parameters, cost weights and obstacle layout |
| `crazyflow_experiments/vision/config.toml` | Drone and manual control interface for camera data collection |
| `crazyflow_experiments/sysid/config.toml` | Drone as in the sim2real config, controller, origin and trajectory set of the identification flight |
| `crazyflow_experiments/sysid/config_drones.toml` | Mass, pwm range, thrust curve and thrust limits of every drone model, one table per model, read by every experiment through `control.config.drone_params` |
| `crazyflow_experiments/sysid/config_trajectories.toml` | The `[trajectory_sets]` of the identification flights |
| `crazyflow_experiments/racing/config/track.toml` | Controller file, track layout, deployment checks |

## Code Style

- Type hints required on all functions
- No `try/except`. Fail early with explicit exceptions
- Use `pathlib` over `os`
- Use f-strings for string formatting
- Google-style docstrings
- Line length: 100 characters
- Ruff enforces: `E4`, `E7`, `E9`, `F`, `I`, `D`, `TCH`, `ANN`, `T20` (except `ANN401`)
- Array API is enabled for scipy, so Rotations and Transforms work with JAX arrays

## Special Setup Notes

**IsaacGym**: Not available from PyPI, and pixi resolves its path while solving the `aerial-gym`
environment. Run `pixi run --frozen setup-isaacgym` before `pixi install`.

**Activation builds**: The first entry into an environment builds its native dependencies, which
takes a while. `setup_mocap.sh` builds `motion_capture_tracking` into `ros_ws/`,
`setup_acados.sh` builds acados into `acados/`, `setup_mavros_msgs.sh` builds `mavros_msgs` into
`ros_ws/` (robostack has no package for it).

**Patched submodule**: Activation patches the build files of `flightmare` and compiles flightlib in
place. The submodule is marked `ignore = dirty`, so its working tree is always modified. The patch
is applied through the `git apply --reverse --check` idiom, so activation is idempotent and fails
loudly once the pinned upstream moves out from under the patch.

**CrazySim**: The only simulator that cannot be reached from a Pixi environment. It runs in the
container built from `sim2real/CrazySimDocker`, see the README.

**CUDA**: `vision` requires CUDA 12, and `aerial-gym`, `diff-aero` and the RL
environments require CUDA 12.1.

**Outputs**: Diagnostic plots go to `plots/`, results to `results/`, model saves to `saves/`, all resolved
through `utils/paths.py`.
