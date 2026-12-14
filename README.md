# AUV RL Control Lab

Simulation, classical control, and reinforcement learning for AUV depth control.

This repository is the public research core of the project. It contains a headless Torch-based AUV environment, TD3/PPO training tools, and portable PD/ADRC controller baselines. Hardware drivers, serial links, MAVLink integration, ROS/Gazebo workspaces, real-vessel logs, and actuator deployment code are intentionally excluded.

## MarineRoboLab task plugin

[PD and ADRC tuning, tracking curves and comparison with TD3](docs/controller_benchmark.md)

[Managed evaluation and TD3 with PD demonstrations](docs/pd_guided_v1.md) · [Per-seed results](docs/pd_guided_v1.json)

This repository is the first external task for [MarineRoboLab](https://github.com/Agn4869/MarineRoboLab). The standalone commands below still work without the framework. To use the plugin, install both repositories in the same Python 3.10+ environment. Run from the directory containing both checkouts.

```bash
python -m pip install -e ./MarineRoboLab -e ./auv-rl-control-lab
marinerobolab list-envs
python auv-rl-control-lab/examples/marinerobolab_depth.py
marinerobolab train MarineRoboLab-AUV-Depth-v0 --output_dir runs/auv-td3
marinerobolab play MarineRoboLab-AUV-Depth-v0 --run runs/auv-td3 --output_dir runs/auv-play
```

The [plugin](src/auv_depth_rl/marinerobolab.py) adapts DepthSingleEnv to a five-value step and delegates training to the existing vectorized TD3 implementation. The PD example checks a 3 m target with the stage1_reach_v1 configuration. TD3 uses debug_fast_v1 by default. A short run tests checkpoint creation and replay. It does not establish convergence.

Replay loads the final actor and environment settings from the training directory. Use trusted checkpoints. Check `episodes.policy_eval.end_reason` in summary.json. Successful holds report `success_hold`. Other outcomes include `timeout`, `unsafe_depth`, `invalid_state` and `rollout_limit`. Use separate run directories for separate experiments.

## What is included

- Simplified six-DOF AUV dynamics implemented with Torch.
- Single-environment and vectorized depth-control environments.
- Custom TD3 with replay, elite-episode sampling, behavior-cloning guidance, and checkpoint recovery.
- PPO baseline under the same environment and benchmark contract.
- Portable normalized PD and ADRC baselines.
- Manual and policy rollout artifacts: CSV trajectories, JSON summaries, and plots.
- CPU/GPU Docker definitions for the headless path.

## Layout

```text
src/auv_depth_rl/
├── algorithms/       TD3 and replay components
├── controllers/      PD and ADRC baselines
├── envs/             dynamics, observations, reward, and environments
├── cli/              training, rollout, benchmark, and smoke commands
├── artifacts.py      artifact and evaluation helpers
└── presets.py        task and runtime presets

docs/                 design notes and selected experiment history
scripts/              optional research helpers
runs/                 local outputs; ignored by Git
```

## Install

Create a clean Python environment, install a Torch build suitable for the machine, then install the package:

```bash
python -m pip install -e .[ppo]
```

For GPU machines, install the matching CUDA-enabled Torch wheel before the editable install. The project does not select a CUDA build automatically.

## Quick checks

List available task and runtime presets:

```bash
auv-train-td3 --list_presets
```

Run the small end-to-end CPU check:

```bash
auv-smoke-test --device cpu --output_dir runs/smoke_test
```

Run a short manual rollout:

```bash
auv-rollout --mode manual --steps 20 --device cpu --output_dir runs/manual_smoke
```

Run TD3 training:

```bash
auv-train-td3 \
  --task_preset stage1_reach_v1 \
  --runtime_preset debug_fast_v1 \
  --device cpu \
  --output_dir runs/td3_debug
```

Run the PPO/TD3 comparison:

```bash
auv-benchmark \
  --task_preset stage1_reach_v1 \
  --td3_runtime_preset debug_fast_v1 \
  --ppo_runtime_preset debug_fast_v1 \
  --rollout_steps 64 \
  --output_dir runs/benchmark_debug
```

## Controller boundary

The ADRC implementation is a portable mathematical baseline inspired by the field depth-control design. It returns a normalized stern command for simulation. It does not contain sensor calibration, serial communication, MAVLink, GPIO/PWM, or real-vehicle safety logic. The simulator's depth, pitch, stern-angle, and `b0` sign conventions must be validated before using ADRC results as a comparison baseline.

## ROS/Gazebo boundary

The default training and rollout path is headless and does not require ROS or Gazebo. The repository contains two optional compatibility utilities:

- `src/auv_depth_rl/cli/eval_depth.py` imports `rospy` and an external legacy `ArmsAUVDepthControlEnvR` module only when explicitly invoked.
- `src/auv_depth_rl/cli/compare_with_gazebo.py` compares recorded trajectories with either the headless environment or a deterministic legacy reference; it does not launch a ROS/Gazebo workspace itself.

No ROS workspace, `package.xml`, launch files, Gazebo worlds, models, plugins, or hardware drivers are included.

## Current limitations

- The headless dynamics are a research model, not a validated vehicle model.
- The legacy ROS/Gazebo evaluator remains an optional external integration and is not part of the default package.
- Checkpoints and experiment outputs are intentionally not versioned.
- Live hardware deployment is outside the scope of this repository.

## Name

Repository name: `auv-rl-control-lab`.

## License

This project is released under the MIT License. See `LICENSE`.
