# Benchmark Summary

## Template

- Date:
- Operator:
- Scenario:
- Command(s):
- Input artifact(s):
- Output artifact(s):
- Success criteria:
- Metrics:
- Notes / assumptions:

## Local Status (2026-04-30)

### Scope

- `train_gpu/envs/` and `train_gpu/algorithms/` provide the native headless path.
- `train_gpu/scripts/train_depth_gpu.py` now emits both checkpoint files and a human-readable `train_summary.json`.
- `train_gpu/scripts/rollout_depth_gpu.py` provides a single-env headless rollout entry point that writes `trajectory.csv` and `summary.json`.
- `train_gpu/scripts/compare_with_gazebo.py` can now replay against either the legacy numpy reference or the actual headless `train_gpu` env.
- The legacy Gazebo chain under `src/multibeam_sonar_docking/.../depth_control` was not modified.

### Verified Locally

- `python3 -m py_compile` on the touched `train_gpu` env and script files.
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/train_depth_gpu.py --device cpu --num_envs 8 --total_steps 64 --max_steps 16 --start_timesteps 8 --batch_size 8 --train_updates_per_step 1 --output_dir /tmp/train_gpu_smoke_v2 --save_model`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/rollout_depth_gpu.py --mode manual --steps 8 --manual_actions 0.5,-0.5 --fixed_aim_depth 8.0 --device cpu --output_dir /tmp/train_gpu_rollout_smoke`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/eval_depth_gpu.py --help`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/compare_with_gazebo.py --help`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/compare_with_gazebo.py --trajectory_csv train_runs/diagnostics_manual_smoke/trajectory.csv --summary_json train_runs/diagnostics_manual_smoke/summary.json --output_dir /tmp/train_gpu_compare_smoke`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/compare_with_gazebo.py --trajectory_csv train_runs/diagnostics_manual_smoke/trajectory.csv --summary_json train_runs/diagnostics_manual_smoke/summary.json --output_dir /tmp/train_gpu_compare_headless_smoke_local --episode action_0.50 --backend headless --device cpu`
- `/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/compare_with_gazebo.py --trajectory_csv train_runs/diagnostics_manual_pm1_200/trajectory.csv --summary_json train_runs/diagnostics_manual_pm1_200/summary.json --output_dir /tmp/train_gpu_compare_pm1_200`

### Not Verified Locally

- A live Gazebo rollout through `eval_depth_gpu.py`.
- Policy checkpoint evaluation through a real ROS/Gazebo session.
- Any GPU throughput, vectorized env throughput, or training benchmark.

### Honest Readout

- This machine still cannot prove CUDA training or live Gazebo round-trip validation, so the migration is not fully closed here.
- The old diagnostic artifacts do not store an explicit initial state, so some local compare runs still have to assume the legacy zero state. The new evaluation and rollout artifacts write a step-0 row and per-episode `initial_state` to remove that ambiguity going forward.
- Small errors on the short manual artifact are useful smoke evidence, but they are not proof that `train_gpu` migration succeeded.
- The headless compare path now exercises the actual `train_gpu` env implementation instead of only the legacy numpy mirror.
- Migration success still requires vectorized throughput measurements, CUDA execution on a machine with GPU access, and a round-trip policy validation back into Gazebo.

### Local Results

- `train_depth_gpu.py` CPU smoke completed 64 steps and wrote checkpoints plus `/tmp/train_gpu_smoke_v2/train_summary.json`.
- Reported CPU smoke throughput: `314.18 steps/s` with `num_envs=8`.
- `rollout_depth_gpu.py` wrote `/tmp/train_gpu_rollout_smoke/trajectory.csv` and `/tmp/train_gpu_rollout_smoke/summary.json` for manual `action_0.50` and `action_-0.50` rollouts.
- `diagnostics_manual_smoke` stayed close to the legacy reference over 10 steps.
- `action_0.50`: depth RMSE `6.45e-05 m`, pitch RMSE `0.0352 deg`, q RMSE `0.0893 deg/s`, reward RMSE `1.03e-04`.
- `action_-0.50`: depth RMSE `1.53e-04 m`, pitch RMSE `0.00972 deg`, q RMSE `0.0776 deg/s`, reward RMSE `2.44e-04`.
- `diagnostics_manual_smoke` also stayed close when replayed through the actual headless env backend.
- `action_0.50` headless backend: depth RMSE `6.45e-05 m`, pitch RMSE `0.0352 deg`, q RMSE `0.0893 deg/s`, reward RMSE `1.03e-04`.
- `diagnostics_manual_pm1_200` exposed large long-horizon drift.
- `action_1.00`: depth RMSE `4.00 m`, pitch RMSE `93.0 deg`, q RMSE `3.43 deg/s`, reward RMSE `4.95`.
- `action_-1.00`: depth RMSE `0.0351 m`, pitch RMSE `88.6 deg`, q RMSE `3.46 deg/s`, reward RMSE `0.0562`.
- Interpretation: the short smoke trace is aligned closely enough for a basic regression check, but the 200-step manual trace is not close enough to claim robust long-horizon alignment.
