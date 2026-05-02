# Project Restore Log

Date: 2026-05-02 UTC
Workspace: `/root/wanghr_rl/wanghr_rl`

## Scope

Restore the headless `train_gpu` project to a runnable state and record the verification process.

## Findings

1. The extracted workspace is not a Git repository, so project history is unavailable in this environment.
2. The actual project root is `/root/wanghr_rl/wanghr_rl`.
3. The headless training stack is runnable on CPU in the current environment.
4. The Gazebo evaluator remains an external dependency and still requires the ROS workspace referenced by `TRAIN_GPU_LEGACY_DEPTH_DIR`.

## Verification Performed

1. Ran `python -m train_gpu.scripts.train_depth_gpu --device cpu --num_envs 4 --total_steps 16 --start_timesteps 8 --batch_size 4`.
Result: completed successfully and wrote artifacts to `train_gpu/runs/depth_td3/`.
2. Ran `python -m train_gpu.scripts.rollout_depth_gpu --mode manual --steps 5 --output_dir /tmp/wanghr_rollout_smoke`.
Result: completed successfully and wrote `trajectory.csv` and `summary.json`.
3. Ran `python -m compileall /root/wanghr_rl/wanghr_rl/train_gpu`.
Result: all package files compiled successfully.
4. Ran `python -m train_gpu.scripts.compare_with_gazebo --help` and `python -m train_gpu.scripts.eval_depth_gpu --help`.
Result: both module entry points resolve correctly.

## Changes Applied

1. Added `train_gpu/scripts/smoke_test_headless.py` for repeatable end-to-end headless verification.
2. Updated `README.md` with a local smoke-test command and explicit note about the ROS/Gazebo dependency boundary.

## Current Status

The headless path is restored and usable for local CPU validation. The legacy Gazebo path is not self-contained in this repository and still depends on an external ROS runtime.
