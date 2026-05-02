# Task Progress - 2026-04-30

## Scope

Current task: consolidate the V1 AUV depth-control GPU-vectorized training path under `train_gpu/`, while keeping the legacy Gazebo validation chain intact.

## Status

| Area | Status | Notes |
| --- | --- | --- |
| Headless env baseline | done | `DepthSingleEnv` and `DepthVectorEnv` already existed and remain usable. |
| TD3 batched training path | done | CPU smoke training runs successfully. |
| Headless rollout entry | done | Added `scripts/rollout_depth_gpu.py`. |
| Offline alignment replay | done | `compare_with_gazebo.py` now supports `--backend legacy` and `--backend headless`. |
| Initial-state replay support | done | Added reset-time `initial_state(s)` injection for deterministic replays. |
| Human-readable training summary | done | `train_depth_gpu.py` now writes `train_summary.json`. |
| Docs sync | done | Updated design and benchmark notes to match current implementation. |
| CUDA verification | pending | Local machine has no CUDA available. |
| Gazebo policy round-trip | pending | Not locally verified in this session. |
| Independent reviewer gate | blocked | Reviewer sub-agent was rate-limited by platform `429`. |

## Code Changes

### Environment

- `envs/depth_vector_env.py`
  - `reset()` now accepts `initial_states=...`.
  - Supports scalar reset state, masked batch reset state, or full `[num_envs, state_dim]` input.
- `envs/depth_single_env.py`
  - `reset()` now accepts `initial_state=...`.

### Scripts

- `scripts/compare_with_gazebo.py`
  - Added `--backend legacy|headless`.
  - Headless backend now replays trajectories through the actual `train_gpu` env instead of only the legacy numpy reference.
  - Writes backend metadata and `done_step` style diagnostics.
- `scripts/rollout_depth_gpu.py`
  - New script for minimal single-env headless rollout.
  - Supports `manual` and `policy` modes.
  - Writes `trajectory.csv` and `summary.json`.
- `scripts/train_depth_gpu.py`
  - Still runs the same batched TD3 training loop.
  - Now also writes `train_summary.json` with args, env config, summary, and artifact paths.

### Docs

- `docs/gpu_vector_env_design.md`
  - Added reset injection and script-surface notes.
- `docs/benchmark_summary.md`
  - Synced with current local verification results and remaining gaps.

## Local Verification

### 1. Syntax

- `python3 -m py_compile` passed for the touched `envs/` and `scripts/` files.

### 2. CPU training smoke

Command:

```bash
/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/train_depth_gpu.py \
  --device cpu \
  --num_envs 8 \
  --total_steps 64 \
  --max_steps 16 \
  --start_timesteps 8 \
  --batch_size 8 \
  --train_updates_per_step 1 \
  --output_dir /tmp/train_gpu_smoke_v2 \
  --save_model
```

Result:

- completed successfully
- throughput: about `314.18 steps/s`
- artifacts:
  - `/tmp/train_gpu_smoke_v2/train_summary.pt`
  - `/tmp/train_gpu_smoke_v2/train_summary.json`
  - `/tmp/train_gpu_smoke_v2/td3_depth_final_*`

### 3. Headless rollout smoke

Command:

```bash
/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode manual \
  --steps 8 \
  --manual_actions 0.5,-0.5 \
  --fixed_aim_depth 8.0 \
  --device cpu \
  --output_dir /tmp/train_gpu_rollout_smoke
```

Result:

- completed successfully
- artifacts:
  - `/tmp/train_gpu_rollout_smoke/trajectory.csv`
  - `/tmp/train_gpu_rollout_smoke/summary.json`

### 4. Headless alignment replay smoke

Command:

```bash
/home/agn/.mamba/envs/auvrl/bin/python3 train_gpu/scripts/compare_with_gazebo.py \
  --trajectory_csv train_runs/diagnostics_manual_smoke/trajectory.csv \
  --summary_json train_runs/diagnostics_manual_smoke/summary.json \
  --output_dir /tmp/train_gpu_compare_headless_smoke_local \
  --episode action_0.50 \
  --backend headless \
  --device cpu
```

Result:

- completed successfully
- `done_step: None`
- key metrics for `action_0.50`:
  - depth RMSE: `6.445936559247964e-05`
  - pitch RMSE: `0.03520957794571168 deg`
  - q RMSE: `0.08933594288540703 deg/s`
  - reward RMSE: `0.00010299653920517942`

## Known Risks

- No CUDA on this machine, so GPU training and GPU throughput are still unverified.
- No live Gazebo policy replay was executed in this session.
- Existing long-horizon manual alignment evidence still shows drift on the `pm1_200` artifact.
- Reviewer sub-agent did not return because of platform rate limiting, so final QA gate was performed by the lead session only.

## Recommended Next Steps

1. Run `train_depth_gpu.py` on a CUDA-capable machine and record real GPU throughput.
2. Use `eval_depth_gpu.py --mode policy` with a produced checkpoint to validate the round-trip back into Gazebo.
3. Investigate long-horizon drift exposed by `diagnostics_manual_pm1_200`.
4. If needed, tighten V1 defaults further around fixed `8m` target depth and `random_rudder=False` for all baseline evidence runs.
