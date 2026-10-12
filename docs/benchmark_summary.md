# Benchmark Protocol

## Goal

Compare TD3, PPO, PD, and ADRC under the same AUV depth-control environment and action convention.

## Required alignment

- Same task preset and target depth.
- Same initial state and reset distribution.
- Same dynamics, `dt`, actuator limits, and action mode.
- Same success, failure, and truncation rules.
- Same rollout length and metric window.

## Primary metrics

- `final_depth`
- `max_depth`
- `peak_overshoot`
- `tail_mean_abs_depth_error`
- `tail_mean_abs_depth_rate`
- `tail_mean_abs_pitch_deg`
- `tail_mean_abs_stern_deg`
- `first_hit_step`
- `tail_hold_pass`
- `terminal_code`
- `rollout_end_reason`

Tail-window metrics are diagnostics, not strict steady-state proof. A truncated rollout is not a success merely because `terminal_code` is zero.

## Reproducible command

```bash
auv-benchmark \
  --task_preset stage1_reach_v1 \
  --td3_runtime_preset debug_fast_v1 \
  --ppo_runtime_preset debug_fast_v1 \
  --rollout_steps 64 \
  --output_dir runs/benchmark_debug
```

The command writes `comparison.json`, `comparison.md`, and per-algorithm logs under the selected output directory. These outputs are local artifacts and are ignored by Git.

## Evidence policy

A short CPU smoke run only proves that the code path launches. It does not prove training quality, GPU throughput, long-horizon dynamics fidelity, or real-vessel transfer.
