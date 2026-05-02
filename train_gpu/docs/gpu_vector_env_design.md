# GPU Vector Env Design V1

## Scope

V1 keeps the training env fully headless:

- no ROS imports
- no Gazebo dependency in the runtime path
- torch-only dynamics, reward, and observation helpers under `train_gpu/envs/`

The package already exposes `DepthSingleEnv` and `DepthVectorEnv`, but the design center is the
shared helper layer so the single-env and batched-env wrappers use the same equations and limits.

## State and Action Conventions

The env-facing state tensor layout is:

`[x, y, depth, roll, pitch, yaw, u, v, w, p, q, r]`

This matches the semantics used by `ArmsAUVDepthControlSixDOFEnvR`, where pose and body rates are
tracked separately from the raw model-function argument order.

The underlying legacy dynamics function in `armsauv2_model.py` takes
`[u, v, w, p, q, r, x, y, z, phi, theta, psi]`. `envs/dynamics.py` keeps the real coefficients and
sign conventions from that source, but maps them onto the env-facing tensor layout above.

Policy action remains a single normalized stern command in `[-1, 1]`.

- stern command: `stern = action * 20 deg`
- propeller command: fixed `2.4` by default
- rudder command: `0.0` by default, with optional uniform random sampling in the shared utilities

Sign conventions are the same as the legacy non-ROS simulator path:

- `depth` is positive downward
- `y`, `v`, `w`, `pitch`, `yaw`, `q`, and `r` are already in the corrected env frame
- all stored angles are radians

## Observation Contract

The normalized observation stays aligned with `ArmsAUVDepthControlSixDOFEnvR`:

`[depth_error, pitch_deg, u, v, w, p, q, r]`

where:

- `depth_error = depth - target_depth`
- `pitch` is converted to degrees before normalization
- `p`, `q`, and `r` remain in radians or radians per second

Default normalization limits are the legacy values:

- depth: `20.0`
- pitch: `50 deg`
- `u`: `0.6`
- `v`: `0.0018`
- `w`: `0.106`
- `p`: `5 deg/s`
- `q`: `0.2 rad/s`
- `r`: `25.6 deg/s`

## Dynamics

`armsauv_dynamic_six_dof_torch()` is a batched torch port of
`src/auv_description/scripts/armsauv2_model.py::armsauv_dynamic_six_dof`.

Preserved behavior:

- exact hydrodynamic coefficients and added-mass terms
- control-force channels for `prop`, `stern`, and `rudder`
- Euler integration with the same translational and angular updates
- angle wrapping consistent with the legacy helper, i.e. `(-pi, pi]`
- depth floor at `0.0`
- the same simplified roll channel: returned `roll` and `p` are forced back to zero each step

The helper accepts either a single state or a batch. Scalars for `prop`, `stern`, and `rudder`
broadcast across the batch.

## Reward

`compute_depth_reward()` now mirrors the current ROS/Gazebo trainer reward structure rather than
the older simplified GPU placeholder:

- depth term: `-reward_depth_coeff * abs(depth - target_depth)`
- pitch term: `-reward_pitch_coeff * abs(pitch_deg)`
- pitch-rate term: `-reward_q_coeff * abs(q_deg_s)`
- stern-delta term: `-reward_elevator_delta_coeff * action_scale * abs(delta_stern_deg)`
- stern-magnitude term: `-reward_elevator_mag_coeff * action_scale * abs(stern_deg)`
- overshoot term:
  `-reward_overshoot_coeff * (overshoot + reward_target_overshoot_linear_coeff * target_overshoot + 2 * target_overshoot^2)`
- proximity term: continuous dual attraction
  `near_bonus + mid_bonus`, with overshoot-side attenuation
- progress term: `reward_progress_coeff * progress_scale * (prev_abs_err - cur_abs_err)`
- stall term: `-reward_stall_penalty` when still far from target but almost not progressing
- success bonus: applied once `success_hold_steps` is satisfied

The continuous proximity term matches the current ROS branch:

- `near_scale = clip(base + slope * target_depth, min, max)`
- `mid_scale = clip(base + slope * target_depth, min, max)`
- `near_bonus = near_gain * exp(-(abs_err / near_scale)^near_alpha)`
- `mid_bonus = mid_gain * exp(-(abs_err / mid_scale)^mid_alpha)`

The old tiered proximity thresholds remain in the config surface only for compatibility with
historical logs. The active GPU reward path uses the continuous dual form.

## Reset and Termination Defaults

The shared config now defaults to the original target-depth semantics:

- sampled target depth in `[2.0, 20.0]`
- optional fixed target depth override
- `dt = 0.1`
- `max_steps = 1000`

The vector env wrappers now make the legacy reward/done rules explicit with:

- success hold:
  `abs_err < success_depth_threshold` and `abs(pitch) < success_pitch_limit`, repeated for
  `success_hold_steps`
- failure depth limit:
  `depth > target_depth + failure_depth_margin`
- horizon cap
- hard safety cap:
  `depth > min(depth_limit, safety_depth_multiplier * target_depth)`
- NaN state detection

This keeps the GPU path aligned with the current six-DOF trainer semantics rather than the earlier
GPU-only simplification.

For deterministic diagnostics, `DepthVectorEnv.reset()` and `DepthSingleEnv.reset()` also accept
an `initial_states` or `initial_state` override. This keeps the normal zero-state reset behavior
for training, but allows trajectory replay tools to inject a prescribed step-0 state when checking
alignment against Gazebo artifacts.

## Script Surface

The minimal runnable interfaces under `train_gpu/scripts/` are:

- `train_depth_gpu.py`: batched TD3 training, plus `train_summary.pt` and human-readable
  `train_summary.json` artifacts.
- `rollout_depth_gpu.py`: single-env headless rollout for manual commands or a TD3 actor checkpoint,
  writing `trajectory.csv` and `summary.json`.
- `compare_with_gazebo.py`: offline trajectory replay against either the legacy numpy reference
  (`--backend legacy`) or the actual headless `train_gpu` env (`--backend headless`).
- `eval_depth_gpu.py`: Gazebo-backed evaluation entry point for policy replay through the legacy
  ROS chain.
