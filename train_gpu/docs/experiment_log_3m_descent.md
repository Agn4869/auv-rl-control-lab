# 3m Descent Experiment Log

## Goal

Make headless `train_gpu` learn an obvious descent policy for fixed `3m`, with real code changes and reproducible training / rollout artifacts.

## Starting Evidence

- Existing policies under `8m` and `3m` were not descending effectively.
- `train_gpu/runs/manual_check_3m/summary.json` already showed dynamics were usable:
  - `action_1.00`: `max_depth=1.8853m` in 80 steps
  - `action_0.50`: `max_depth=0.9921m`
  - negative actions mostly stayed on the surface
- That pointed away from “broken dynamics” and toward reset / reward / training setup.

## Code Changes

### Reset shaping

- Added configurable default reset state in `train_gpu/envs/utils.py`:
  - `reset_initial_depth`
  - `reset_initial_depth_jitter`
  - `reset_initial_u`
  - `reset_initial_u_jitter`
- Wired the new default reset state into `train_gpu/envs/depth_vector_env.py`.
- Exposed the same knobs in:
  - `train_gpu/scripts/train_depth_gpu.py`
  - `train_gpu/scripts/rollout_depth_gpu.py`

### Reward shaping

- Added `reward_shallow_progress_scale` in `train_gpu/envs/utils.py`.
- Applied the scale in `train_gpu/envs/reward.py` when the vehicle is still shallower than the target, so progress toward the target matters more before reaching `3m`.

## Main Finding

The strongest training-side issue was update density under vectorized collection.

- With `num_envs=64`, one env loop produces 64 transitions.
- The old successful-looking commands still used `--train_updates_per_step 1`, which means only **1 gradient update per 64 newly collected transitions**.
- Raising `--train_updates_per_step` to `32` immediately changed behavior from “surface hugging / wrong sign” to “clear descent”.

## Experiment Rounds

### R1: reset + reward only, low update density

Train:

```bash
python3 train_gpu/scripts/train_depth_gpu.py \
  --device cuda \
  --num_envs 64 \
  --total_steps 65536 \
  --max_steps 120 \
  --fixed_aim_depth 3.0 \
  --start_timesteps 4096 \
  --batch_size 256 \
  --train_updates_per_step 1 \
  --save_model \
  --output_dir train_gpu/runs/exp_3m_descent_r1_short_train \
  --reset_initial_depth 0.3 \
  --reset_initial_depth_jitter 0.05 \
  --reset_initial_u 0.35 \
  --reset_initial_u_jitter 0.05 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 30.0 \
  --success_hold_steps 5 \
  --success_depth_threshold 0.2
```

Rollout:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_descent_r1_short_train/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_descent_r1_short_train/policy_rollout_3m \
  --reset_initial_depth 0.3 \
  --reset_initial_u 0.35 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 30.0 \
  --success_hold_steps 5 \
  --success_depth_threshold 0.2
```

Result:

- `mean_recent_reward=-4.8690`
- rollout stayed near surface and chose the wrong sign:
  - `final_depth=0.0000m`
  - `max_depth=0.3006m`
  - `action_mean=-0.9657`

### R2: same shaping, increase update density

Train:

```bash
python3 train_gpu/scripts/train_depth_gpu.py \
  --device cuda \
  --num_envs 64 \
  --total_steps 32768 \
  --max_steps 120 \
  --fixed_aim_depth 3.0 \
  --start_timesteps 2048 \
  --batch_size 256 \
  --train_updates_per_step 32 \
  --save_model \
  --output_dir train_gpu/runs/exp_3m_descent_r2_updates32 \
  --reset_initial_depth 0.3 \
  --reset_initial_depth_jitter 0.05 \
  --reset_initial_u 0.35 \
  --reset_initial_u_jitter 0.05 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 30.0 \
  --success_hold_steps 5 \
  --success_depth_threshold 0.2
```

Best rollout from shaped reset:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_descent_r2_updates32/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_descent_r2_updates32/policy_rollout_3m \
  --reset_initial_depth 0.3 \
  --reset_initial_u 0.35 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 30.0 \
  --success_hold_steps 5 \
  --success_depth_threshold 0.2
```

Zero-reset rollout check:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_descent_r2_updates32/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_descent_r2_updates32/policy_rollout_3m_zero_reset \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 30.0 \
  --success_hold_steps 5 \
  --success_depth_threshold 0.2
```

Result:

- `mean_recent_reward=-3.8584`
- first clear learned descent
- shaped reset rollout:
  - `first_hit_3m=115`
  - `final_depth=4.5314m`
  - `max_depth=4.5314m`
  - `action_mean=0.2890`
  - `action_std=0.7195`
- zero-reset rollout:
  - `first_hit_3m=134`
  - `final_depth=4.4658m`
  - `max_depth=4.4658m`
  - `action_mean=0.3036`
  - `action_std=0.7188`

Assessment:
- stronger optimization from the already-descending policy amplifies the overshoot mode instead of fixing it

### Additional local follow-up: reward family comparisons

- `tuned_3m_300k_v5`
  - earlier progress taper (`band=1.5`, `min_scale=0.05`)
  - rollout: `final_depth=4.5311m`
  - verdict: still overshoots, no improvement over the better `v3` behavior

- `tuned_3m_300k_v6_near_target`
  - added explicit near-target scaling for pitch / q / elevator penalties
  - rollout: `final_depth=0.0m`, `max_depth≈0.001m`
  - verdict: over-constrained near-target shaping collapsed back into surface-hugging wrong-sign behavior

## Best Current Result

- Best “minimum success bar” run remains:
  - `train_gpu/runs/exp_3m_descent_r2_updates32`
- Why:
  - it clearly learns to dive through `3m`
  - it works even from the original `0m` reset
  - the dominant improvement came from raising `--train_updates_per_step` to `32`, not from increasingly complex reward penalties

## Current Recommendation

1. Keep the reset-shaping and shallow-progress shaping hooks in the codebase.
2. Use the `R2` training recipe as the current best known configuration for “learn to descend to 3m”.
3. Treat “hold 3m without overshoot” as the next phase; it remains unsolved in this session.

- This round satisfies the minimum success bar: policy now shows an obvious dive to and beyond `3m`, including from the original `0m` reset.
- Remaining issue: it still overshoots and does not hold `3m`.

### R3: add taper / overshoot shaping

Train output: `train_gpu/runs/exp_3m_descent_r3_taper_overshoot`

Key changes:

- `reward_shallow_progress_scale=3.0`
- `reward_progress_taper_ratio=0.35`
- `reward_progress_taper_min_band=0.8`
- `reward_progress_taper_max_band=1.2`
- `reward_progress_taper_min_scale=0.15`
- `reward_overshoot_coeff=2.5`
- `reward_target_overshoot_linear_coeff=1.5`

Result:

- under-dove
- shaped reset rollout:
  - `final_depth=1.1625m`
  - `max_depth=1.1625m`
  - never hit `3m`
- zero-reset rollout:
  - `final_depth=0.8414m`
  - `max_depth=0.8414m`
  - never hit `3m`

Assessment:

- overshoot penalty was too aggressive for this training budget

## 2026-05-02 Follow-up: narrow R2 hold-focused finetunes

### Code hook added

- Added `reward_success_step_bonus` to:
  - `train_gpu/envs/utils.py`
  - `train_gpu/envs/reward.py`
  - `train_gpu/scripts/train_depth_gpu.py`
  - `train_gpu/scripts/rollout_depth_gpu.py`
- Behavior:
  - when the episode is inside the success band, apply a small bonus that grows with the consecutive hold counter
  - intended to make “stay near target for several steps” easier to shape than pure overshoot punishment

### R5: success-step bonus + light near-target penalty finetune

Train output: `train_gpu/runs/exp_3m_hold_r2_finetune_successstep`

Train:

```bash
python3 train_gpu/scripts/train_depth_gpu.py \
  --device cuda \
  --num_envs 64 \
  --total_steps 16384 \
  --max_steps 120 \
  --fixed_aim_depth 3.0 \
  --start_timesteps 0 \
  --batch_size 256 \
  --train_updates_per_step 32 \
  --load_model train_gpu/runs/exp_3m_descent_r2_updates32/td3_depth_final \
  --save_model \
  --output_dir train_gpu/runs/exp_3m_hold_r2_finetune_successstep \
  --reset_initial_depth 0.3 \
  --reset_initial_depth_jitter 0.05 \
  --reset_initial_u 0.35 \
  --reset_initial_u_jitter 0.05 \
  --expl_noise 0.15 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --reward_success_step_bonus 6.0 \
  --success_hold_steps 6 \
  --success_depth_threshold 0.25 \
  --success_pitch_limit_deg 30.0 \
  --reward_near_target_band 0.75 \
  --reward_near_target_pitch_scale 0.25 \
  --reward_near_target_q_scale 0.35 \
  --reward_near_target_elevator_scale 0.15
```

Zero-reset rollout:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_hold_r2_finetune_successstep/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_hold_r2_finetune_successstep/policy_rollout_3m_zero_reset \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --reward_success_step_bonus 6.0 \
  --success_hold_steps 6 \
  --success_depth_threshold 0.25 \
  --success_pitch_limit_deg 30.0 \
  --reward_near_target_band 0.75 \
  --reward_near_target_pitch_scale 0.25 \
  --reward_near_target_q_scale 0.35 \
  --reward_near_target_elevator_scale 0.15
```

Result:

- `mean_recent_reward=-3.8072`
- zero-reset rollout:
  - `first_hit_3m=96`
  - `final_depth=4.5750m`
  - `max_depth=4.5750m`
  - `steps=116`

Assessment:

- failed
- extra success-step reward plus near-target penalties pushed the finetune toward a stronger dive instead of better holding

### R6: success-only short finetune from R2

Train output: `train_gpu/runs/exp_3m_hold_r3_successonly_shortft`

Rationale:

- keep the successful R2 reward family intact
- only change the success definition toward “stay close to 3m for longer”
- keep `train_updates_per_step=32`
- make the finetune short and low-noise to preserve the already-good dive trajectory

Train:

```bash
python3 train_gpu/scripts/train_depth_gpu.py \
  --device cuda \
  --num_envs 64 \
  --total_steps 2048 \
  --max_steps 120 \
  --fixed_aim_depth 3.0 \
  --start_timesteps 0 \
  --batch_size 256 \
  --train_updates_per_step 32 \
  --load_model train_gpu/runs/exp_3m_descent_r2_updates32/td3_depth_final \
  --save_model \
  --output_dir train_gpu/runs/exp_3m_hold_r3_successonly_shortft \
  --reset_initial_depth 0.3 \
  --reset_initial_depth_jitter 0.05 \
  --reset_initial_u 0.35 \
  --reset_initial_u_jitter 0.05 \
  --expl_noise 0.05 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --success_hold_steps 8 \
  --success_depth_threshold 0.2 \
  --success_pitch_limit_deg 32.0
```

Zero-reset rollout:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_hold_r3_successonly_shortft/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_hold_r3_successonly_shortft/policy_rollout_3m_zero_reset \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --success_hold_steps 8 \
  --success_depth_threshold 0.2 \
  --success_pitch_limit_deg 32.0
```

Shaped-reset rollout:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 160 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_hold_r3_successonly_shortft/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_hold_r3_successonly_shortft/policy_rollout_3m_shaped_reset \
  --reset_initial_depth 0.3 \
  --reset_initial_u 0.35 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --success_hold_steps 8 \
  --success_depth_threshold 0.2 \
  --success_pitch_limit_deg 32.0
```

Result:

- `mean_recent_reward=-3.5942`
- zero-reset rollout:
  - `first_hit_3m=157`
  - `final_depth=3.1695m`
  - `max_depth=3.1695m`
  - `steps=160`
  - `|depth-3m|<=0.2` for `8` samples
- shaped-reset rollout:
  - `first_hit_3m=138`
  - `final_depth=3.1340m`
  - `max_depth=3.1340m`
  - `steps=141`

Assessment:

- success
- compared with the old zero-reset `R2` rollout (`final_depth=4.4658m`), the new short finetune cuts the final depth by about `1.30m`
- the most effective change was not heavier penalty shaping, but making the success condition better match the desired “approach 3m and stay nearby” behavior while keeping the finetune extremely conservative

## Updated Best Current Result

- New best run for the stated goal:
  - `train_gpu/runs/exp_3m_hold_r3_successonly_shortft`
- Why:
  - still crosses `3m` from the original `0m` reset
  - zero-reset rollout ends at `3.1695m`, comfortably inside the stage target `<=3.8m`
  - preserves the R2 descent behavior while sharply reducing overshoot

### R4: fine-tune from R2 checkpoint

Train output: `train_gpu/runs/exp_3m_descent_r4_finetune`

Train command differences:

- `--load_model train_gpu/runs/exp_3m_descent_r2_updates32/td3_depth_final`
- `--start_timesteps 0`
- `--expl_noise 0.15`
- `--train_updates_per_step 32`

Result:

- training reward became positive: `mean_recent_reward=8.3709`
- rollout descended faster but overshot harder than R2
- shaped reset rollout:
  - `first_hit_3m=80`
  - `final_depth=4.5568m`
  - `max_depth=4.5568m`
  - `action_mean=0.6532`
- zero-reset rollout:
  - `first_hit_3m=98`
  - `final_depth=4.5373m`
  - `max_depth=4.5373m`
  - `action_mean=0.7033`

Assessment:

- useful confirmation that higher-update training can strongly drive descent
- not chosen as best artifact because overshoot control got worse

## Best Artifact

Best balance in this session:

- training dir: `train_gpu/runs/exp_3m_hold_r3_successonly_shortft`
- rollout dir: `train_gpu/runs/exp_3m_hold_r3_successonly_shortft/policy_rollout_3m_shaped_reset`
- zero-reset rollout dir: `train_gpu/runs/exp_3m_hold_r3_successonly_shortft/policy_rollout_3m_zero_reset`

## Conclusion

- The environment can now not only learn `3m` descent, but also finish much closer to `3m` from the original `0m` reset.
- The most important persistent training fix remains `train_updates_per_step=32` under vectorized collection.
- For this phase, the most effective hold-side change was a conservative success-definition finetune, not stronger overshoot punishment.
- The current best zero-reset rollout crosses `3m` and ends at `3.1695m`, beating the stage target `<=3.8m`.

## Remaining Risks

- The best zero-reset rollout stays within `±0.2m` of the target for `8` samples, but it still runs to the rollout horizon instead of reliably ending via success every time.
- Validation is still limited to the current seed, fixed `3m` target, and the current rollout horizon.
- The shaped reset remains useful for training; more work is still needed to prove equally robust holding across broader reset conditions.

## Post-check: no-early-success diagnosis for current best

Diagnostic rollout:

```bash
python3 train_gpu/scripts/rollout_depth_gpu.py \
  --mode policy \
  --steps 240 \
  --max_steps 240 \
  --fixed_aim_depth 3.0 \
  --device cuda \
  --model_prefix train_gpu/runs/exp_3m_hold_r3_successonly_shortft/td3_depth_final \
  --output_dir train_gpu/runs/exp_3m_hold_r3_successonly_shortft/policy_rollout_3m_zero_reset_noearly \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 0.0 \
  --success_hold_steps 999 \
  --success_depth_threshold 0.2 \
  --success_pitch_limit_deg 32.0
```

Result:

- `final_depth=4.5484m`
- `max_depth=4.5484m`
- termination at `188` steps
- near `3m`, pitch stayed roughly `-25°~-30°`

Assessment:

- the current best artifact is still mainly a success-window result
- without early success, it keeps diving and overshoots to the old failure region

## R7: long-horizon stricter-pitch finetune

Train output: `train_gpu/runs/exp_3m_hold_r4_longhorizon_pitch20`

Train:

```bash
python3 train_gpu/scripts/train_depth_gpu.py \
  --device cuda \
  --num_envs 64 \
  --total_steps 8192 \
  --max_steps 180 \
  --fixed_aim_depth 3.0 \
  --start_timesteps 0 \
  --batch_size 256 \
  --train_updates_per_step 32 \
  --load_model train_gpu/runs/exp_3m_hold_r3_successonly_shortft/td3_depth_final \
  --save_model \
  --output_dir train_gpu/runs/exp_3m_hold_r4_longhorizon_pitch20 \
  --reset_initial_depth 0.3 \
  --reset_initial_depth_jitter 0.05 \
  --reset_initial_u 0.35 \
  --reset_initial_u_jitter 0.05 \
  --expl_noise 0.03 \
  --reward_progress_coeff 5.0 \
  --reward_shallow_progress_scale 4.0 \
  --reward_action_scale_far 0.1 \
  --reward_elevator_delta_coeff 0.0015 \
  --reward_elevator_mag_coeff 0.0001 \
  --reward_stall_penalty 0.15 \
  --success_bonus 60.0 \
  --success_hold_steps 10 \
  --success_depth_threshold 0.2 \
  --success_pitch_limit_deg 20.0
```

Result:

- `mean_recent_reward=-6.0768`
- standard zero-reset rollout: `final_depth=4.5225m`
- no-early-success rollout: `final_depth=4.5225m`

Assessment:

- failed
- increasing horizon and tightening pitch success alone did not change the underlying dive-through behavior

## R8: near-target curriculum without reward code change

Train output: `train_gpu/runs/exp_3m_hold_r5_neartarget_curriculum`

Train highlights:

- start closer to the target: `reset_initial_depth=2.2±0.5`
- higher initial forward speed: `reset_initial_u=0.8±0.1`
- stronger overshoot punishment and progress taper near target

Result:

- `mean_recent_reward=-9.9385`
- standard zero-reset rollout: `final_depth=4.5671m`
- no-early-success rollout: `final_depth=4.5671m`

Assessment:

- failed
- the near-target curriculum, by itself, pushed the policy toward a more aggressive dive and hurt transfer back to the original `0m` reset

## Reward code change: smooth near-target penalty scaling

Files:

- `train_gpu/envs/utils.py`
- `train_gpu/envs/reward.py`
- `train_gpu/scripts/train_depth_gpu.py`
- `train_gpu/scripts/rollout_depth_gpu.py`

Change:

- reintroduced `reward_near_target_*` controls as zero-default options
- implemented them as smooth multipliers that ramp up pitch, `q`, and elevator magnitude penalties only inside a configurable target band
- kept old behavior unchanged when the band is `0`

## R9: smooth near-target penalty finetune

Train output: `train_gpu/runs/exp_3m_hold_r6_neartargetsmooth`

Train highlights:

- based on `exp_3m_hold_r3_successonly_shortft`
- moderate overshoot increase: `reward_overshoot_coeff=1.5`
- smooth near-target penalty band:
  - `reward_near_target_band=0.8`
  - `reward_near_target_pitch_scale=1.5`
  - `reward_near_target_q_scale=1.0`
  - `reward_near_target_elevator_scale=0.5`

Result:

- `mean_recent_reward=-1.2754`
- standard zero-reset rollout: `final_depth=4.5289m`
- no-early-success rollout: `final_depth=4.5289m`

Assessment:

- failed
- better average reward did not translate to better behavior
- the current one-stage objective is still too willing to trade a steep near-target dive for short-term return
