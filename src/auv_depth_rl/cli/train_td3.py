#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

try:
    import matplotlib

    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
    import matplotlib.pyplot as plt  # noqa: E402
except Exception:  # pragma: no cover
    plt = None


PROJECT_ROOT = Path(__file__).resolve().parents[3]

from auv_depth_rl.algorithms import (  # noqa: E402
    AdaptiveBCController,
    EliteEpisodeBuffer,
    ReplayBuffer,
    TD3,
    load_checkpoint,
    save_checkpoint,
)
from auv_depth_rl.envs import DepthEnvConfig, DepthSingleEnv, DepthVectorEnv, stern_from_action  # noqa: E402
from auv_depth_rl.presets import format_available_presets, merged_preset_defaults  # noqa: E402
from auv_depth_rl.artifacts import write_csv  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--task_preset", default="")
    preset_parser.add_argument("--runtime_preset", default="")
    preset_parser.add_argument("--list_presets", action="store_true")
    preset_args, _ = preset_parser.parse_known_args(argv)
    preset_defaults = merged_preset_defaults(
        task_preset=str(preset_args.task_preset),
        runtime_preset=str(preset_args.runtime_preset),
        algo="td3",
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--task_preset", default=str(preset_args.task_preset))
    parser.add_argument("--runtime_preset", default=str(preset_args.runtime_preset))
    parser.add_argument("--list_presets", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_envs", type=int, default=128)
    parser.add_argument("--total_steps", type=int, default=20000)
    parser.add_argument("--max_steps", type=int, default=320)
    parser.add_argument("--fixed_aim_depth", type=float, default=8.0)
    parser.add_argument("--min_target_depth", type=float, default=2.0)
    parser.add_argument("--max_target_depth", type=float, default=20.0)
    parser.add_argument("--random_rudder", type=int, default=0)
    parser.add_argument("--prop", type=float, default=2.4)
    parser.add_argument("--action_mode", choices=("stern_direct", "stern_rate"), default="stern_direct")
    parser.add_argument("--action_ema_alpha", type=float, default=1.0)
    parser.add_argument("--stern_rate_limit_deg_s", type=float, default=10.0)
    parser.add_argument("--reference_depth_rate_mps", type=float, default=0.0)
    parser.add_argument("--reset_initial_depth", type=float, default=0.0)
    parser.add_argument("--reset_initial_depth_jitter", type=float, default=0.0)
    parser.add_argument("--reset_initial_u", type=float, default=0.0)
    parser.add_argument("--reset_initial_u_jitter", type=float, default=0.0)
    parser.add_argument("--reset_initial_w", type=float, default=0.0)
    parser.add_argument("--reset_initial_w_jitter", type=float, default=0.0)
    parser.add_argument("--reset_initial_pitch_deg", type=float, default=0.0)
    parser.add_argument("--reset_initial_pitch_jitter_deg", type=float, default=0.0)
    parser.add_argument("--reset_initial_q_deg_s", type=float, default=0.0)
    parser.add_argument("--reset_initial_q_jitter_deg_s", type=float, default=0.0)
    parser.add_argument("--start_timesteps", type=int, default=2000)
    parser.add_argument("--expl_noise", type=float, default=0.25)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--discount", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--policy_noise", type=float, default=0.25)
    parser.add_argument("--noise_clip", type=float, default=0.25)
    parser.add_argument("--policy_freq", type=int, default=2)
    parser.add_argument("--actor_lr", type=float, default=3e-4)
    parser.add_argument("--critic_lr", type=float, default=3e-4)
    parser.add_argument("--replay_size", type=int, default=200000)
    parser.add_argument("--train_updates_per_step", type=int, default=1)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "depth_td3"))
    parser.add_argument("--load_model", default="")
    parser.add_argument("--load_checkpoint", default="")
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--enable_proximity_reward", type=int, default=1)
    parser.add_argument("--proximity_reward_mode", choices=("continuous_dual", "tiered"), default="continuous_dual")
    parser.add_argument("--success_depth_threshold", type=float, default=0.25)
    parser.add_argument("--success_pitch_limit_deg", type=float, default=18.0)
    parser.add_argument("--success_depth_rate_threshold", type=float, default=0.05)
    parser.add_argument("--success_q_limit_deg_s", type=float, default=3.0)
    parser.add_argument("--success_stern_limit_deg", type=float, default=3.0)
    parser.add_argument("--success_hold_steps", type=int, default=6)
    parser.add_argument("--success_bonus", type=float, default=20.0)
    parser.add_argument("--reward_success_step_bonus", type=float, default=0.0)
    parser.add_argument("--reward_hold_base", type=float, default=0.10)
    parser.add_argument("--reward_hold_growth", type=float, default=0.02)
    parser.add_argument("--reward_hold_max_steps", type=int, default=80)
    parser.add_argument("--reward_hold_milestone1_steps", type=int, default=20)
    parser.add_argument("--reward_hold_milestone1_bonus", type=float, default=2.0)
    parser.add_argument("--reward_hold_milestone2_steps", type=int, default=40)
    parser.add_argument("--reward_hold_milestone2_bonus", type=float, default=4.0)
    parser.add_argument("--reward_hold_milestone3_steps", type=int, default=80)
    parser.add_argument("--reward_hold_milestone3_bonus", type=float, default=8.0)
    parser.add_argument("--overshoot_margin", type=float, default=0.5)
    parser.add_argument("--failure_depth_margin", type=float, default=1.5)
    parser.add_argument("--reward_depth_coeff", type=float, default=1.6)
    parser.add_argument("--reward_pitch_coeff", type=float, default=0.0025)
    parser.add_argument("--reward_q_coeff", type=float, default=0.0025)
    parser.add_argument("--reward_elevator_delta_coeff", type=float, default=0.0030)
    parser.add_argument("--reward_elevator_mag_coeff", type=float, default=0.0003)
    parser.add_argument("--reward_overshoot_coeff", type=float, default=1.0)
    parser.add_argument("--reward_proximity_threshold_tier1", type=float, default=1.5)
    parser.add_argument("--reward_proximity_bonus_tier1", type=float, default=1.2)
    parser.add_argument("--reward_proximity_threshold_tier2", type=float, default=1.0)
    parser.add_argument("--reward_proximity_bonus_tier2", type=float, default=2.5)
    parser.add_argument("--reward_proximity_threshold_tier3", type=float, default=0.6)
    parser.add_argument("--reward_proximity_bonus_tier3", type=float, default=4.5)
    parser.add_argument("--reward_proximity_threshold_tier4", type=float, default=0.3)
    parser.add_argument("--reward_proximity_bonus_tier4", type=float, default=7.0)
    parser.add_argument("--reward_proximity_near_gain", type=float, default=10.0)
    parser.add_argument("--reward_proximity_near_scale_base", type=float, default=0.45)
    parser.add_argument("--reward_proximity_near_scale_slope", type=float, default=0.05)
    parser.add_argument("--reward_proximity_near_scale_min", type=float, default=0.55)
    parser.add_argument("--reward_proximity_near_scale_max", type=float, default=0.85)
    parser.add_argument("--reward_proximity_near_alpha", type=float, default=1.35)
    parser.add_argument("--reward_proximity_mid_gain", type=float, default=3.0)
    parser.add_argument("--reward_proximity_mid_scale_base", type=float, default=1.20)
    parser.add_argument("--reward_proximity_mid_scale_slope", type=float, default=0.10)
    parser.add_argument("--reward_proximity_mid_scale_min", type=float, default=1.50)
    parser.add_argument("--reward_proximity_mid_scale_max", type=float, default=2.20)
    parser.add_argument("--reward_proximity_mid_alpha", type=float, default=1.20)
    parser.add_argument("--reward_proximity_overshoot_scale", type=float, default=0.25)
    parser.add_argument("--reward_progress_coeff", type=float, default=2.5)
    parser.add_argument("--reward_progress_gate", type=float, default=0.8)
    parser.add_argument("--reward_progress_taper_band", type=float, default=0.0)
    parser.add_argument("--reward_progress_taper_ratio", type=float, default=0.0)
    parser.add_argument("--reward_progress_taper_min_band", type=float, default=0.0)
    parser.add_argument("--reward_progress_taper_max_band", type=float, default=0.0)
    parser.add_argument("--reward_progress_taper_min_scale", type=float, default=0.0)
    parser.add_argument("--reward_shallow_progress_scale", type=float, default=1.0)
    parser.add_argument("--reward_stall_penalty", type=float, default=0.08)
    parser.add_argument("--reward_stall_progress_threshold", type=float, default=0.01)
    parser.add_argument("--reward_action_scale_far", type=float, default=0.35)
    parser.add_argument("--reward_target_overshoot_linear_coeff", type=float, default=0.0)
    parser.add_argument("--reward_near_target_band", type=float, default=0.0)
    parser.add_argument("--reward_near_target_pitch_scale", type=float, default=0.0)
    parser.add_argument("--reward_near_target_q_scale", type=float, default=0.0)
    parser.add_argument("--reward_near_target_elevator_scale", type=float, default=0.0)
    parser.add_argument("--near_target_stern_limit_band", type=float, default=0.0)
    parser.add_argument("--near_target_stern_limit_min_scale", type=float, default=1.0)
    parser.add_argument(
        "--near_target_stern_limit_mode",
        choices=("symmetric", "positive_only", "positive_brake"),
        default="symmetric",
    )
    parser.add_argument("--reward_brake_zone", type=float, default=0.8)
    parser.add_argument("--reward_brake_depth_rate_coeff", type=float, default=2.5)
    parser.add_argument("--reward_brake_stern_coeff", type=float, default=0.02)
    parser.add_argument("--reward_brake_wrong_sign_coeff", type=float, default=0.05)
    parser.add_argument("--reward_brake_depth_rate_threshold", type=float, default=0.02)
    parser.add_argument("--eval_interval", type=int, default=4096)
    parser.add_argument("--eval_max_steps", type=int, default=320)
    parser.add_argument("--eval_reset_initial_depth", type=float, default=0.0)
    parser.add_argument("--eval_reset_initial_u", type=float, default=0.0)
    parser.add_argument("--best_final_depth_min", type=float, default=2.8)
    parser.add_argument("--best_final_depth_max", type=float, default=3.2)
    parser.add_argument("--eval_tail_window", type=int, default=80)
    parser.add_argument("--best_tail_band_min_steps", type=int, default=30)
    parser.add_argument("--best_tail_mean_abs_depth_error_max", type=float, default=0.15)
    parser.add_argument("--best_tail_mean_abs_depth_rate_max", type=float, default=0.05)
    parser.add_argument("--best_tail_mean_abs_pitch_deg_max", type=float, default=6.0)
    parser.add_argument("--best_tail_mean_abs_stern_deg_max", type=float, default=3.0)
    parser.add_argument("--best_require_first_hit", type=int, default=0)
    parser.add_argument("--best_require_terminal_success", type=int, default=0)
    parser.add_argument("--gpu_anchor_tail_band_min_steps", type=int, default=24)
    parser.add_argument("--gpu_anchor_tail_mean_abs_depth_error_max", type=float, default=0.2)
    parser.add_argument("--gpu_anchor_tail_mean_abs_depth_rate_max", type=float, default=0.06)
    parser.add_argument("--gpu_anchor_tail_mean_abs_pitch_deg_max", type=float, default=8.0)
    parser.add_argument("--gpu_anchor_tail_mean_abs_stern_deg_max", type=float, default=4.0)
    parser.add_argument("--success_hold_tail_steps", type=int, default=0)
    parser.add_argument("--success_hold_tail_noise", type=float, default=0.0)
    parser.add_argument("--pre_success_hold_tail_steps", type=int, default=0)
    parser.add_argument("--pre_success_hold_tail_noise", type=float, default=0.0)
    parser.add_argument("--pre_success_tail_depth_threshold", type=float, default=2.3)
    parser.add_argument("--pre_success_tail_abs_err_threshold", type=float, default=0.8)
    parser.add_argument("--pd_demo_episodes", type=int, default=0)
    parser.add_argument("--pd_demo_steps", type=int, default=240)
    parser.add_argument("--pd_k_depth", type=float, default=1.6)
    parser.add_argument("--pd_k_pitch", type=float, default=4.0)
    parser.add_argument("--pd_k_q", type=float, default=1.0)
    parser.add_argument("--pd_k_w", type=float, default=0.0)
    parser.add_argument("--pd_mid_depth_min", type=float, default=2.0)
    parser.add_argument("--pd_mid_depth_max", type=float, default=2.6)
    parser.add_argument("--pd_near_depth_min", type=float, default=2.6)
    parser.add_argument("--pd_near_depth_max", type=float, default=3.2)
    parser.add_argument("--pd_mid_transition_weight", type=float, default=3.0)
    parser.add_argument("--pd_near_transition_weight", type=float, default=6.0)
    parser.add_argument("--pd_mid_segment_copies", type=int, default=1)
    parser.add_argument("--pd_near_segment_copies", type=int, default=2)
    parser.add_argument("--elite_max_episodes", type=int, default=16)
    parser.add_argument("--elite_top_k", type=int, default=8)
    parser.add_argument("--elite_max_transitions", type=int, default=4000)
    parser.add_argument("--elite_max_target_overshoot", type=float, default=0.35)
    parser.add_argument("--elite_max_final_error", type=float, default=0.6)
    parser.add_argument("--elite_pre_success_mid_depth", type=float, default=1.0)
    parser.add_argument("--elite_pre_success_far_progress_min", type=float, default=0.012)
    parser.add_argument("--elite_pre_success_min_progress", type=float, default=0.0)
    parser.add_argument("--guarded_topk_min_depth", type=float, default=2.3)
    parser.add_argument("--guarded_topk_max_depth", type=float, default=3.1)
    parser.add_argument("--guarded_topk_max_overshoot", type=float, default=0.35)
    parser.add_argument("--guarded_topk_tail_error_max", type=float, default=0.9)
    parser.add_argument("--guarded_topk_tail_progress_min", type=float, default=-0.005)
    parser.add_argument("--lambda_bc_init", type=float, default=0.20)
    parser.add_argument("--lambda_bc_min", type=float, default=0.02)
    parser.add_argument("--lambda_bc_max", type=float, default=0.5)
    parser.add_argument("--lambda_bc_up_factor", type=float, default=1.12)
    parser.add_argument("--lambda_bc_down_factor", type=float, default=0.96)
    parser.add_argument("--lambda_bc_window", type=int, default=5)
    parser.add_argument("--lambda_bc_tolerance", type=float, default=0.05)
    parser.add_argument("--guard_after_success", type=int, default=1)
    parser.add_argument("--guard_expl_noise", type=float, default=0.04)
    parser.add_argument("--guard_lr_decay", type=float, default=0.5)
    parser.add_argument("--guard_lambda_min", type=float, default=0.35)
    parser.add_argument("--rollback_patience", type=int, default=6)
    parser.add_argument("--rollback_lr_decay", type=float, default=0.85)
    parser.add_argument("--rollback_noise_decay", type=float, default=0.9)
    parser.add_argument("--rollback_noise_min", type=float, default=0.04)
    parser.add_argument("--rollback_lambda_relax", type=float, default=0.85)
    parser.add_argument("--gpu_hard_rollback_enable", type=int, default=1)
    parser.add_argument("--gpu_anchor_final_depth_max", type=float, default=3.25)
    parser.add_argument("--gpu_anchor_max_depth_max", type=float, default=3.35)
    parser.add_argument("--gpu_hard_rollback_final_depth", type=float, default=4.0)
    parser.add_argument("--gpu_hard_rollback_patience", type=int, default=2)
    parser.add_argument("--gpu_hard_rollback_noise", type=float, default=0.04)
    parser.add_argument("--gpu_hard_rollback_lambda_min", type=float, default=0.45)
    parser.add_argument("--gpu_hard_rollback_freeze_steps", type=int, default=8192)
    parser.add_argument("--best_success_eval", type=int, default=1)
    parser.add_argument("--candidate_success_enable", type=int, default=1)
    parser.add_argument("--candidate_expl_noise", type=float, default=0.05)
    parser.add_argument("--candidate_lambda_min", type=float, default=0.25)
    parser.add_argument("--candidate_topk_mid_depth", type=float, default=1.0)
    parser.add_argument("--candidate_topk_far_progress_min", type=float, default=0.008)
    parser.add_argument("--candidate_topk_min_progress", type=float, default=-0.002)
    parser.add_argument("--bad_state_patience", type=int, default=5)
    parser.add_argument("--bad_final_depth_threshold", type=float, default=0.1)
    parser.add_argument("--bad_avg_abs_err_threshold", type=float, default=2.9)
    parser.add_argument("--bad_progress_threshold", type=float, default=0.005)
    parser.add_argument("--bad_recovery_noise", type=float, default=0.04)
    parser.add_argument("--bad_recovery_lambda", type=float, default=0.5)
    parser.set_defaults(**preset_defaults)
    args = parser.parse_args(argv)
    if bool(args.list_presets):
        print(format_available_presets())
        raise SystemExit(0)
    return args


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_plot(output_dir: Path, steps: list[int], rewards: list[float]) -> None:
    if plt is None:
        return
    plt.figure(figsize=(8, 4))
    plt.plot(np.asarray(steps), np.asarray(rewards), linewidth=2.0)
    plt.xlabel("Environment Steps")
    plt.ylabel("Mean Batch Reward")
    plt.tight_layout()
    plt.savefig(output_dir / "reward_curve.png")
    plt.close()


def save_json(path: Path, payload: dict[str, object]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def evaluate_policy_noearly(
    policy: TD3,
    env: DepthSingleEnv,
    *,
    target_depth: float,
    max_steps: int,
    band_min: float,
    band_max: float,
    tail_window: int,
) -> dict[str, object]:
    obs = env.reset(target_depth=target_depth)
    rewards: list[float] = []
    depths: list[float] = [float(env.depth)]
    pitch_deg: list[float] = [float(env.state[4].item() * 180.0 / np.pi)]
    q_deg_s: list[float] = [float(env.state[10].item() * 180.0 / np.pi)]
    depth_errors: list[float] = [abs(float(env.depth) - target_depth)]
    reward_progress_values: list[float] = []
    stern_deg_values: list[float] = [0.0]
    depth_rate_values: list[float] = [0.0]
    band_steps = 0
    first_hit_step = -1
    last_info: dict[str, float | bool] = {}

    for step_idx in range(1, max_steps + 1):
        action = policy.select_action(obs.detach().cpu().numpy())
        action_scalar = float(np.asarray(action, dtype=np.float32).reshape(-1)[0])
        next_obs, reward, done, info = env.step(action_scalar)
        obs = next_obs
        last_info = info
        current_depth = float(info.get("depth", env.depth))
        current_pitch_deg = float(env.state[4].item() * 180.0 / np.pi)
        current_q_deg_s = float(env.state[10].item() * 180.0 / np.pi)
        current_depth_error = float(info.get("depth_error", abs(current_depth - target_depth)))
        current_reward_progress = float(info.get("reward_progress", 0.0))
        current_depth_rate = (current_depth - depths[-1]) / max(float(env.config.dt), 1e-6)
        stern_value = info.get("stern")
        if stern_value is None:
            current_stern_deg = float(
                stern_from_action(
                    torch.tensor([action_scalar], device=env.device, dtype=env.dtype),
                    env.config,
                    current_depth=torch.tensor([depths[-1]], device=env.device, dtype=env.dtype),
                    target_depth=torch.tensor([target_depth], device=env.device, dtype=env.dtype),
                )[0].item()
                * 180.0
                / np.pi
            )
        else:
            current_stern_deg = float(stern_value * 180.0 / np.pi)
        rewards.append(float(reward))
        depths.append(current_depth)
        pitch_deg.append(current_pitch_deg)
        q_deg_s.append(current_q_deg_s)
        depth_errors.append(current_depth_error)
        reward_progress_values.append(current_reward_progress)
        stern_deg_values.append(current_stern_deg)
        depth_rate_values.append(current_depth_rate)
        if band_min <= current_depth <= band_max:
            band_steps += 1
        if first_hit_step < 0 and current_depth >= target_depth:
            first_hit_step = step_idx
        if done:
            break

    final_depth = depths[-1] if depths else 0.0
    final_pitch_deg = pitch_deg[-1] if pitch_deg else 0.0
    final_q_deg_s = q_deg_s[-1] if q_deg_s else 0.0
    final_stern_deg = stern_deg_values[-1] if stern_deg_values else 0.0
    final_depth_rate = depth_rate_values[-1] if depth_rate_values else 0.0
    max_depth = max(depths) if depths else 0.0
    effective_tail_window = max(min(int(tail_window), max(len(depths) - 1, 1)), 1)
    tail_depths = np.asarray(depths[-effective_tail_window:], dtype=np.float64)
    tail_depth_errors = np.asarray(depth_errors[-effective_tail_window:], dtype=np.float64)
    tail_pitch_deg = np.asarray(pitch_deg[-effective_tail_window:], dtype=np.float64)
    tail_q_deg_s = np.asarray(q_deg_s[-effective_tail_window:], dtype=np.float64)
    tail_stern_deg = np.asarray(stern_deg_values[-effective_tail_window:], dtype=np.float64)
    tail_depth_rate = np.asarray(depth_rate_values[-effective_tail_window:], dtype=np.float64)
    tail_band_steps = int(np.sum((tail_depths >= band_min) & (tail_depths <= band_max)))
    result = {
        "steps": max(len(depths) - 1, 0),
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "final_depth": float(final_depth),
        "min_depth": float(min(depths)) if depths else 0.0,
        "max_depth": float(max_depth),
        "final_pitch_deg": float(final_pitch_deg),
        "final_q_deg_s": float(final_q_deg_s),
        "final_stern_deg": float(final_stern_deg),
        "final_depth_rate": float(final_depth_rate),
        "max_abs_pitch_deg": float(max(abs(value) for value in pitch_deg)) if pitch_deg else 0.0,
        "max_abs_q_deg_s": float(max(abs(value) for value in q_deg_s)) if q_deg_s else 0.0,
        "avg_abs_depth_error": float(np.mean(np.abs(depth_errors))) if depth_errors else 0.0,
        "avg_reward_progress": float(np.mean(reward_progress_values)) if reward_progress_values else 0.0,
        "band_steps": int(band_steps),
        "tail_window": int(effective_tail_window),
        "tail_band_steps": int(tail_band_steps),
        "tail_mean_depth": float(np.mean(tail_depths)) if tail_depths.size else 0.0,
        "tail_mean_abs_depth_error": float(np.mean(np.abs(tail_depth_errors))) if tail_depth_errors.size else 0.0,
        "tail_mean_abs_pitch_deg": float(np.mean(np.abs(tail_pitch_deg))) if tail_pitch_deg.size else 0.0,
        "tail_mean_abs_q_deg_s": float(np.mean(np.abs(tail_q_deg_s))) if tail_q_deg_s.size else 0.0,
        "tail_mean_abs_stern_deg": float(np.mean(np.abs(tail_stern_deg))) if tail_stern_deg.size else 0.0,
        "tail_mean_abs_depth_rate": float(np.mean(np.abs(tail_depth_rate))) if tail_depth_rate.size else 0.0,
        "first_hit_step": int(first_hit_step),
        "final_depth_in_band": bool(band_min <= final_depth <= band_max),
        "timeout": bool(last_info.get("timeout", False)),
        "depth_limit": bool(last_info.get("depth_limit", False)),
        "unsafe_depth": bool(last_info.get("unsafe_depth", False)),
        "invalid_state": bool(last_info.get("invalid_state", False)),
        "terminal_code": int(last_info.get("terminal_code", 0)) if last_info else 0,
    }
    return result


def is_better_eval(
    candidate: dict[str, object],
    incumbent: dict[str, object] | None,
    *,
    target_depth: float,
    args: argparse.Namespace,
) -> bool:
    if bool(args.best_require_terminal_success) and not eval_result_has_terminal_success(candidate):
        return False

    if bool(args.best_require_first_hit) and not eval_result_has_first_hit(candidate):
        return False

    if incumbent is None:
        return True

    if bool(args.best_require_terminal_success):
        candidate_terminal_success = eval_result_has_terminal_success(candidate)
        incumbent_terminal_success = eval_result_has_terminal_success(incumbent)
        if candidate_terminal_success != incumbent_terminal_success:
            return candidate_terminal_success

    if bool(args.best_require_first_hit):
        candidate_first_hit = eval_result_has_first_hit(candidate)
        incumbent_first_hit = eval_result_has_first_hit(incumbent)
        if candidate_first_hit != incumbent_first_hit:
            return candidate_first_hit

    candidate_stable = eval_tail_is_stable(
        candidate,
        tail_band_min_steps=int(args.best_tail_band_min_steps),
        tail_mean_abs_depth_error_max=float(args.best_tail_mean_abs_depth_error_max),
        tail_mean_abs_depth_rate_max=float(args.best_tail_mean_abs_depth_rate_max),
        tail_mean_abs_pitch_deg_max=float(args.best_tail_mean_abs_pitch_deg_max),
        tail_mean_abs_stern_deg_max=float(args.best_tail_mean_abs_stern_deg_max),
    )
    incumbent_stable = eval_tail_is_stable(
        incumbent,
        tail_band_min_steps=int(args.best_tail_band_min_steps),
        tail_mean_abs_depth_error_max=float(args.best_tail_mean_abs_depth_error_max),
        tail_mean_abs_depth_rate_max=float(args.best_tail_mean_abs_depth_rate_max),
        tail_mean_abs_pitch_deg_max=float(args.best_tail_mean_abs_pitch_deg_max),
        tail_mean_abs_stern_deg_max=float(args.best_tail_mean_abs_stern_deg_max),
    )
    if candidate_stable != incumbent_stable:
        return candidate_stable

    candidate_in_band = bool(candidate["final_depth_in_band"])
    incumbent_in_band = bool(incumbent["final_depth_in_band"])
    if candidate_in_band != incumbent_in_band:
        return candidate_in_band

    candidate_tail_band_steps = int(candidate.get("tail_band_steps", 0))
    incumbent_tail_band_steps = int(incumbent.get("tail_band_steps", 0))
    if candidate_tail_band_steps != incumbent_tail_band_steps:
        return candidate_tail_band_steps > incumbent_tail_band_steps

    candidate_tail_error = float(candidate.get("tail_mean_abs_depth_error", np.inf))
    incumbent_tail_error = float(incumbent.get("tail_mean_abs_depth_error", np.inf))
    if candidate_tail_error != incumbent_tail_error:
        return candidate_tail_error < incumbent_tail_error

    candidate_tail_rate = float(candidate.get("tail_mean_abs_depth_rate", np.inf))
    incumbent_tail_rate = float(incumbent.get("tail_mean_abs_depth_rate", np.inf))
    if candidate_tail_rate != incumbent_tail_rate:
        return candidate_tail_rate < incumbent_tail_rate

    candidate_tail_stern = float(candidate.get("tail_mean_abs_stern_deg", np.inf))
    incumbent_tail_stern = float(incumbent.get("tail_mean_abs_stern_deg", np.inf))
    if candidate_tail_stern != incumbent_tail_stern:
        return candidate_tail_stern < incumbent_tail_stern

    candidate_tail_pitch = float(candidate.get("tail_mean_abs_pitch_deg", np.inf))
    incumbent_tail_pitch = float(incumbent.get("tail_mean_abs_pitch_deg", np.inf))
    if candidate_tail_pitch != incumbent_tail_pitch:
        return candidate_tail_pitch < incumbent_tail_pitch

    candidate_error = abs(float(candidate["final_depth"]) - target_depth)
    incumbent_error = abs(float(incumbent["final_depth"]) - target_depth)
    if candidate_error != incumbent_error:
        return candidate_error < incumbent_error

    candidate_band_steps = int(candidate["band_steps"])
    incumbent_band_steps = int(incumbent["band_steps"])
    if candidate_band_steps != incumbent_band_steps:
        return candidate_band_steps > incumbent_band_steps

    candidate_max_depth = float(candidate["max_depth"])
    incumbent_max_depth = float(incumbent["max_depth"])
    if candidate_max_depth != incumbent_max_depth:
        return candidate_max_depth < incumbent_max_depth

    return int(candidate["steps"]) > int(incumbent["steps"])


def save_eval_history(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        return
    normalized_rows = [{key: row[key] for key in rows[0].keys()} for row in rows]
    write_csv(path, normalized_rows)


def compute_eval_score(result: dict[str, object], *, target_depth: float) -> float:
    final_depth = float(result["final_depth"])
    max_depth = float(result["max_depth"])
    band_steps = int(result["band_steps"])
    final_pitch_deg = abs(float(result["final_pitch_deg"]))
    overshoot = max(0.0, max_depth - target_depth)
    tail_band_steps = int(result.get("tail_band_steps", 0))
    tail_mean_abs_depth_error = float(result.get("tail_mean_abs_depth_error", abs(final_depth - target_depth)))
    tail_mean_abs_depth_rate = float(result.get("tail_mean_abs_depth_rate", 0.0))
    tail_mean_abs_pitch_deg = float(result.get("tail_mean_abs_pitch_deg", final_pitch_deg))
    tail_mean_abs_stern_deg = float(result.get("tail_mean_abs_stern_deg", 0.0))
    return (
        -abs(final_depth - target_depth)
        - 0.75 * overshoot
        - 0.02 * final_pitch_deg
        - 4.0 * tail_mean_abs_depth_error
        - 12.0 * tail_mean_abs_depth_rate
        - 0.015 * tail_mean_abs_pitch_deg
        - 0.03 * tail_mean_abs_stern_deg
        + 0.05 * band_steps
        + 0.10 * tail_band_steps
    )


def eval_tail_is_stable(
    result: dict[str, object],
    *,
    tail_band_min_steps: int,
    tail_mean_abs_depth_error_max: float,
    tail_mean_abs_depth_rate_max: float,
    tail_mean_abs_pitch_deg_max: float,
    tail_mean_abs_stern_deg_max: float,
) -> bool:
    return (
        int(result.get("tail_band_steps", 0)) >= int(tail_band_min_steps)
        and float(result.get("tail_mean_abs_depth_error", np.inf)) <= float(tail_mean_abs_depth_error_max)
        and float(result.get("tail_mean_abs_depth_rate", np.inf)) <= float(tail_mean_abs_depth_rate_max)
        and float(result.get("tail_mean_abs_pitch_deg", np.inf)) <= float(tail_mean_abs_pitch_deg_max)
        and float(result.get("tail_mean_abs_stern_deg", np.inf)) <= float(tail_mean_abs_stern_deg_max)
    )


def eval_result_has_first_hit(result: dict[str, object]) -> bool:
    return int(result.get("first_hit_step", -1)) >= 0


def eval_result_has_terminal_success(result: dict[str, object]) -> bool:
    return int(result.get("terminal_code", 0)) == 1


def build_env_config(args: argparse.Namespace) -> DepthEnvConfig:
    return DepthEnvConfig(
        prop=float(args.prop),
        fixed_target_depth=float(args.fixed_aim_depth) if args.fixed_aim_depth > 0.0 else None,
        min_target_depth=float(args.min_target_depth),
        max_target_depth=float(args.max_target_depth),
        random_rudder=bool(args.random_rudder),
        action_mode=str(args.action_mode),
        action_ema_alpha=float(args.action_ema_alpha),
        stern_rate_limit_deg_s=float(args.stern_rate_limit_deg_s),
        reference_depth_rate_mps=float(args.reference_depth_rate_mps),
        max_steps=int(args.max_steps),
        reset_initial_depth=float(args.reset_initial_depth),
        reset_initial_depth_jitter=float(args.reset_initial_depth_jitter),
        reset_initial_u=float(args.reset_initial_u),
        reset_initial_u_jitter=float(args.reset_initial_u_jitter),
        reset_initial_w=float(args.reset_initial_w),
        reset_initial_w_jitter=float(args.reset_initial_w_jitter),
        reset_initial_pitch_deg=float(args.reset_initial_pitch_deg),
        reset_initial_pitch_jitter_deg=float(args.reset_initial_pitch_jitter_deg),
        reset_initial_q_deg_s=float(args.reset_initial_q_deg_s),
        reset_initial_q_jitter_deg_s=float(args.reset_initial_q_jitter_deg_s),
        enable_proximity_reward=bool(args.enable_proximity_reward),
        proximity_reward_mode=str(args.proximity_reward_mode),
        success_depth_threshold=float(args.success_depth_threshold),
        success_pitch_limit_deg=float(args.success_pitch_limit_deg),
        success_depth_rate_threshold=float(args.success_depth_rate_threshold),
        success_q_limit_deg_s=float(args.success_q_limit_deg_s),
        success_stern_limit_deg=float(args.success_stern_limit_deg),
        success_hold_steps=int(args.success_hold_steps),
        success_bonus=float(args.success_bonus),
        reward_success_step_bonus=float(args.reward_success_step_bonus),
        reward_hold_base=float(args.reward_hold_base),
        reward_hold_growth=float(args.reward_hold_growth),
        reward_hold_max_steps=int(args.reward_hold_max_steps),
        reward_hold_milestone1_steps=int(args.reward_hold_milestone1_steps),
        reward_hold_milestone1_bonus=float(args.reward_hold_milestone1_bonus),
        reward_hold_milestone2_steps=int(args.reward_hold_milestone2_steps),
        reward_hold_milestone2_bonus=float(args.reward_hold_milestone2_bonus),
        reward_hold_milestone3_steps=int(args.reward_hold_milestone3_steps),
        reward_hold_milestone3_bonus=float(args.reward_hold_milestone3_bonus),
        overshoot_margin=float(args.overshoot_margin),
        failure_depth_margin=float(args.failure_depth_margin),
        reward_depth_coeff=float(args.reward_depth_coeff),
        reward_pitch_coeff=float(args.reward_pitch_coeff),
        reward_q_coeff=float(args.reward_q_coeff),
        reward_elevator_delta_coeff=float(args.reward_elevator_delta_coeff),
        reward_elevator_mag_coeff=float(args.reward_elevator_mag_coeff),
        reward_overshoot_coeff=float(args.reward_overshoot_coeff),
        reward_proximity_threshold_tier1=float(args.reward_proximity_threshold_tier1),
        reward_proximity_bonus_tier1=float(args.reward_proximity_bonus_tier1),
        reward_proximity_threshold_tier2=float(args.reward_proximity_threshold_tier2),
        reward_proximity_bonus_tier2=float(args.reward_proximity_bonus_tier2),
        reward_proximity_threshold_tier3=float(args.reward_proximity_threshold_tier3),
        reward_proximity_bonus_tier3=float(args.reward_proximity_bonus_tier3),
        reward_proximity_threshold_tier4=float(args.reward_proximity_threshold_tier4),
        reward_proximity_bonus_tier4=float(args.reward_proximity_bonus_tier4),
        reward_proximity_near_gain=float(args.reward_proximity_near_gain),
        reward_proximity_near_scale_base=float(args.reward_proximity_near_scale_base),
        reward_proximity_near_scale_slope=float(args.reward_proximity_near_scale_slope),
        reward_proximity_near_scale_min=float(args.reward_proximity_near_scale_min),
        reward_proximity_near_scale_max=float(args.reward_proximity_near_scale_max),
        reward_proximity_near_alpha=float(args.reward_proximity_near_alpha),
        reward_proximity_mid_gain=float(args.reward_proximity_mid_gain),
        reward_proximity_mid_scale_base=float(args.reward_proximity_mid_scale_base),
        reward_proximity_mid_scale_slope=float(args.reward_proximity_mid_scale_slope),
        reward_proximity_mid_scale_min=float(args.reward_proximity_mid_scale_min),
        reward_proximity_mid_scale_max=float(args.reward_proximity_mid_scale_max),
        reward_proximity_mid_alpha=float(args.reward_proximity_mid_alpha),
        reward_proximity_overshoot_scale=float(args.reward_proximity_overshoot_scale),
        reward_progress_coeff=float(args.reward_progress_coeff),
        reward_progress_gate=float(args.reward_progress_gate),
        reward_progress_taper_band=float(args.reward_progress_taper_band),
        reward_progress_taper_ratio=float(args.reward_progress_taper_ratio),
        reward_progress_taper_min_band=float(args.reward_progress_taper_min_band),
        reward_progress_taper_max_band=float(args.reward_progress_taper_max_band),
        reward_progress_taper_min_scale=float(args.reward_progress_taper_min_scale),
        reward_shallow_progress_scale=float(args.reward_shallow_progress_scale),
        reward_stall_penalty=float(args.reward_stall_penalty),
        reward_stall_progress_threshold=float(args.reward_stall_progress_threshold),
        reward_action_scale_far=float(args.reward_action_scale_far),
        reward_target_overshoot_linear_coeff=float(args.reward_target_overshoot_linear_coeff),
        reward_near_target_band=float(args.reward_near_target_band),
        reward_near_target_pitch_scale=float(args.reward_near_target_pitch_scale),
        reward_near_target_q_scale=float(args.reward_near_target_q_scale),
        reward_near_target_elevator_scale=float(args.reward_near_target_elevator_scale),
        near_target_stern_limit_band=float(args.near_target_stern_limit_band),
        near_target_stern_limit_min_scale=float(args.near_target_stern_limit_min_scale),
        near_target_stern_limit_mode=str(args.near_target_stern_limit_mode),
        reward_brake_zone=float(args.reward_brake_zone),
        reward_brake_depth_rate_coeff=float(args.reward_brake_depth_rate_coeff),
        reward_brake_stern_coeff=float(args.reward_brake_stern_coeff),
        reward_brake_wrong_sign_coeff=float(args.reward_brake_wrong_sign_coeff),
        reward_brake_depth_rate_threshold=float(args.reward_brake_depth_rate_threshold),
    )


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)

    config = build_env_config(args)
    env = DepthVectorEnv(num_envs=args.num_envs, config=config, device=args.device)
    policy = TD3(
        state_dim=env.observation_dim,
        action_dim=env.action_dim,
        max_action=1.0,
        device=args.device,
        discount=args.discount,
        tau=args.tau,
        policy_noise=args.policy_noise,
        noise_clip=args.noise_clip,
        policy_freq=args.policy_freq,
        actor_lr=args.actor_lr,
        critic_lr=args.critic_lr,
    )
    if args.load_model:
        policy.load(str(Path(args.load_model).resolve()))

    replay_buffer = ReplayBuffer(
        state_dim=env.observation_dim,
        action_dim=env.action_dim,
        max_size=args.replay_size,
        device=args.device,
    )
    elite_buffer = EliteEpisodeBuffer(
        state_dim=env.observation_dim,
        action_dim=env.action_dim,
        max_episodes=args.elite_max_episodes,
        top_k=args.elite_top_k,
        max_transitions=args.elite_max_transitions,
        max_target_overshoot=args.elite_max_target_overshoot,
        max_final_error=args.elite_max_final_error,
        device=args.device,
    )
    bc_controller = AdaptiveBCController(
        lambda_init=args.lambda_bc_init,
        lambda_min=args.lambda_bc_min,
        lambda_max=args.lambda_bc_max,
        up_factor=args.lambda_bc_up_factor,
        down_factor=args.lambda_bc_down_factor,
        window=args.lambda_bc_window,
        tolerance=args.lambda_bc_tolerance,
    )
    policy.set_lambda_bc(args.lambda_bc_init)
    current_expl_noise = float(args.expl_noise)
    guarded_mode = False
    candidate_mode = False
    rollback_count = 0
    bad_state_streak = 0
    bad_recovery_count = 0
    loaded_checkpoint_path = ""
    loaded_checkpoint_extra_state: dict[str, object] = {}

    if args.load_checkpoint:
        loaded_checkpoint_path = str(Path(args.load_checkpoint).resolve())
        checkpoint_payload = load_checkpoint(loaded_checkpoint_path, policy, replay_buffer, map_location=args.device)
        loaded_checkpoint_extra_state = dict(checkpoint_payload.get("extra_state", {}) or {})
        elite_payload = loaded_checkpoint_extra_state.get("elite_buffer")
        if elite_payload:
            elite_buffer.load_state_dict(elite_payload)
        bc_payload = loaded_checkpoint_extra_state.get("bc_controller")
        if bc_payload:
            bc_controller.load_state_dict(bc_payload)
        if "current_expl_noise" in loaded_checkpoint_extra_state:
            current_expl_noise = float(loaded_checkpoint_extra_state["current_expl_noise"])
        policy.set_lambda_bc(bc_controller.lambda_value)
        for group in policy.actor_optimizer.param_groups:
            group["lr"] = float(args.actor_lr)
        for group in policy.critic_optimizer.param_groups:
            group["lr"] = float(args.critic_lr)

    eval_interval = max(int(args.eval_interval), 0)
    eval_steps = max(int(args.eval_max_steps), 1)
    eval_history_path = output_dir / "eval_history.csv"
    best_eval_summary_path = output_dir / "best_eval_summary.json"
    best_model_prefix = str(output_dir / "td3_depth_best_noearly")
    best_checkpoint_path = output_dir / "best_noearly_checkpoint.pt"
    hard_anchor_summary_path = output_dir / "best_noearly_anchor_summary.json"
    hard_anchor_checkpoint_path = output_dir / "best_noearly_anchor_checkpoint.pt"
    hard_anchor_model_prefix = str(output_dir / "td3_depth_best_noearly_anchor")
    best_success_summary_path = output_dir / "best_success_summary.json"
    best_success_model_prefix = str(output_dir / "td3_depth_best_success")
    best_success_checkpoint_path = output_dir / "best_success_checkpoint.pt"
    eval_history: list[dict[str, object]] = []
    best_eval: dict[str, object] | None = None
    best_success_eval_result: dict[str, object] | None = None
    hard_anchor_eval_result: dict[str, object] | None = None
    hard_anchor_degrade_streak = 0
    lambda_bc_freeze_until = 0
    recent_replay_added_since_anchor = 0
    anchor_replay_size = 0
    if loaded_checkpoint_extra_state:
        if loaded_checkpoint_extra_state.get("best_eval") is not None:
            best_eval = dict(loaded_checkpoint_extra_state["best_eval"])
        if loaded_checkpoint_extra_state.get("best_success") is not None:
            best_success_eval_result = dict(loaded_checkpoint_extra_state["best_success"])
        if loaded_checkpoint_extra_state.get("hard_anchor_eval") is not None:
            hard_anchor_eval_result = dict(loaded_checkpoint_extra_state["hard_anchor_eval"])
        hard_anchor_degrade_streak = int(loaded_checkpoint_extra_state.get("hard_anchor_degrade_streak", 0))
        lambda_bc_freeze_until = int(loaded_checkpoint_extra_state.get("lambda_bc_freeze_until", 0))
        recent_replay_added_since_anchor = int(
            loaded_checkpoint_extra_state.get("recent_replay_added_since_anchor", 0)
        )
        anchor_replay_size = int(loaded_checkpoint_extra_state.get("anchor_replay_size", 0))
    next_eval_step = eval_interval if eval_interval > 0 else None

    eval_env = None
    if eval_interval > 0:
        eval_config = replace(
            config,
            max_steps=max(eval_steps, int(args.max_steps)),
            reset_initial_depth=float(args.eval_reset_initial_depth),
            reset_initial_depth_jitter=0.0,
            reset_initial_u=float(args.eval_reset_initial_u),
            reset_initial_u_jitter=0.0,
            success_bonus=0.0,
            reward_success_step_bonus=0.0,
            success_hold_steps=max(eval_steps + 1, int(args.success_hold_steps) + 1),
        )
        eval_env = DepthSingleEnv(config=eval_config, device=args.device)

    hold_tail_steps = max(int(args.success_hold_tail_steps), 0)
    hold_tail_noise = max(float(args.success_hold_tail_noise), 0.0)
    pre_success_tail_steps = max(int(args.pre_success_hold_tail_steps), 0)
    pre_success_tail_noise = max(float(args.pre_success_hold_tail_noise), 0.0)
    hold_tail_env = None
    max_tail_steps = max(hold_tail_steps, pre_success_tail_steps)
    if max_tail_steps > 0:
        hold_tail_config = replace(
            config,
            max_steps=max(int(args.max_steps), max_tail_steps + 1),
            success_bonus=0.0,
            reward_success_step_bonus=0.0,
            success_hold_steps=max(10000, int(args.max_steps) + max_tail_steps + 1),
            failure_depth_margin=max(float(config.failure_depth_margin), 100.0),
            safety_depth_multiplier=max(float(config.safety_depth_multiplier), 100.0),
            depth_limit=max(float(config.depth_limit), 100.0),
        )
        hold_tail_env = DepthVectorEnv(num_envs=1, config=hold_tail_config, device=args.device)

    obs = env.reset()
    global_steps = 0
    reward_trace: list[float] = []
    step_trace: list[int] = []
    start_time = time.perf_counter()
    tail_window = 10

    episode_states: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    episode_actions: list[list[np.ndarray]] = [[] for _ in range(args.num_envs)]
    episode_reward_sum = np.zeros(args.num_envs, dtype=np.float64)
    episode_reward_progress_sum = np.zeros(args.num_envs, dtype=np.float64)
    episode_reward_success_bonus_sum = np.zeros(args.num_envs, dtype=np.float64)
    episode_pitch_abs_sum = np.zeros(args.num_envs, dtype=np.float64)
    episode_depth_error_sum = np.zeros(args.num_envs, dtype=np.float64)
    episode_step_count = np.zeros(args.num_envs, dtype=np.int32)
    episode_success_band_steps = np.zeros(args.num_envs, dtype=np.int32)
    episode_max_depth = np.zeros(args.num_envs, dtype=np.float64)
    episode_tail_depth_errors: list[list[float]] = [[] for _ in range(args.num_envs)]
    episode_tail_reward_progress: list[list[float]] = [[] for _ in range(args.num_envs)]
    hold_tail_episodes = 0
    hold_tail_transitions = 0
    hold_tail_early_termination_count = 0
    pre_success_hold_tail_episodes = 0
    pd_demo_episode_count = 0
    pd_demo_transition_count = 0

    def reset_episode_slot(index: int) -> None:
        episode_states[index] = []
        episode_actions[index] = []
        episode_reward_sum[index] = 0.0
        episode_reward_progress_sum[index] = 0.0
        episode_reward_success_bonus_sum[index] = 0.0
        episode_pitch_abs_sum[index] = 0.0
        episode_depth_error_sum[index] = 0.0
        episode_step_count[index] = 0
        episode_success_band_steps[index] = 0
        episode_max_depth[index] = 0.0
        episode_tail_depth_errors[index] = []
        episode_tail_reward_progress[index] = []

    def checkpoint_extra_state() -> dict[str, object]:
        return {
            "global_steps": int(global_steps),
            "best_eval": best_eval,
            "best_success": best_success_eval_result,
            "hard_anchor_eval": hard_anchor_eval_result,
            "hard_anchor_degrade_streak": int(hard_anchor_degrade_streak),
            "recent_replay_added_since_anchor": int(recent_replay_added_since_anchor),
            "anchor_replay_size": int(anchor_replay_size),
            "elite_buffer": elite_buffer.state_dict(),
            "bc_controller": bc_controller.state_dict(),
            "current_expl_noise": float(current_expl_noise),
            "policy_lambda_bc": float(policy.lambda_bc),
            "lambda_bc_freeze_until": int(lambda_bc_freeze_until),
            "args": vars(args),
            "env_config": asdict(config),
        }

    def add_recent_replay_count(count: int) -> None:
        nonlocal recent_replay_added_since_anchor
        if hard_anchor_eval_result is not None:
            recent_replay_added_since_anchor += max(int(count), 0)

    def hard_anchor_is_qualified(result: dict[str, object]) -> bool:
        return (
            float(result["final_depth"]) <= float(args.gpu_anchor_final_depth_max)
            and float(result["max_depth"]) <= float(args.gpu_anchor_max_depth_max)
            and eval_tail_is_stable(
                result,
                tail_band_min_steps=int(args.gpu_anchor_tail_band_min_steps),
                tail_mean_abs_depth_error_max=float(args.gpu_anchor_tail_mean_abs_depth_error_max),
                tail_mean_abs_depth_rate_max=float(args.gpu_anchor_tail_mean_abs_depth_rate_max),
                tail_mean_abs_pitch_deg_max=float(args.gpu_anchor_tail_mean_abs_pitch_deg_max),
                tail_mean_abs_stern_deg_max=float(args.gpu_anchor_tail_mean_abs_stern_deg_max),
            )
        )

    def accumulate_episode_step(
        index: int,
        *,
        reward_value: float,
        reward_progress_value: float,
        reward_success_bonus_value: float,
        pitch_abs_value: float,
        depth_error_value: float,
        in_success_band_value: bool,
        depth_value: float,
    ) -> None:
        episode_reward_sum[index] += float(reward_value)
        episode_reward_progress_sum[index] += float(reward_progress_value)
        episode_reward_success_bonus_sum[index] += float(reward_success_bonus_value)
        episode_pitch_abs_sum[index] += float(pitch_abs_value)
        episode_depth_error_sum[index] += float(depth_error_value)
        episode_step_count[index] += 1
        episode_success_band_steps[index] += int(in_success_band_value)
        episode_max_depth[index] = max(float(episode_max_depth[index]), float(depth_value))
        episode_tail_depth_errors[index].append(float(depth_error_value))
        episode_tail_reward_progress[index].append(float(reward_progress_value))
        if len(episode_tail_depth_errors[index]) > tail_window:
            episode_tail_depth_errors[index].pop(0)
        if len(episode_tail_reward_progress[index]) > tail_window:
            episode_tail_reward_progress[index].pop(0)

    def run_success_hold_tail(
        env_index: int,
        *,
        initial_state: np.ndarray,
        target_depth: float,
        last_action: np.ndarray,
        last_stern_rad: float | None,
        steps_limit: int,
        noise_scale: float,
        trigger_label: str,
    ) -> dict[str, object]:
        nonlocal global_steps, hold_tail_episodes, hold_tail_transitions, hold_tail_early_termination_count, pre_success_hold_tail_episodes
        if hold_tail_env is None or steps_limit <= 0:
            return {
                "applied": False,
                "steps_run": 0,
                "final_depth": float(initial_state[2]),
                "terminal_code": 0,
                "early_terminated": False,
                "tail_hold_pass": False,
                "trigger_label": trigger_label,
            }

        hold_tail_episodes += 1
        if trigger_label == "pre_success":
            pre_success_hold_tail_episodes += 1
        hold_tail_env.reset(target_depths=[target_depth], initial_states=initial_state)
        hold_tail_env.prev_action[0, 0] = float(np.asarray(last_action, dtype=np.float32).reshape(-1)[0])
        tail_obs = hold_tail_env.observation()
        tail_depth = float(initial_state[2])
        tail_prev_depth = float(initial_state[2])
        tail_terminal_code = 0
        tail_done = False
        steps_run = 0
        tail_final_pitch_deg = float(initial_state[4] * 180.0 / np.pi)
        tail_final_q_deg_s = float(initial_state[10] * 180.0 / np.pi)
        tail_final_depth_rate = 0.0
        if last_stern_rad is not None:
            hold_tail_env.prev_stern[0] = float(last_stern_rad)
            tail_final_stern_deg = float(last_stern_rad * 180.0 / np.pi)
        else:
            tail_final_stern_deg = float(
                stern_from_action(
                    torch.tensor(np.asarray(last_action, dtype=np.float32).reshape(-1), device=env.device, dtype=env.dtype),
                    config,
                    current_depth=torch.tensor([tail_prev_depth], device=env.device, dtype=env.dtype),
                    target_depth=torch.tensor([target_depth], device=env.device, dtype=env.dtype),
                )[0].item()
                * 180.0
                / np.pi
            )

        for _ in range(steps_limit):
            if global_steps < args.start_timesteps:
                tail_action = torch.empty((1, 1), device=hold_tail_env.device).uniform_(-1.0, 1.0)
            else:
                tail_action = torch.as_tensor(
                    policy.select_action(tail_obs.detach().cpu().numpy()),
                    device=hold_tail_env.device,
                    dtype=hold_tail_env.dtype,
                )
                if noise_scale > 0.0:
                    tail_action = (tail_action + torch.randn_like(tail_action) * noise_scale).clamp(-1.0, 1.0)

            episode_states[env_index].append(tail_obs.detach().cpu().numpy()[0].copy())
            episode_actions[env_index].append(tail_action.detach().cpu().numpy()[0].copy())

            next_tail_obs, tail_reward, tail_done_tensor, tail_info = hold_tail_env.step(tail_action)
            replay_buffer.add(
                tail_obs.detach().cpu().numpy()[0],
                tail_action.detach().cpu().numpy()[0],
                next_tail_obs.detach().cpu().numpy()[0],
                float(tail_reward[0].detach().cpu().item()),
                float(tail_done_tensor[0].detach().cpu().item()),
            )
            add_recent_replay_count(1)
            global_steps += 1
            hold_tail_transitions += 1
            reward_trace.append(float(tail_reward[0].detach().cpu().item()))
            step_trace.append(global_steps)

            tail_depth = float(tail_info["depth"][0].detach().cpu().item())
            tail_final_pitch_deg = float(hold_tail_env.state[0, 4].detach().cpu().item() * 180.0 / np.pi)
            tail_final_q_deg_s = float(hold_tail_env.state[0, 10].detach().cpu().item() * 180.0 / np.pi)
            tail_final_depth_rate = (tail_depth - tail_prev_depth) / max(float(config.dt), 1e-6)
            tail_stern_tensor = tail_info.get("stern")
            if tail_stern_tensor is None:
                tail_final_stern_deg = float(
                    stern_from_action(
                        tail_action.reshape(-1),
                        config,
                        current_depth=torch.tensor([tail_prev_depth], device=env.device, dtype=env.dtype),
                        target_depth=torch.tensor([target_depth], device=env.device, dtype=env.dtype),
                    )[0].detach().cpu().item()
                    * 180.0
                    / np.pi
                )
            else:
                tail_final_stern_deg = float(tail_stern_tensor[0].detach().cpu().item() * 180.0 / np.pi)
            tail_prev_depth = tail_depth
            accumulate_episode_step(
                env_index,
                reward_value=float(tail_reward[0].detach().cpu().item()),
                reward_progress_value=float(tail_info["reward_progress"][0].detach().cpu().item()),
                reward_success_bonus_value=float(tail_info["reward_success_bonus"][0].detach().cpu().item()),
                pitch_abs_value=float(tail_info["pitch_deg_abs"][0].detach().cpu().item()),
                depth_error_value=float(tail_info["depth_error"][0].detach().cpu().item()),
                in_success_band_value=bool(tail_info["in_success_band"][0].detach().cpu().item()),
                depth_value=tail_depth,
            )

            if replay_buffer.size >= args.batch_size and global_steps >= args.start_timesteps:
                for _ in range(args.train_updates_per_step):
                    policy.train_step(replay_buffer, batch_size=args.batch_size, elite_buffer=elite_buffer)

            steps_run += 1
            tail_terminal_code = int(tail_info["terminal_code"][0].detach().cpu().item())
            tail_done = bool(tail_done_tensor[0].detach().cpu().item())
            tail_obs = next_tail_obs
            if tail_done:
                break

        early_terminated = tail_done and steps_run < steps_limit
        if early_terminated:
            hold_tail_early_termination_count += 1
        success_depth_rate_ok = (
            float(args.success_depth_rate_threshold) <= 0.0
            or abs(float(tail_final_depth_rate)) <= float(args.success_depth_rate_threshold)
        )
        success_q_ok = (
            float(args.success_q_limit_deg_s) <= 0.0
            or abs(float(tail_final_q_deg_s)) <= float(args.success_q_limit_deg_s)
        )
        success_stern_ok = (
            float(args.success_stern_limit_deg) <= 0.0
            or abs(float(tail_final_stern_deg)) <= float(args.success_stern_limit_deg)
        )
        tail_hold_pass = (
            (not tail_done or tail_terminal_code == 3)
            and float(args.best_final_depth_min) <= tail_depth <= float(args.best_final_depth_max)
            and abs(float(tail_final_pitch_deg)) <= float(args.success_pitch_limit_deg)
            and success_depth_rate_ok
            and success_q_ok
            and success_stern_ok
        )
        result = {
            "applied": True,
            "steps_run": int(steps_run),
            "final_depth": float(tail_depth),
            "final_pitch_deg": float(tail_final_pitch_deg),
            "final_q_deg_s": float(tail_final_q_deg_s),
            "final_depth_rate": float(tail_final_depth_rate),
            "final_stern_deg": float(tail_final_stern_deg),
            "terminal_code": int(tail_terminal_code),
            "early_terminated": bool(early_terminated),
            "tail_hold_pass": bool(tail_hold_pass),
            "trigger_label": trigger_label,
        }
        print(
            "success_hold_tail:",
            {
                "env_index": int(env_index),
                **result,
            },
        )
        return result

    def eval_result_is_success(result: dict[str, object]) -> bool:
        if bool(args.best_require_terminal_success) and not eval_result_has_terminal_success(result):
            return False
        if bool(args.best_require_first_hit) and not eval_result_has_first_hit(result):
            return False
        return bool(result["final_depth_in_band"]) and eval_tail_is_stable(
            result,
            tail_band_min_steps=int(args.best_tail_band_min_steps),
            tail_mean_abs_depth_error_max=float(args.best_tail_mean_abs_depth_error_max),
            tail_mean_abs_depth_rate_max=float(args.best_tail_mean_abs_depth_rate_max),
            tail_mean_abs_pitch_deg_max=float(args.best_tail_mean_abs_pitch_deg_max),
            tail_mean_abs_stern_deg_max=float(args.best_tail_mean_abs_stern_deg_max),
        )

    def enter_candidate_mode(reason: str) -> None:
        nonlocal current_expl_noise, candidate_mode
        if not args.candidate_success_enable or guarded_mode:
            return
        candidate_mode = True
        current_expl_noise = min(current_expl_noise, float(args.candidate_expl_noise))
        policy.set_lambda_bc(bc_controller.ensure_at_least(args.candidate_lambda_min))
        print(
            "candidate_success_mode:",
            {
                "reason": reason,
                "expl_noise": current_expl_noise,
                "lambda_bc": policy.lambda_bc,
            },
        )

    def enter_guarded_mode(reason: str) -> None:
        nonlocal current_expl_noise, guarded_mode, candidate_mode
        if not guarded_mode:
            policy.scale_learning_rates(args.guard_lr_decay)
        guarded_mode = True
        candidate_mode = False
        current_expl_noise = min(current_expl_noise, float(args.guard_expl_noise))
        policy.set_lambda_bc(bc_controller.ensure_at_least(args.guard_lambda_min))
        print(
            "guarded_mode:",
            {
                "reason": reason,
                "expl_noise": current_expl_noise,
                "lambda_bc": policy.lambda_bc,
                **policy.current_learning_rates(),
            },
        )

    def save_best_success(eval_label: str, eval_result: dict[str, object], eval_score: float) -> None:
        nonlocal best_success_eval_result
        best_success_eval_result = {
            "global_steps": int(global_steps),
            "eval_label": eval_label,
            "eval_score": float(eval_score),
            **eval_result,
        }
        policy.save(best_success_model_prefix)
        save_checkpoint(
            best_success_checkpoint_path,
            policy,
            replay_buffer,
            extra_state=checkpoint_extra_state(),
        )
        save_json(
            best_success_summary_path,
            {
                "criteria": {
                    "mode": "noearly",
                    "final_depth_min": float(args.best_final_depth_min),
                    "final_depth_max": float(args.best_final_depth_max),
                    "tail_window": int(args.eval_tail_window),
                    "tail_band_min_steps": int(args.best_tail_band_min_steps),
                    "tail_mean_abs_depth_error_max": float(args.best_tail_mean_abs_depth_error_max),
                    "tail_mean_abs_depth_rate_max": float(args.best_tail_mean_abs_depth_rate_max),
                    "tail_mean_abs_pitch_deg_max": float(args.best_tail_mean_abs_pitch_deg_max),
                    "tail_mean_abs_stern_deg_max": float(args.best_tail_mean_abs_stern_deg_max),
                    "require_first_hit": bool(args.best_require_first_hit),
                    "require_terminal_success": bool(args.best_require_terminal_success),
                    "eval_max_steps": eval_steps,
                    "reset_initial_depth": float(args.eval_reset_initial_depth),
                    "reset_initial_u": float(args.eval_reset_initial_u),
                },
                "best_success": best_success_eval_result,
                "best_success_model_prefix": best_success_model_prefix,
                "best_success_checkpoint_path": str(best_success_checkpoint_path),
            },
        )

    def save_hard_anchor(eval_label: str, eval_result: dict[str, object], eval_score: float) -> None:
        nonlocal hard_anchor_eval_result, hard_anchor_degrade_streak, recent_replay_added_since_anchor, anchor_replay_size
        hard_anchor_eval_result = {
            "global_steps": int(global_steps),
            "eval_label": eval_label,
            "eval_score": float(eval_score),
            **eval_result,
        }
        hard_anchor_degrade_streak = 0
        recent_replay_added_since_anchor = 0
        anchor_replay_size = int(replay_buffer.size)
        policy.save(hard_anchor_model_prefix)
        save_checkpoint(
            hard_anchor_checkpoint_path,
            policy,
            replay_buffer,
            extra_state=checkpoint_extra_state(),
        )
        save_json(
            hard_anchor_summary_path,
            {
                "criteria": {
                    "final_depth_max": float(args.gpu_anchor_final_depth_max),
                    "max_depth_max": float(args.gpu_anchor_max_depth_max),
                    "tail_band_min_steps": int(args.gpu_anchor_tail_band_min_steps),
                    "tail_mean_abs_depth_error_max": float(args.gpu_anchor_tail_mean_abs_depth_error_max),
                    "tail_mean_abs_depth_rate_max": float(args.gpu_anchor_tail_mean_abs_depth_rate_max),
                    "tail_mean_abs_pitch_deg_max": float(args.gpu_anchor_tail_mean_abs_pitch_deg_max),
                    "tail_mean_abs_stern_deg_max": float(args.gpu_anchor_tail_mean_abs_stern_deg_max),
                    "rollback_final_depth": float(args.gpu_hard_rollback_final_depth),
                    "rollback_patience": int(args.gpu_hard_rollback_patience),
                },
                "hard_anchor_eval": hard_anchor_eval_result,
                "hard_anchor_model_prefix": hard_anchor_model_prefix,
                "hard_anchor_checkpoint_path": str(hard_anchor_checkpoint_path),
                "anchor_replay_size": int(anchor_replay_size),
            },
        )

    def recover_hard_anchor(reason: str) -> bool:
        nonlocal current_expl_noise, rollback_count, obs, candidate_mode, guarded_mode
        nonlocal hard_anchor_degrade_streak, recent_replay_added_since_anchor, bad_state_streak, lambda_bc_freeze_until
        nonlocal anchor_replay_size, hard_anchor_eval_result
        if not hard_anchor_checkpoint_path.exists():
            return False
        checkpoint_payload = load_checkpoint(hard_anchor_checkpoint_path, policy, replay_buffer, map_location=args.device)
        extra_state = checkpoint_payload.get("extra_state", {}) if checkpoint_payload else {}
        elite_payload = extra_state.get("elite_buffer")
        if elite_payload:
            elite_buffer.load_state_dict(elite_payload)
        bc_payload = extra_state.get("bc_controller")
        if bc_payload:
            bc_controller.load_state_dict(bc_payload)
        rollback_count += 1
        hard_anchor_eval_result = extra_state.get("hard_anchor_eval", hard_anchor_eval_result)
        hard_anchor_degrade_streak = 0
        recent_replay_added_since_anchor = 0
        anchor_replay_size = int(extra_state.get("anchor_replay_size", replay_buffer.size))
        bad_state_streak = 0
        guarded_mode = True
        candidate_mode = False
        current_expl_noise = min(current_expl_noise, float(args.gpu_hard_rollback_noise))
        bc_controller.ensure_at_least(float(args.gpu_hard_rollback_lambda_min))
        policy.set_lambda_bc(max(float(extra_state.get("policy_lambda_bc", policy.lambda_bc)), float(args.gpu_hard_rollback_lambda_min)))
        lambda_bc_freeze_until = int(global_steps) + int(args.gpu_hard_rollback_freeze_steps)
        obs = env.reset()
        for env_index in range(args.num_envs):
            reset_episode_slot(env_index)
        print(
            "recover_hard_anchor:",
            {
                "reason": reason,
                "rollback_count": rollback_count,
                "expl_noise": current_expl_noise,
                "lambda_bc": policy.lambda_bc,
                "lambda_bc_freeze_until": int(lambda_bc_freeze_until),
                "recent_replay_discarded": int(extra_state.get("recent_replay_added_since_anchor", 0)),
            },
        )
        return True

    def recover_best_success(reason: str) -> bool:
        nonlocal current_expl_noise, rollback_count, obs, bad_state_streak, bad_recovery_count, candidate_mode, guarded_mode
        if not best_success_checkpoint_path.exists():
            return False
        checkpoint_payload = load_checkpoint(best_success_checkpoint_path, policy, replay_buffer, map_location=args.device)
        extra_state = checkpoint_payload.get("extra_state", {}) if checkpoint_payload else {}
        elite_payload = extra_state.get("elite_buffer")
        if elite_payload:
            elite_buffer.load_state_dict(elite_payload)
        bc_payload = extra_state.get("bc_controller")
        if bc_payload:
            bc_controller.load_state_dict(bc_payload)
        rollback_count += 1
        bad_recovery_count += 1 if reason == "bad_state_recovery" else 0
        bad_state_streak = 0
        guarded_mode = True
        candidate_mode = False
        current_expl_noise = min(
            float(args.guard_expl_noise),
            max(float(args.rollback_noise_min), float(args.bad_recovery_noise)),
        )
        policy.scale_learning_rates(args.rollback_lr_decay)
        policy.set_lambda_bc(
            bc_controller.ensure_at_least(
                max(float(args.bad_recovery_lambda), float(args.guard_lambda_min))
            )
        )
        obs = env.reset()
        for env_index in range(args.num_envs):
            reset_episode_slot(env_index)
        print(
            "recover_best_success:",
            {
                "reason": reason,
                "rollback_count": rollback_count,
                "bad_recovery_count": bad_recovery_count,
                "expl_noise": current_expl_noise,
                "lambda_bc": policy.lambda_bc,
            },
        )
        return True

    def run_periodic_eval(eval_label: str, *, event: str = "periodic") -> dict[str, object] | None:
        nonlocal best_eval, best_success_eval_result, hard_anchor_eval_result
        nonlocal current_expl_noise, guarded_mode, rollback_count, obs, candidate_mode, bad_state_streak
        nonlocal hard_anchor_degrade_streak, lambda_bc_freeze_until
        if eval_env is None:
            return None
        eval_result = evaluate_policy_noearly(
            policy,
            eval_env,
            target_depth=float(args.fixed_aim_depth),
            max_steps=eval_steps,
            band_min=float(args.best_final_depth_min),
            band_max=float(args.best_final_depth_max),
            tail_window=int(args.eval_tail_window),
        )
        eval_score = compute_eval_score(eval_result, target_depth=float(args.fixed_aim_depth))
        lambda_frozen = int(global_steps) < int(lambda_bc_freeze_until)
        bc_update = bc_controller.update(
            eval_score,
            allow_decrease=(not guarded_mode) and (not lambda_frozen),
            force_increase=guarded_mode and not eval_result_is_success(eval_result),
        )
        policy.set_lambda_bc(bc_update["lambda_bc"])
        if lambda_frozen:
            policy.set_lambda_bc(bc_controller.ensure_at_least(float(args.gpu_hard_rollback_lambda_min)))

        row = {
            "event": event,
            "label": eval_label,
            "global_steps": int(global_steps),
            "final_depth": float(eval_result["final_depth"]),
            "final_depth_in_band": bool(eval_result["final_depth_in_band"]),
            "max_depth": float(eval_result["max_depth"]),
            "avg_abs_depth_error": float(eval_result["avg_abs_depth_error"]),
            "avg_reward_progress": float(eval_result["avg_reward_progress"]),
            "band_steps": int(eval_result["band_steps"]),
            "tail_band_steps": int(eval_result["tail_band_steps"]),
            "tail_mean_abs_depth_error": float(eval_result["tail_mean_abs_depth_error"]),
            "tail_mean_abs_depth_rate": float(eval_result["tail_mean_abs_depth_rate"]),
            "tail_mean_abs_pitch_deg": float(eval_result["tail_mean_abs_pitch_deg"]),
            "tail_mean_abs_stern_deg": float(eval_result["tail_mean_abs_stern_deg"]),
            "first_hit_step": int(eval_result["first_hit_step"]),
            "final_pitch_deg": float(eval_result["final_pitch_deg"]),
            "final_q_deg_s": float(eval_result["final_q_deg_s"]),
            "final_stern_deg": float(eval_result["final_stern_deg"]),
            "final_depth_rate": float(eval_result["final_depth_rate"]),
            "avg_reward": float(eval_result["avg_reward"]),
            "terminal_code": int(eval_result["terminal_code"]),
            "timeout": bool(eval_result["timeout"]),
            "depth_limit": bool(eval_result["depth_limit"]),
            "unsafe_depth": bool(eval_result["unsafe_depth"]),
            "invalid_state": bool(eval_result["invalid_state"]),
            "eval_score": float(eval_score),
            "lambda_bc": float(policy.lambda_bc),
            "degrade_streak": int(bc_update["degrade_streak"]),
            "guarded_mode": bool(guarded_mode),
            "candidate_mode": bool(candidate_mode),
            "bad_state_streak": int(bad_state_streak),
            "bad_recovery_count": int(bad_recovery_count),
            "rollback_count": int(rollback_count),
            "elite_episodes": int(elite_buffer.num_episodes),
            "elite_transitions": int(elite_buffer.num_transitions),
            "hard_anchor_active": bool(hard_anchor_eval_result is not None),
            "hard_anchor_degrade_streak": int(hard_anchor_degrade_streak),
            "recent_replay_added_since_anchor": int(recent_replay_added_since_anchor),
            "lambda_bc_frozen": bool(lambda_frozen),
            "is_best": False,
            "is_best_success": False,
        }

        if is_better_eval(eval_result, best_eval, target_depth=float(args.fixed_aim_depth), args=args):
            best_eval = {
                "global_steps": int(global_steps),
                "eval_label": eval_label,
                "eval_score": float(eval_score),
                **eval_result,
            }
            row["is_best"] = True
            policy.save(best_model_prefix)
            save_checkpoint(
                best_checkpoint_path,
                policy,
                replay_buffer,
                extra_state=checkpoint_extra_state(),
            )
            save_json(
                best_eval_summary_path,
                {
                "criteria": {
                    "mode": "noearly",
                    "final_depth_min": float(args.best_final_depth_min),
                    "final_depth_max": float(args.best_final_depth_max),
                    "tail_window": int(args.eval_tail_window),
                    "tail_band_min_steps": int(args.best_tail_band_min_steps),
                    "tail_mean_abs_depth_error_max": float(args.best_tail_mean_abs_depth_error_max),
                    "tail_mean_abs_depth_rate_max": float(args.best_tail_mean_abs_depth_rate_max),
                    "tail_mean_abs_pitch_deg_max": float(args.best_tail_mean_abs_pitch_deg_max),
                    "tail_mean_abs_stern_deg_max": float(args.best_tail_mean_abs_stern_deg_max),
                    "require_first_hit": bool(args.best_require_first_hit),
                    "require_terminal_success": bool(args.best_require_terminal_success),
                    "eval_max_steps": eval_steps,
                    "reset_initial_depth": float(args.eval_reset_initial_depth),
                    "reset_initial_u": float(args.eval_reset_initial_u),
                },
                    "best_eval": best_eval,
                    "best_model_prefix": best_model_prefix,
                    "best_checkpoint_path": str(best_checkpoint_path),
                },
            )
            if bool(args.gpu_hard_rollback_enable) and hard_anchor_is_qualified(best_eval):
                save_hard_anchor(eval_label, eval_result, eval_score)
                row["hard_anchor_active"] = True
                row["hard_anchor_degrade_streak"] = 0
                row["recent_replay_added_since_anchor"] = 0

        success_eval = eval_result_is_success(eval_result)
        if success_eval and is_better_eval(eval_result, best_success_eval_result, target_depth=float(args.fixed_aim_depth), args=args):
            save_best_success(eval_label, eval_result, eval_score)
            row["is_best_success"] = True
            enter_guarded_mode("validated_success")

        if bool(args.gpu_hard_rollback_enable) and hard_anchor_eval_result is not None:
            rollback_bad = float(eval_result["final_depth"]) > float(args.gpu_hard_rollback_final_depth)
            rollback_good = hard_anchor_is_qualified(eval_result)
            if rollback_good:
                hard_anchor_degrade_streak = 0
            elif rollback_bad:
                hard_anchor_degrade_streak += 1
            else:
                hard_anchor_degrade_streak = 0
            row["hard_anchor_degrade_streak"] = int(hard_anchor_degrade_streak)

            if int(args.gpu_hard_rollback_patience) > 0 and hard_anchor_degrade_streak >= int(args.gpu_hard_rollback_patience):
                recover_hard_anchor("gpu_hard_rollback")
                row["rollback_count"] = int(rollback_count)
                row["guarded_mode"] = True
                row["candidate_mode"] = False
                row["lambda_bc"] = float(policy.lambda_bc)
                row["hard_anchor_degrade_streak"] = int(hard_anchor_degrade_streak)
                row["recent_replay_added_since_anchor"] = int(recent_replay_added_since_anchor)

        bad_state = (
            guarded_mode
            and best_success_eval_result is not None
            and float(eval_result["final_depth"]) <= float(args.bad_final_depth_threshold)
            and float(eval_result["avg_abs_depth_error"]) >= float(args.bad_avg_abs_err_threshold)
            and float(eval_result["avg_reward_progress"]) <= float(args.bad_progress_threshold)
        )
        if bad_state:
            bad_state_streak += 1
        else:
            bad_state_streak = 0

        if (
            guarded_mode
            and best_success_eval_result is not None
            and int(args.bad_state_patience) > 0
            and bad_state_streak >= int(args.bad_state_patience)
        ):
            recover_best_success("bad_state_recovery")
            row["bad_recovery_count"] = int(bad_recovery_count)
            row["rollback_count"] = int(rollback_count)
            row["lambda_bc"] = float(policy.lambda_bc)
            row["guarded_mode"] = True
            row["candidate_mode"] = False
            row["bad_state_streak"] = int(bad_state_streak)

        eval_history.append(row)
        save_eval_history(eval_history_path, eval_history)
        print(
            "eval_noearly:",
            {
                "event": event,
                "label": eval_label,
                "global_steps": int(global_steps),
                "final_depth": row["final_depth"],
                "in_band": row["final_depth_in_band"],
                "max_depth": row["max_depth"],
                "lambda_bc": row["lambda_bc"],
                "guarded": row["guarded_mode"],
                "candidate": row["candidate_mode"],
                "bad_state_streak": row["bad_state_streak"],
                "is_best": row["is_best"],
                "is_best_success": row["is_best_success"],
            },
        )
        return eval_result

    def finalize_episode(
        env_index: int,
        *,
        target_depth_value: float,
        final_depth_value: float,
        final_terminal_code: int,
        hold_tail_applied: bool,
        hold_tail_pass: bool,
        hold_tail_steps_run: int,
        hold_tail_terminal_code: int,
        hold_tail_trigger: str,
    ) -> bool:
        steps = max(int(episode_step_count[env_index]), 1)
        row = {
            "avg_reward": float(episode_reward_sum[env_index] / steps),
            "success": 1 if (hold_tail_pass if hold_tail_applied else final_terminal_code == 1) else 0,
            "reward_success_bonus_sum": float(episode_reward_success_bonus_sum[env_index]),
            "success_band_steps": int(episode_success_band_steps[env_index]),
            "aim_depth": float(target_depth_value),
            "final_depth": float(final_depth_value),
            "max_depth": float(episode_max_depth[env_index]),
            "avg_abs_pitch_deg": float(episode_pitch_abs_sum[env_index] / steps),
            "avg_reward_progress": float(episode_reward_progress_sum[env_index] / steps),
            "tail_avg_abs_depth_error": float(np.mean(episode_tail_depth_errors[env_index])) if episode_tail_depth_errors[env_index] else 0.0,
            "tail_avg_reward_progress": float(np.mean(episode_tail_reward_progress[env_index])) if episode_tail_reward_progress[env_index] else 0.0,
            "hold_tail_applied": int(hold_tail_applied),
            "hold_tail_pass": int(hold_tail_pass),
            "hold_tail_steps": int(hold_tail_steps_run),
            "hold_tail_terminal_code": int(hold_tail_terminal_code),
            "hold_tail_trigger": str(hold_tail_trigger),
            "terminal_code": int(final_terminal_code),
        }
        elite_buffer.maybe_add_episode(
            episode_states[env_index],
            episode_actions[env_index],
            row,
            guarded_mode=guarded_mode,
            guarded_topk_min_depth=args.guarded_topk_min_depth,
            guarded_topk_max_depth=args.guarded_topk_max_depth,
            guarded_topk_max_overshoot=args.guarded_topk_max_overshoot,
            guarded_topk_tail_error_max=args.guarded_topk_tail_error_max,
            guarded_topk_tail_progress_min=args.guarded_topk_tail_progress_min,
            pre_success_mode=best_success_eval_result is None,
            pre_success_mid_depth=(
                args.candidate_topk_mid_depth if candidate_mode else args.elite_pre_success_mid_depth
            ),
            pre_success_far_progress_min=(
                args.candidate_topk_far_progress_min if candidate_mode else args.elite_pre_success_far_progress_min
            ),
            pre_success_min_progress=(
                args.candidate_topk_min_progress if candidate_mode else args.elite_pre_success_min_progress
            ),
        )
        success_flag = int(row["success"]) > 0
        reset_episode_slot(env_index)
        return success_flag

    def seed_pd_demonstrations() -> None:
        nonlocal pd_demo_episode_count, pd_demo_transition_count
        demo_episodes = max(int(args.pd_demo_episodes), 0)
        if demo_episodes <= 0:
            return

        demo_steps = max(int(args.pd_demo_steps), 1)
        pd_config = replace(
            config,
            max_steps=max(int(config.max_steps), demo_steps),
            success_bonus=0.0,
            reward_success_step_bonus=0.0,
            success_hold_steps=max(10000, demo_steps + 1),
            failure_depth_margin=max(float(config.failure_depth_margin), 100.0),
            safety_depth_multiplier=max(float(config.safety_depth_multiplier), 100.0),
            depth_limit=max(float(config.depth_limit), 100.0),
        )
        pd_env = DepthVectorEnv(num_envs=1, config=pd_config, device=args.device)
        target_depth_value = float(args.fixed_aim_depth)
        pd_tail_episode_count = 0

        def contiguous_slice_indices(depth_values: list[float], lower: float, upper: float) -> tuple[int, int]:
            best_start = -1
            best_end = -1
            run_start = -1
            for index, depth_value in enumerate(depth_values):
                in_band = float(lower) <= float(depth_value) <= float(upper)
                if in_band and run_start < 0:
                    run_start = index
                if not in_band and run_start >= 0:
                    best_start = run_start
                    best_end = index
                    run_start = -1
            if run_start >= 0:
                best_start = run_start
                best_end = len(depth_values)
            return best_start, best_end

        for episode_index in range(demo_episodes):
            pd_obs = pd_env.reset(target_depths=[target_depth_value], initial_states=[0.0] * 12)
            states: list[np.ndarray] = []
            actions: list[np.ndarray] = []
            depth_trace: list[float] = []
            reward_sum = 0.0
            reward_progress_sum = 0.0
            reward_success_bonus_sum = 0.0
            pitch_abs_sum = 0.0
            success_band_steps = 0
            max_depth_value = 0.0
            tail_depth_errors: list[float] = []
            tail_reward_progress: list[float] = []

            for _ in range(demo_steps):
                state_tensor = pd_env.state[0]
                depth_value = float(state_tensor[2].item())
                pitch_value = float(state_tensor[4].item())
                w_value = float(state_tensor[8].item())
                q_value = float(state_tensor[10].item())
                depth_error = target_depth_value - depth_value
                action_value = (
                    float(args.pd_k_depth) * depth_error
                    + float(args.pd_k_pitch) * pitch_value
                    + float(args.pd_k_q) * q_value
                    + float(args.pd_k_w) * w_value
                )
                action_value = float(np.clip(action_value, -1.0, 1.0))
                action_array = np.asarray([action_value], dtype=np.float32)
                states.append(pd_obs.detach().cpu().numpy()[0].copy())
                actions.append(action_array.copy())
                depth_trace.append(depth_value)
                next_pd_obs, pd_reward, pd_done, pd_info = pd_env.step(
                    torch.tensor([[action_value]], device=pd_env.device, dtype=pd_env.dtype)
                )
                replay_buffer.add(
                    pd_obs.detach().cpu().numpy()[0],
                    action_array,
                    next_pd_obs.detach().cpu().numpy()[0],
                    float(pd_reward[0].detach().cpu().item()),
                    float(pd_done[0].detach().cpu().item()),
                )
                pd_demo_transition_count += 1
                reward_sum += float(pd_reward[0].detach().cpu().item())
                reward_progress_value = float(pd_info["reward_progress"][0].detach().cpu().item())
                reward_progress_sum += reward_progress_value
                reward_success_bonus_sum += float(pd_info["reward_success_bonus"][0].detach().cpu().item())
                pitch_abs_sum += float(pd_info["pitch_deg_abs"][0].detach().cpu().item())
                max_depth_value = max(max_depth_value, float(pd_info["depth"][0].detach().cpu().item()))
                success_band_steps += int(pd_info["in_success_band"][0].detach().cpu().item())
                tail_depth_errors.append(float(pd_info["depth_error"][0].detach().cpu().item()))
                tail_reward_progress.append(reward_progress_value)
                if len(tail_depth_errors) > tail_window:
                    tail_depth_errors.pop(0)
                if len(tail_reward_progress) > tail_window:
                    tail_reward_progress.pop(0)
                pd_obs = next_pd_obs
                if bool(pd_done[0].detach().cpu().item()):
                    break

            steps = max(len(states), 1)
            final_depth_value = float(pd_env.state[0, 2].detach().cpu().item())
            final_in_band = float(args.best_final_depth_min) <= final_depth_value <= float(args.best_final_depth_max)
            row = {
                "avg_reward": float(reward_sum / steps),
                "success": 1 if final_in_band else 0,
                "reward_success_bonus_sum": float(reward_success_bonus_sum),
                "success_band_steps": int(success_band_steps),
                "aim_depth": float(target_depth_value),
                "final_depth": float(final_depth_value),
                "max_depth": float(max_depth_value),
                "avg_abs_pitch_deg": float(pitch_abs_sum / steps),
                "avg_reward_progress": float(reward_progress_sum / steps),
                "tail_avg_abs_depth_error": float(np.mean(tail_depth_errors)) if tail_depth_errors else 0.0,
                "tail_avg_reward_progress": float(np.mean(tail_reward_progress)) if tail_reward_progress else 0.0,
                "terminal_code": int(pd_info["terminal_code"][0].detach().cpu().item()),
                "hold_tail_applied": 0,
                "hold_tail_pass": 0,
                "hold_tail_steps": 0,
                "hold_tail_terminal_code": 0,
                "hold_tail_trigger": "pd_demo",
            }
            transition_weights = np.ones((len(states),), dtype=np.float32)
            for index, depth_value in enumerate(depth_trace):
                if float(args.pd_mid_depth_min) <= float(depth_value) <= float(args.pd_mid_depth_max):
                    transition_weights[index] = max(transition_weights[index], float(args.pd_mid_transition_weight))
                if float(args.pd_near_depth_min) <= float(depth_value) <= float(args.pd_near_depth_max):
                    transition_weights[index] = max(transition_weights[index], float(args.pd_near_transition_weight))
            elite_buffer.maybe_add_episode(
                states,
                actions,
                row,
                guarded_mode=False,
                pre_success_mode=False,
                transition_weights=transition_weights,
            )
            mid_start, mid_end = contiguous_slice_indices(
                depth_trace,
                float(args.pd_mid_depth_min),
                float(args.pd_mid_depth_max),
            )
            if mid_start >= 0 and mid_end > mid_start:
                mid_states = states[mid_start:mid_end]
                mid_actions = actions[mid_start:mid_end]
                mid_weights = np.full((len(mid_states),), max(float(args.pd_mid_transition_weight), 1.0), dtype=np.float32)
                mid_row = dict(row)
                mid_row["hold_tail_trigger"] = "pd_demo_mid"
                for _ in range(max(int(args.pd_mid_segment_copies), 0)):
                    elite_buffer.maybe_add_episode(
                        mid_states,
                        mid_actions,
                        mid_row,
                        guarded_mode=False,
                        pre_success_mode=False,
                        transition_weights=mid_weights,
                        force_reason="pd_mid",
                    )
                    pd_tail_episode_count += 1
            near_start, near_end = contiguous_slice_indices(
                depth_trace,
                float(args.pd_near_depth_min),
                float(args.pd_near_depth_max),
            )
            if near_start >= 0 and near_end > near_start:
                near_states = states[near_start:near_end]
                near_actions = actions[near_start:near_end]
                near_weights = np.full((len(near_states),), max(float(args.pd_near_transition_weight), 1.0), dtype=np.float32)
                near_row = dict(row)
                near_row["hold_tail_trigger"] = "pd_demo_near"
                for _ in range(max(int(args.pd_near_segment_copies), 0)):
                    elite_buffer.maybe_add_episode(
                        near_states,
                        near_actions,
                        near_row,
                        guarded_mode=False,
                        pre_success_mode=False,
                        transition_weights=near_weights,
                        force_reason="pd_near",
                    )
                    pd_tail_episode_count += 1
            pd_demo_episode_count += 1

        print(
            "pd_demo_seed:",
            {
                "episodes": int(pd_demo_episode_count),
                "tail_segments": int(pd_tail_episode_count),
                "transitions": int(pd_demo_transition_count),
                "elite_episodes": int(elite_buffer.num_episodes),
                "elite_transitions": int(elite_buffer.num_transitions),
                "gains": [
                    float(args.pd_k_depth),
                    float(args.pd_k_pitch),
                    float(args.pd_k_q),
                    float(args.pd_k_w),
                ],
            },
        )

    seed_pd_demonstrations()

    while global_steps < args.total_steps:
        if global_steps < args.start_timesteps:
            action = torch.empty((args.num_envs, 1), device=env.device).uniform_(-1.0, 1.0)
        else:
            action = torch.as_tensor(
                policy.select_action(obs.detach().cpu().numpy()),
                device=env.device,
                dtype=env.dtype,
            )
            action = (action + torch.randn_like(action) * current_expl_noise).clamp(-1.0, 1.0)

        active_mask = (~env.done).detach().cpu().numpy().astype(bool)
        obs_np = obs.detach().cpu().numpy()
        action_np = action.detach().cpu().numpy()
        for env_index, is_active in enumerate(active_mask):
            if not is_active:
                continue
            episode_states[env_index].append(obs_np[env_index].copy())
            episode_actions[env_index].append(action_np[env_index].copy())

        next_obs, reward, done, info = env.step(action)
        replay_buffer.add_batch(
            obs.detach().cpu().numpy(),
            action.detach().cpu().numpy(),
            next_obs.detach().cpu().numpy(),
            reward.detach().cpu().numpy(),
            done.detach().cpu().numpy(),
        )
        add_recent_replay_count(args.num_envs)
        global_steps += args.num_envs

        reward_np = reward.detach().cpu().numpy().reshape(-1)
        done_np = done.detach().cpu().numpy().astype(bool)
        target_depth_np = env.target_depth.detach().cpu().numpy().reshape(-1)
        depth_np = info["depth"].detach().cpu().numpy().reshape(-1)
        pitch_abs_np = info["pitch_deg_abs"].detach().cpu().numpy().reshape(-1)
        depth_error_np = info["depth_error"].detach().cpu().numpy().reshape(-1)
        reward_progress_np = info["reward_progress"].detach().cpu().numpy().reshape(-1)
        reward_success_bonus_np = info["reward_success_bonus"].detach().cpu().numpy().reshape(-1)
        in_success_band_np = info["in_success_band"].detach().cpu().numpy().astype(bool).reshape(-1)
        stern_np = info["stern"].detach().cpu().numpy().reshape(-1) if "stern" in info else None
        terminal_code_np = info["terminal_code"].detach().cpu().numpy().reshape(-1)

        for env_index, is_active in enumerate(active_mask):
            if not is_active:
                continue
            accumulate_episode_step(
                env_index,
                reward_value=float(reward_np[env_index]),
                reward_progress_value=float(reward_progress_np[env_index]),
                reward_success_bonus_value=float(reward_success_bonus_np[env_index]),
                pitch_abs_value=float(pitch_abs_np[env_index]),
                depth_error_value=float(depth_error_np[env_index]),
                in_success_band_value=bool(in_success_band_np[env_index]),
                depth_value=float(depth_np[env_index]),
            )

        if replay_buffer.size >= args.batch_size and global_steps >= args.start_timesteps:
            for _ in range(args.train_updates_per_step):
                policy.train_step(replay_buffer, batch_size=args.batch_size, elite_buffer=elite_buffer)

        train_success_seen = False
        extra_reset_mask = np.zeros(args.num_envs, dtype=bool)

        if hold_tail_env is not None and pre_success_tail_steps > 0:
            pre_success_trigger_mask = (
                active_mask
                & (~done_np)
                & (
                    (depth_np >= float(args.pre_success_tail_depth_threshold))
                    | (depth_error_np <= float(args.pre_success_tail_abs_err_threshold))
                )
            )
            for env_index, should_trigger in enumerate(pre_success_trigger_mask):
                if not should_trigger:
                    continue
                hold_tail_result = run_success_hold_tail(
                    env_index,
                    initial_state=env.state[env_index].detach().cpu().numpy().copy(),
                    target_depth=float(target_depth_np[env_index]),
                    last_action=action_np[env_index].copy(),
                    last_stern_rad=float(stern_np[env_index]) if stern_np is not None else None,
                    steps_limit=pre_success_tail_steps,
                    noise_scale=pre_success_tail_noise,
                    trigger_label="pre_success",
                )
                success_flag = finalize_episode(
                    env_index,
                    target_depth_value=float(target_depth_np[env_index]),
                    final_depth_value=float(hold_tail_result["final_depth"]),
                    final_terminal_code=int(hold_tail_result["terminal_code"]),
                    hold_tail_applied=bool(hold_tail_result["applied"]),
                    hold_tail_pass=bool(hold_tail_result["tail_hold_pass"]),
                    hold_tail_steps_run=int(hold_tail_result["steps_run"]),
                    hold_tail_terminal_code=int(hold_tail_result["terminal_code"]),
                    hold_tail_trigger=str(hold_tail_result["trigger_label"]),
                )
                train_success_seen = train_success_seen or success_flag
                extra_reset_mask[env_index] = True

        for env_index, is_done in enumerate(done_np):
            if (not is_done) or extra_reset_mask[env_index]:
                continue
            final_depth_value = float(depth_np[env_index])
            final_terminal_code = int(terminal_code_np[env_index])
            hold_tail_applied = False
            hold_tail_pass = False
            hold_tail_steps_run = 0
            hold_tail_terminal_code = 0
            if final_terminal_code == 1 and hold_tail_env is not None and hold_tail_steps > 0:
                hold_tail_result = run_success_hold_tail(
                    env_index,
                    initial_state=env.state[env_index].detach().cpu().numpy().copy(),
                    target_depth=float(target_depth_np[env_index]),
                    last_action=action_np[env_index].copy(),
                    last_stern_rad=float(stern_np[env_index]) if stern_np is not None else None,
                    steps_limit=hold_tail_steps,
                    noise_scale=hold_tail_noise,
                    trigger_label="success",
                )
                hold_tail_applied = bool(hold_tail_result["applied"])
                hold_tail_pass = bool(hold_tail_result["tail_hold_pass"])
                hold_tail_steps_run = int(hold_tail_result["steps_run"])
                hold_tail_terminal_code = int(hold_tail_result["terminal_code"])
                final_depth_value = float(hold_tail_result["final_depth"])
                final_terminal_code = int(hold_tail_terminal_code)
            success_flag = finalize_episode(
                env_index,
                target_depth_value=float(target_depth_np[env_index]),
                final_depth_value=float(final_depth_value),
                final_terminal_code=int(final_terminal_code),
                hold_tail_applied=bool(hold_tail_applied),
                hold_tail_pass=bool(hold_tail_pass),
                hold_tail_steps_run=int(hold_tail_steps_run),
                hold_tail_terminal_code=int(hold_tail_terminal_code),
                hold_tail_trigger="success" if hold_tail_applied else "none",
            )
            train_success_seen = train_success_seen or success_flag

        obs = next_obs
        reset_mask = torch.as_tensor(done_np | extra_reset_mask, device=env.device, dtype=torch.bool)
        if reset_mask.any():
            obs = env.reset(reset_mask)

        reward_trace.append(float(reward.mean().detach().cpu()))
        step_trace.append(global_steps)

        if train_success_seen:
            if bool(args.best_success_eval):
                candidate_eval = run_periodic_eval(
                    eval_label=f"candidate_success_step_{global_steps}",
                    event="candidate_success_eval",
                )
                if candidate_eval is not None and not eval_result_is_success(candidate_eval):
                    enter_candidate_mode("train_success_but_eval_failed")
            else:
                candidate_eval = run_periodic_eval(
                    eval_label=f"candidate_success_step_{global_steps}",
                    event="train_success_direct",
                )
                if candidate_eval is not None and eval_result_is_success(candidate_eval):
                    enter_guarded_mode("train_success_direct")

        if next_eval_step is not None and global_steps >= next_eval_step:
            run_periodic_eval(eval_label=f"step_{global_steps}")
            next_eval_step += eval_interval

    if eval_interval > 0 and (not eval_history or eval_history[-1]["global_steps"] != int(global_steps)):
        run_periodic_eval(eval_label="final")

    elapsed = max(time.perf_counter() - start_time, 1e-6)
    steps_per_second = global_steps / elapsed
    model_prefix = str(output_dir / "td3_depth_final")
    if args.save_model:
        policy.save(model_prefix)
    save_plot(output_dir, step_trace, reward_trace)
    summary = {
        "device": args.device,
        "num_envs": args.num_envs,
        "total_steps": global_steps,
        "loaded_checkpoint_path": loaded_checkpoint_path,
        "steps_per_second": steps_per_second,
        "mean_recent_reward": float(np.mean(reward_trace[-10:])) if reward_trace else 0.0,
        "output_dir": str(output_dir),
        "reward_curve_path": str(output_dir / "reward_curve.png") if plt is not None else "",
        "model_prefix": model_prefix if args.save_model else "",
        "eval_history_path": str(eval_history_path) if eval_interval > 0 else "",
        "best_eval_summary_path": str(best_eval_summary_path) if best_eval is not None else "",
        "best_model_prefix": best_model_prefix if best_eval is not None else "",
        "best_checkpoint_path": str(best_checkpoint_path) if best_eval is not None else "",
        "best_eval": best_eval or {},
        "hard_anchor_summary_path": str(hard_anchor_summary_path) if hard_anchor_eval_result is not None else "",
        "hard_anchor_model_prefix": hard_anchor_model_prefix if hard_anchor_eval_result is not None else "",
        "hard_anchor_checkpoint_path": str(hard_anchor_checkpoint_path) if hard_anchor_eval_result is not None else "",
        "hard_anchor_eval": hard_anchor_eval_result or {},
        "hard_anchor_degrade_streak": int(hard_anchor_degrade_streak),
        "recent_replay_added_since_anchor": int(recent_replay_added_since_anchor),
        "anchor_replay_size": int(anchor_replay_size),
        "lambda_bc_freeze_until": int(lambda_bc_freeze_until),
        "best_success_summary_path": str(best_success_summary_path) if best_success_eval_result is not None else "",
        "best_success_model_prefix": best_success_model_prefix if best_success_eval_result is not None else "",
        "best_success_checkpoint_path": str(best_success_checkpoint_path) if best_success_eval_result is not None else "",
        "best_success_eval": best_success_eval_result or {},
        "lambda_bc": float(policy.lambda_bc),
        "guarded_mode": bool(guarded_mode),
        "candidate_mode": bool(candidate_mode),
        "rollback_count": int(rollback_count),
        "bad_state_streak": int(bad_state_streak),
        "bad_recovery_count": int(bad_recovery_count),
        "elite_episodes": int(elite_buffer.num_episodes),
        "elite_transitions": int(elite_buffer.num_transitions),
        "hold_tail_episodes": int(hold_tail_episodes),
        "hold_tail_transitions": int(hold_tail_transitions),
        "hold_tail_early_termination_count": int(hold_tail_early_termination_count),
        "pre_success_hold_tail_episodes": int(pre_success_hold_tail_episodes),
        "pd_demo_episode_count": int(pd_demo_episode_count),
        "pd_demo_transition_count": int(pd_demo_transition_count),
        "last_actor_bc_loss": float(policy.last_train_stats.get("actor_bc_loss", 0.0)),
    }
    artifact_manifest = {
        "args": vars(args),
        "env_config": asdict(config),
        "summary": summary,
        "artifacts": {
            "train_summary_pt": str(output_dir / "train_summary.pt"),
            "train_summary_json": str(output_dir / "train_summary.json"),
            "reward_curve_png": str(output_dir / "reward_curve.png") if plt is not None else "",
            "model_prefix": model_prefix if args.save_model else "",
            "eval_history_csv": str(eval_history_path) if eval_interval > 0 else "",
            "best_eval_summary_json": str(best_eval_summary_path) if best_eval is not None else "",
            "best_model_prefix": best_model_prefix if best_eval is not None else "",
            "best_checkpoint_path": str(best_checkpoint_path) if best_eval is not None else "",
            "hard_anchor_summary_json": str(hard_anchor_summary_path) if hard_anchor_eval_result is not None else "",
            "hard_anchor_model_prefix": hard_anchor_model_prefix if hard_anchor_eval_result is not None else "",
            "hard_anchor_checkpoint_path": str(hard_anchor_checkpoint_path) if hard_anchor_eval_result is not None else "",
            "best_success_summary_json": str(best_success_summary_path) if best_success_eval_result is not None else "",
            "best_success_model_prefix": best_success_model_prefix if best_success_eval_result is not None else "",
            "best_success_checkpoint_path": str(best_success_checkpoint_path) if best_success_eval_result is not None else "",
        },
    }
    torch.save(summary, output_dir / "train_summary.pt")
    save_json(output_dir / "train_summary.json", artifact_manifest)
    print(summary)
    print("train_summary_json:", output_dir / "train_summary.json")
    if args.save_model:
        print("model_prefix:", model_prefix)


if __name__ == "__main__":
    main()
