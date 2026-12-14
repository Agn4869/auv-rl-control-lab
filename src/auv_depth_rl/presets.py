from __future__ import annotations

from typing import Dict, Iterable


TASK_PRESETS: dict[str, dict[str, float | int | str]] = {
    "stage1_reach_v1": {
        "fixed_aim_depth": 3.0,
        "max_steps": 320,
        "success_depth_threshold": 0.30,
        "success_pitch_limit_deg": 18.0,
        "success_depth_rate_threshold": 0.08,
        "success_q_limit_deg_s": 4.0,
        "success_stern_limit_deg": 6.0,
        "success_hold_steps": 4,
        "success_bonus": 12.0,
        "reward_depth_coeff": 1.8,
        "reward_pitch_coeff": 0.0020,
        "reward_q_coeff": 0.0020,
        "reward_elevator_delta_coeff": 0.0025,
        "reward_elevator_mag_coeff": 0.0003,
        "reward_progress_coeff": 3.0,
        "reward_stall_penalty": 0.05,
        "reward_target_overshoot_linear_coeff": 0.0,
        "reward_overshoot_coeff": 0.60,
        "reward_near_target_band": 0.0,
        "reward_near_target_pitch_scale": 0.0,
        "reward_near_target_q_scale": 0.0,
        "reward_near_target_elevator_scale": 0.0,
        "reward_brake_zone": 0.0,
        "reward_brake_depth_rate_coeff": 0.0,
        "reward_brake_stern_coeff": 0.0,
        "reward_brake_wrong_sign_coeff": 0.0,
        "near_target_stern_limit_band": 1.0,
        "near_target_stern_limit_min_scale": 0.25,
    },
    "stage2_hold_v1": {
        "fixed_aim_depth": 3.0,
        "max_steps": 320,
        "success_depth_threshold": 0.20,
        "success_pitch_limit_deg": 10.0,
        "success_depth_rate_threshold": 0.03,
        "success_q_limit_deg_s": 2.0,
        "success_stern_limit_deg": 2.0,
        "success_hold_steps": 6,
        "success_bonus": 20.0,
        "reward_success_step_bonus": 0.10,
        "reward_hold_base": 0.08,
        "reward_hold_growth": 0.01,
        "reward_hold_max_steps": 80,
        "reward_hold_milestone1_steps": 20,
        "reward_hold_milestone1_bonus": 2.0,
        "reward_hold_milestone2_steps": 40,
        "reward_hold_milestone2_bonus": 4.0,
        "reward_hold_milestone3_steps": 80,
        "reward_hold_milestone3_bonus": 8.0,
        "reward_depth_coeff": 1.6,
        "reward_pitch_coeff": 0.0025,
        "reward_q_coeff": 0.0025,
        "reward_elevator_delta_coeff": 0.0030,
        "reward_elevator_mag_coeff": 0.0006,
        "reward_progress_coeff": 2.5,
        "reward_target_overshoot_linear_coeff": 1.5,
        "reward_overshoot_coeff": 2.5,
        "reward_near_target_band": 1.2,
        "reward_near_target_pitch_scale": 2.5,
        "reward_near_target_q_scale": 3.0,
        "reward_near_target_elevator_scale": 5.0,
        "reward_brake_zone": 0.8,
        "reward_brake_depth_rate_coeff": 3.0,
        "reward_brake_stern_coeff": 0.03,
        "reward_brake_wrong_sign_coeff": 0.06,
        "near_target_stern_limit_band": 1.0,
        "near_target_stern_limit_min_scale": 0.25,
    },
}


TD3_RUNTIME_PRESETS: dict[str, dict[str, float | int | str]] = {
    "p620_v1": {
        "device": "cuda",
        "num_envs": 32,
        "total_steps": 262144,
        "start_timesteps": 8192,
        "batch_size": 128,
        "replay_size": 200000,
        "train_updates_per_step": 16,
        "eval_interval": 8192,
        "expl_noise": 0.20,
        "policy_noise": 0.20,
        "noise_clip": 0.20,
        "save_model": 1,
    },
    "debug_fast_v1": {
        "device": "cpu",
        "num_envs": 8,
        "total_steps": 4096,
        "start_timesteps": 256,
        "batch_size": 64,
        "replay_size": 50000,
        "train_updates_per_step": 4,
        "eval_interval": 1024,
        "save_model": 1,
    },
}


# Experimental fixed-weight imitation baseline, evaluated separately by seed.
TD3_RUNTIME_PRESETS["pd_guided_v1"] = {
    **TD3_RUNTIME_PRESETS["debug_fast_v1"],
    "pd_demo_episodes": 2,
    "lambda_bc_init": 100.0,
    "lambda_bc_min": 100.0,
    "lambda_bc_max": 100.0,
    "eval_interval": 4096,
}


PPO_RUNTIME_PRESETS: dict[str, dict[str, float | int | str]] = {
    "p620_v1": {
        "device": "cuda",
        "num_envs": 32,
        "total_steps": 262144,
        "n_steps": 128,
        "batch_size": 256,
        "n_epochs": 10,
        "learning_rate": 3.0e-4,
        "gae_lambda": 0.95,
        "gamma": 0.99,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "eval_interval": 8192,
        "save_model": 1,
    },
    "debug_fast_v1": {
        "device": "cpu",
        "num_envs": 8,
        "total_steps": 4096,
        "n_steps": 64,
        "batch_size": 64,
        "n_epochs": 4,
        "learning_rate": 3.0e-4,
        "gae_lambda": 0.95,
        "gamma": 0.99,
        "clip_range": 0.2,
        "ent_coef": 0.0,
        "vf_coef": 0.5,
        "max_grad_norm": 0.5,
        "eval_interval": 1024,
        "save_model": 1,
    },
}


def _ensure_mapping(name: str, value: dict[str, dict[str, float | int | str]] | None) -> dict[str, dict[str, float | int | str]]:
    return value or {}


def list_available_presets() -> dict[str, list[str]]:
    return {
        "task_presets": sorted(TASK_PRESETS.keys()),
        "td3_runtime_presets": sorted(TD3_RUNTIME_PRESETS.keys()),
        "ppo_runtime_presets": sorted(PPO_RUNTIME_PRESETS.keys()),
    }


def format_available_presets() -> str:
    available = list_available_presets()
    lines: list[str] = []
    for key in ("task_presets", "td3_runtime_presets", "ppo_runtime_presets"):
        lines.append(f"{key}:")
        for name in available[key]:
            lines.append(f"  - {name}")
    return "\n".join(lines)


def resolve_task_preset(name: str) -> dict[str, float | int | str]:
    if not name:
        return {}
    if name not in TASK_PRESETS:
        raise KeyError(f"unknown task preset: {name}")
    return dict(TASK_PRESETS[name])


def resolve_runtime_preset(name: str, *, algo: str) -> dict[str, float | int | str]:
    if not name:
        return {}
    runtime_map = TD3_RUNTIME_PRESETS if str(algo).lower() == "td3" else PPO_RUNTIME_PRESETS
    if name not in runtime_map:
        raise KeyError(f"unknown {algo} runtime preset: {name}")
    return dict(runtime_map[name])


def merged_preset_defaults(
    *,
    task_preset: str = "",
    runtime_preset: str = "",
    algo: str,
) -> dict[str, float | int | str]:
    defaults: dict[str, float | int | str] = {}
    defaults.update(resolve_task_preset(task_preset))
    defaults.update(resolve_runtime_preset(runtime_preset, algo=algo))
    return defaults
