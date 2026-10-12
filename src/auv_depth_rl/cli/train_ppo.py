#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]

try:
    import gymnasium as gym
    from gymnasium import spaces
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
    from stable_baselines3.common.vec_env import VecEnv
except Exception as exc:  # pragma: no cover
    raise RuntimeError(
        "train_ppo.py requires gymnasium and stable-baselines3. "
        "Install requirements-headless.txt into the active environment first."
    ) from exc

from auv_depth_rl.envs import DepthSingleEnv, DepthVectorEnv, stern_from_action  # noqa: E402
from auv_depth_rl.presets import format_available_presets, merged_preset_defaults  # noqa: E402
from auv_depth_rl.artifacts import summarize_episode_rows, write_csv, write_json  # noqa: E402
from auv_depth_rl.cli.train_td3 import build_env_config  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    preset_parser = argparse.ArgumentParser(add_help=False)
    preset_parser.add_argument("--task_preset", default="")
    preset_parser.add_argument("--runtime_preset", default="")
    preset_parser.add_argument("--list_presets", action="store_true")
    preset_args, _ = preset_parser.parse_known_args(argv)
    preset_defaults = merged_preset_defaults(
        task_preset=str(preset_args.task_preset),
        runtime_preset=str(preset_args.runtime_preset),
        algo="ppo",
    )

    parser = argparse.ArgumentParser()
    parser.add_argument("--task_preset", default=str(preset_args.task_preset))
    parser.add_argument("--runtime_preset", default=str(preset_args.runtime_preset))
    parser.add_argument("--list_presets", action="store_true")

    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--num_envs", type=int, default=32)
    parser.add_argument("--total_steps", type=int, default=262144)
    parser.add_argument("--n_steps", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--n_epochs", type=int, default=10)
    parser.add_argument("--learning_rate", type=float, default=3.0e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_range", type=float, default=0.2)
    parser.add_argument("--ent_coef", type=float, default=0.0)
    parser.add_argument("--vf_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--output_dir", default=str(PROJECT_ROOT / "runs" / "depth_ppo"))
    parser.add_argument("--load_model", default="")
    parser.add_argument("--save_model", action="store_true")
    parser.add_argument("--eval_interval", type=int, default=8192)
    parser.add_argument("--eval_rollout_steps", type=int, default=240)

    parser.add_argument("--fixed_aim_depth", type=float, default=8.0)
    parser.add_argument("--min_target_depth", type=float, default=2.0)
    parser.add_argument("--max_target_depth", type=float, default=20.0)
    parser.add_argument("--random_rudder", type=int, default=0)
    parser.add_argument("--prop", type=float, default=2.4)
    parser.add_argument("--action_mode", choices=("stern_direct", "stern_rate"), default="stern_direct")
    parser.add_argument("--action_ema_alpha", type=float, default=1.0)
    parser.add_argument("--stern_rate_limit_deg_s", type=float, default=10.0)
    parser.add_argument("--reference_depth_rate_mps", type=float, default=0.0)
    parser.add_argument("--max_steps", type=int, default=320)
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


def _row_float(row: dict[str, Any], key: str, default: float = 0.0) -> float:
    value = row.get(key, default)
    if value in ("", None):
        return float(default)
    return float(value)


def _terminal_code(rows: list[dict[str, Any]]) -> int | None:
    step_rows = [row for row in rows if int(float(row.get("step", 0))) > 0]
    if not step_rows:
        return None
    value = step_rows[-1].get("terminal_code")
    if value in ("", None):
        return None
    return int(float(value))


def compute_control_metrics(
    rows: list[dict[str, Any]],
    *,
    config: Any,
    tail_window: int,
    rollout_steps_requested: int,
) -> dict[str, Any]:
    step_rows = [row for row in rows if int(float(row.get("step", 0))) > 0]
    if not step_rows:
        return {}

    target_depth = float(config.fixed_target_depth) if config.fixed_target_depth is not None else _row_float(rows[0], "aim_depth")
    depth = np.asarray([_row_float(row, "depth") for row in step_rows], dtype=np.float64)
    pitch_deg = np.asarray([_row_float(row, "pitch_deg") for row in step_rows], dtype=np.float64)
    q_deg_s = np.asarray([_row_float(row, "q_deg_s") for row in step_rows], dtype=np.float64)
    stern_deg = np.asarray([_row_float(row, "stern_deg") for row in step_rows], dtype=np.float64)
    actions = np.asarray([_row_float(row, "action") for row in step_rows], dtype=np.float64)
    depth_errors = np.abs(depth - target_depth)

    initial_depth = _row_float(rows[0], "depth", float(depth[0]))
    previous_depth = np.concatenate(([initial_depth], depth[:-1]))
    depth_rate = (depth - previous_depth) / max(float(config.dt), 1e-6)

    success_depth_threshold = float(config.success_depth_threshold)
    band_min = target_depth - success_depth_threshold
    band_max = target_depth + success_depth_threshold
    in_band = (depth >= band_min) & (depth <= band_max)
    success_mask = (
        in_band
        & (np.abs(pitch_deg) <= float(config.success_pitch_limit_deg))
        & (np.abs(depth_rate) <= float(config.success_depth_rate_threshold))
        & (np.abs(q_deg_s) <= float(config.success_q_limit_deg_s))
        & (np.abs(stern_deg) <= float(config.success_stern_limit_deg))
    )

    effective_tail_window = max(min(int(tail_window), len(step_rows)), 1)
    tail_slice = slice(len(step_rows) - effective_tail_window, len(step_rows))
    tail_success_mask = success_mask[tail_slice]
    first_hit_indices = np.nonzero(depth >= target_depth)[0]
    terminal_code = _terminal_code(step_rows)
    if terminal_code and terminal_code > 0:
        rollout_end_reason = "environment_terminal"
    elif len(step_rows) >= int(rollout_steps_requested):
        rollout_end_reason = "truncated_by_rollout_budget"
    else:
        rollout_end_reason = "stopped_before_budget_without_terminal_code"

    return {
        "steps": int(len(step_rows)),
        "final_depth": float(depth[-1]),
        "min_depth": float(depth.min()),
        "max_depth": float(depth.max()),
        "peak_overshoot": float(max(float(depth.max() - target_depth), 0.0)),
        "tail_window": int(effective_tail_window),
        "tail_mean_abs_depth_error": float(np.mean(depth_errors[tail_slice])),
        "tail_mean_abs_depth_rate": float(np.mean(np.abs(depth_rate[tail_slice]))),
        "tail_mean_abs_pitch_deg": float(np.mean(np.abs(pitch_deg[tail_slice]))),
        "tail_mean_abs_q_deg_s": float(np.mean(np.abs(q_deg_s[tail_slice]))),
        "tail_mean_abs_stern_deg": float(np.mean(np.abs(stern_deg[tail_slice]))),
        "tail_success_constraint_steps": int(tail_success_mask.sum()),
        "tail_success_constraint_ratio": float(tail_success_mask.sum() / max(effective_tail_window, 1)),
        "tail_hold_pass": bool(tail_success_mask.size > 0 and bool(np.all(tail_success_mask))),
        "first_hit_step": int(first_hit_indices[0] + 1) if first_hit_indices.size else -1,
        "first_success_like_step": int(np.nonzero(success_mask)[0][0] + 1) if np.any(success_mask) else -1,
        "final_depth_in_band": bool(band_min <= float(depth[-1]) <= band_max),
        "action_mean": float(actions.mean()) if actions.size else 0.0,
        "action_std": float(actions.std()) if actions.size else 0.0,
        "action_min": float(actions.min()) if actions.size else 0.0,
        "action_max": float(actions.max()) if actions.size else 0.0,
        "terminal_code": terminal_code,
        "rollout_end_reason": rollout_end_reason,
    }


def score_control_metrics(metrics: dict[str, Any]) -> float:
    if not metrics:
        return float("-inf")
    terminal_code = int(metrics.get("terminal_code") or 0)
    score = 0.0
    if terminal_code == 1:
        score += 100_000.0
    elif terminal_code > 1:
        score -= 100_000.0
    if bool(metrics.get("tail_hold_pass", False)):
        score += 1_000_000.0
    score -= 10_000.0 * float(metrics.get("peak_overshoot") or 0.0)
    score -= 1_000.0 * float(metrics.get("tail_mean_abs_depth_error") or 0.0)
    score -= 500.0 * float(metrics.get("tail_mean_abs_depth_rate") or 0.0)
    score -= 20.0 * float(metrics.get("tail_mean_abs_pitch_deg") or 0.0)
    score -= 20.0 * float(metrics.get("tail_mean_abs_q_deg_s") or 0.0)
    score -= 50.0 * float(metrics.get("tail_mean_abs_stern_deg") or 0.0)
    return float(score)


class SB3DepthVecEnv(VecEnv):
    def __init__(self, num_envs: int, *, device: str, config: Any) -> None:
        self.inner = DepthVectorEnv(num_envs=num_envs, config=config, device=device)
        self.render_mode = None
        observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.inner.observation_dim,),
            dtype=np.float32,
        )
        action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.inner.action_dim,),
            dtype=np.float32,
        )
        super().__init__(num_envs=self.inner.num_envs, observation_space=observation_space, action_space=action_space)
        self._pending_actions: np.ndarray | None = None
        self.reset_infos = [{} for _ in range(self.num_envs)]

    def _obs_to_numpy(self, obs: torch.Tensor) -> np.ndarray:
        return obs.detach().cpu().numpy().astype(np.float32, copy=False)

    def _info_from_tensor_dict(self, info_tensors: dict[str, torch.Tensor], index: int) -> dict[str, Any]:
        info: dict[str, Any] = {}
        for key, value in info_tensors.items():
            scalar = value[index]
            if scalar.dtype == torch.bool:
                info[key] = bool(scalar.item())
            else:
                info[key] = float(scalar.item())
        return info

    def reset(self) -> np.ndarray:
        obs = self.inner.reset()
        self.reset_infos = [{} for _ in range(self.num_envs)]
        return self._obs_to_numpy(obs)

    def step_async(self, actions: np.ndarray) -> None:
        self._pending_actions = np.asarray(actions, dtype=np.float32)

    def step_wait(self):
        if self._pending_actions is None:
            raise RuntimeError("step_async() must be called before step_wait()")
        obs, reward, done, info_tensors = self.inner.step(self._pending_actions)
        obs_np = self._obs_to_numpy(obs)
        reward_np = reward.detach().cpu().numpy().astype(np.float32, copy=False)
        done_np = done.detach().cpu().numpy().astype(bool, copy=False)
        infos = [self._info_from_tensor_dict(info_tensors, index) for index in range(self.num_envs)]
        if done_np.any():
            terminal_obs = obs_np.copy()
            reset_mask = torch.as_tensor(done_np, device=self.inner.device, dtype=torch.bool)
            reset_obs = self.inner.reset(mask=reset_mask)
            reset_obs_np = self._obs_to_numpy(reset_obs)
            for index, is_done in enumerate(done_np):
                if not is_done:
                    continue
                infos[index]["terminal_observation"] = terminal_obs[index].copy()
                obs_np[index] = reset_obs_np[index]
        self._pending_actions = None
        return obs_np, reward_np, done_np, infos

    def close(self) -> None:
        self._pending_actions = None

    def get_attr(self, attr_name: str, indices=None):
        indices = self._get_indices(indices)
        value = getattr(self.inner, attr_name)
        return [value for _ in indices]

    def set_attr(self, attr_name: str, value: Any, indices=None) -> None:
        _ = self._get_indices(indices)
        setattr(self.inner, attr_name, value)

    def env_method(self, method_name: str, *method_args, indices=None, **method_kwargs):
        indices = self._get_indices(indices)
        method = getattr(self.inner, method_name)
        result = method(*method_args, **method_kwargs)
        return [result for _ in indices]

    def env_is_wrapped(self, wrapper_class, indices=None):
        indices = self._get_indices(indices)
        return [False for _ in indices]


class ControlMetricCheckpointCallback(BaseCallback):
    def __init__(
        self,
        *,
        config: Any,
        device: str,
        output_dir: Path,
        eval_freq: int,
        rollout_steps: int,
        tail_window: int,
    ) -> None:
        super().__init__(verbose=0)
        self.config = config
        self.device = device
        self.output_dir = output_dir
        self.eval_freq = max(int(eval_freq), 1)
        self.rollout_steps = max(int(rollout_steps), 1)
        self.tail_window = max(int(tail_window), 1)
        self.best_score = float("-inf")
        self.best_metrics: dict[str, Any] = {}
        self.best_model_path = self.output_dir / "metric_best_model"
        self.best_summary_path = self.output_dir / "metric_best_summary.json"
        self._last_eval_step = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self._last_eval_step < self.eval_freq:
            return True
        self._last_eval_step = int(self.num_timesteps)
        rollout = rollout_sb3_policy(
            model=self.model,
            config=self.config,
            device=self.device,
            output_dir=self.output_dir / "metric_eval" / f"step_{self.num_timesteps}",
            max_steps=self.rollout_steps,
            label=f"metric_eval_step_{self.num_timesteps}",
        )
        metrics = dict(rollout.get("control_metrics", {}))
        metrics["global_steps"] = int(self.num_timesteps)
        metrics["control_score"] = score_control_metrics(metrics)
        if float(metrics["control_score"]) > self.best_score:
            self.best_score = float(metrics["control_score"])
            self.best_metrics = metrics
            self.model.save(str(self.best_model_path))
            write_json(
                self.best_summary_path,
                {
                    "best_model_path": str(self.best_model_path) + ".zip",
                    "control_metrics": self.best_metrics,
                    "rollout_summary_path": str(rollout["summary_path"]),
                    "rollout_trajectory_path": str(rollout["trajectory_path"]),
                },
            )
        return True


def rollout_sb3_policy(
    *,
    model: PPO,
    config: Any,
    device: str,
    output_dir: Path,
    max_steps: int,
    label: str = "policy_eval",
) -> dict[str, Any]:
    env = DepthSingleEnv(config=config, device=device)
    obs = env.reset(target_depth=float(config.fixed_target_depth) if config.fixed_target_depth is not None else None)
    rows: list[dict[str, Any]] = []
    initial_state = env.state.detach().cpu().numpy()
    rows.append(
        {
            "episode": label,
            "step": 0,
            "source": "sb3_policy",
            "action": 0.0,
            "reward": 0.0,
            "aim_depth": env.aim_depth,
            "stern_deg": 0.0,
            "depth": float(initial_state[2]),
            "pitch_deg": float(initial_state[4] * 180.0 / np.pi),
            "q_deg_s": float(initial_state[10] * 180.0 / np.pi),
            "terminal_code": 0,
        }
    )
    done = False
    step = 0
    while not done and step < max_steps:
        action, _ = model.predict(np.asarray(obs.detach().cpu().numpy(), dtype=np.float32), deterministic=True)
        action_value = float(np.asarray(action).reshape(-1)[0])
        next_obs, reward, done, info = env.step(np.asarray([action_value], dtype=np.float32))
        state = env.state.detach().cpu().numpy()
        stern = float(info.get("stern", 0.0))
        step += 1
        rows.append(
            {
                "episode": label,
                "step": step,
                "source": "sb3_policy",
                "action": action_value,
                "reward": float(reward),
                "aim_depth": env.aim_depth,
                "stern_deg": float(stern * 180.0 / np.pi),
                "depth": float(state[2]),
                "pitch_deg": float(state[4] * 180.0 / np.pi),
                "q_deg_s": float(state[10] * 180.0 / np.pi),
                "terminal_code": int(info.get("terminal_code", 0)),
            }
        )
        obs = next_obs

    output_dir.mkdir(parents=True, exist_ok=True)
    trajectory_path = output_dir / "trajectory.csv"
    summary_path = output_dir / "summary.json"
    write_csv(trajectory_path, rows)
    episode_summary = summarize_episode_rows(rows)
    control_metrics = compute_control_metrics(
        rows,
        config=config,
        tail_window=min(80, max_steps),
        rollout_steps_requested=max_steps,
    )
    summary = {
        "device": device,
        "fixed_aim_depth": float(config.fixed_target_depth) if config.fixed_target_depth is not None else None,
        "mode": "policy",
        "steps_requested": max_steps,
        "control_metrics": control_metrics,
        "episodes": {
            label: episode_summary,
        },
    }
    write_json(summary_path, summary)
    return {
        "trajectory_path": str(trajectory_path),
        "summary_path": str(summary_path),
        "summary": summary,
        "control_metrics": control_metrics,
    }


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(int(args.seed))

    config = build_env_config(args)
    rollout_steps = max(int(args.eval_rollout_steps), 1)
    eval_interval = max(int(args.eval_interval), 0)
    if int(args.batch_size) > int(args.n_steps) * int(args.num_envs):
        raise ValueError("PPO batch_size must be <= n_steps * num_envs")

    vec_env = SB3DepthVecEnv(num_envs=int(args.num_envs), device=str(args.device), config=config)
    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=float(args.learning_rate),
        n_steps=int(args.n_steps),
        batch_size=int(args.batch_size),
        n_epochs=int(args.n_epochs),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_range=float(args.clip_range),
        ent_coef=float(args.ent_coef),
        vf_coef=float(args.vf_coef),
        max_grad_norm=float(args.max_grad_norm),
        device=str(args.device),
        seed=int(args.seed),
        verbose=1,
        policy_kwargs={"net_arch": dict(pi=[256, 256], vf=[256, 256])},
    )
    if str(args.load_model).strip():
        model = PPO.load(str(Path(args.load_model).resolve()), env=vec_env, device=str(args.device))

    callbacks = []
    eval_callback = None
    if eval_interval > 0:
        eval_env = SB3DepthVecEnv(num_envs=1, device=str(args.device), config=config)
        eval_callback = EvalCallback(
            eval_env=eval_env,
            best_model_save_path=str(output_dir / "best_model"),
            log_path=str(output_dir / "eval_logs"),
            eval_freq=max(eval_interval // max(int(args.num_envs), 1), 1),
            deterministic=True,
            render=False,
            n_eval_episodes=1,
        )
        callbacks.append(eval_callback)
        callbacks.append(
            ControlMetricCheckpointCallback(
                config=config,
                device=str(args.device),
                output_dir=output_dir,
                eval_freq=max(eval_interval // max(int(args.num_envs), 1), 1),
                rollout_steps=rollout_steps,
                tail_window=min(80, rollout_steps),
            )
        )
    callback = CallbackList(callbacks) if callbacks else None

    start_time = time.perf_counter()
    model.learn(total_timesteps=int(args.total_steps), callback=callback, progress_bar=False)
    elapsed = max(time.perf_counter() - start_time, 1e-6)

    final_model_prefix = output_dir / "ppo_depth_final"
    if bool(args.save_model):
        model.save(str(final_model_prefix))

    final_rollout = rollout_sb3_policy(
        model=model,
        config=config,
        device=str(args.device),
        output_dir=output_dir / "policy_rollout_final",
        max_steps=rollout_steps,
        label="policy_eval",
    )

    best_model_path = output_dir / "best_model" / "best_model.zip"
    best_rollout: dict[str, Any] = {}
    if best_model_path.exists():
        best_model = PPO.load(str(best_model_path), device=str(args.device))
        best_rollout = rollout_sb3_policy(
            model=best_model,
            config=config,
            device=str(args.device),
            output_dir=output_dir / "policy_rollout_best",
            max_steps=rollout_steps,
            label="policy_eval",
        )

    summary = {
        "device": str(args.device),
        "num_envs": int(args.num_envs),
        "total_steps": int(args.total_steps),
        "steps_per_second": float(args.total_steps) / elapsed,
        "output_dir": str(output_dir),
        "final_model_path": str(final_model_prefix) if bool(args.save_model) else "",
        "best_model_path": str(best_model_path) if best_model_path.exists() else "",
        "metric_best_model_path": str(output_dir / "metric_best_model.zip") if (output_dir / "metric_best_model.zip").exists() else "",
        "metric_best_summary_path": str(output_dir / "metric_best_summary.json") if (output_dir / "metric_best_summary.json").exists() else "",
        "final_rollout_summary_path": str(final_rollout["summary_path"]),
        "best_rollout_summary_path": str(best_rollout.get("summary_path", "")),
    }
    artifact_manifest = {
        "args": vars(args),
        "env_config": asdict(config),
        "summary": summary,
        "artifacts": {
            "train_summary_json": str(output_dir / "train_summary.json"),
            "final_model_path": str(final_model_prefix) if bool(args.save_model) else "",
            "best_model_path": str(best_model_path) if best_model_path.exists() else "",
            "metric_best_model_path": str(output_dir / "metric_best_model.zip") if (output_dir / "metric_best_model.zip").exists() else "",
            "metric_best_summary_path": str(output_dir / "metric_best_summary.json") if (output_dir / "metric_best_summary.json").exists() else "",
            "final_rollout_summary_path": str(final_rollout["summary_path"]),
            "final_rollout_trajectory_path": str(final_rollout["trajectory_path"]),
            "best_rollout_summary_path": str(best_rollout.get("summary_path", "")),
            "best_rollout_trajectory_path": str(best_rollout.get("trajectory_path", "")),
            "eval_log_path": str(output_dir / "eval_logs") if eval_callback is not None else "",
        },
    }
    write_json(output_dir / "train_summary.json", artifact_manifest)
    print(summary)
    print("train_summary_json:", output_dir / "train_summary.json")


if __name__ == "__main__":
    main()
