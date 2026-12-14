#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import sys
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

from auv_depth_rl.envs import DepthEnvConfig, DepthSingleEnv, stern_from_action  # noqa: E402
from auv_depth_rl.artifacts import ensure_dir  # noqa: E402
from auv_depth_rl.artifacts import load_td3_actor  # noqa: E402
from auv_depth_rl.artifacts import parse_float_csv  # noqa: E402
from auv_depth_rl.artifacts import resolve_model_prefix  # noqa: E402
from auv_depth_rl.artifacts import row_with_state  # noqa: E402
from auv_depth_rl.artifacts import summarize_episode_rows  # noqa: E402
from auv_depth_rl.artifacts import write_csv  # noqa: E402
from auv_depth_rl.artifacts import write_json  # noqa: E402


STATE_KEYS = (
    "x",
    "y",
    "depth",
    "roll",
    "pitch",
    "yaw",
    "u",
    "v",
    "w",
    "p",
    "q",
    "r",
)


def tensor_to_numpy(value) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
    return np.asarray(value, dtype=np.float32)


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a minimal headless DepthSingleEnv rollout and save trajectory artifacts."
    )
    parser.add_argument("--mode", choices=("manual", "policy"), default="manual")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--fixed_aim_depth", type=float, default=8.0)
    parser.add_argument("--prop", type=float, default=2.4)
    parser.add_argument("--action_mode", choices=("stern_direct", "stern_rate"), default="stern_direct")
    parser.add_argument("--action_ema_alpha", type=float, default=1.0)
    parser.add_argument("--stern_rate_limit_deg_s", type=float, default=10.0)
    parser.add_argument("--reference_depth_rate_mps", type=float, default=0.0)
    parser.add_argument("--residual_pd_switch_band", type=float, default=0.0)
    parser.add_argument("--residual_pd_depth_gain", type=float, default=1.6)
    parser.add_argument("--residual_pd_pitch_gain", type=float, default=4.0)
    parser.add_argument("--residual_pd_q_gain", type=float, default=1.0)
    parser.add_argument("--residual_pd_w_gain", type=float, default=0.0)
    parser.add_argument("--random_rudder", type=int, default=0)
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
    parser.add_argument("--manual_actions", default="0.5,-0.5,1.0,-1.0")
    parser.add_argument("--model_prefix", default="")
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    parser.add_argument("--max_steps", type=int, default=200)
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
    parser.add_argument("--reward_hold_base", type=float, default=0.0)
    parser.add_argument("--reward_hold_growth", type=float, default=0.0)
    parser.add_argument("--reward_hold_max_steps", type=int, default=40)
    parser.add_argument("--reward_hold_milestone1_steps", type=int, default=0)
    parser.add_argument("--reward_hold_milestone1_bonus", type=float, default=0.0)
    parser.add_argument("--reward_hold_milestone2_steps", type=int, default=0)
    parser.add_argument("--reward_hold_milestone2_bonus", type=float, default=0.0)
    parser.add_argument("--reward_hold_milestone3_steps", type=int, default=0)
    parser.add_argument("--reward_hold_milestone3_bonus", type=float, default=0.0)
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
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args(argv)


def build_env_config(args: argparse.Namespace) -> DepthEnvConfig:
    return DepthEnvConfig(
        prop=float(args.prop),
        action_mode=str(args.action_mode),
        action_ema_alpha=float(args.action_ema_alpha),
        stern_rate_limit_deg_s=float(args.stern_rate_limit_deg_s),
        reference_depth_rate_mps=float(args.reference_depth_rate_mps),
        fixed_target_depth=float(args.fixed_aim_depth),
        max_steps=int(args.max_steps),
        random_rudder=bool(args.random_rudder),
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


def env_state(env: DepthSingleEnv) -> dict[str, float]:
    state = env.state.detach().cpu().numpy().reshape(-1)
    return {
        key: float(state[index])
        for index, key in enumerate(STATE_KEYS)
    }


def run_episode(
    env: DepthSingleEnv,
    *,
    label: str,
    steps: int,
    action_fn,
) -> list[dict[str, float | int | str]]:
    state = tensor_to_numpy(env.reset(target_depth=env.config.fixed_target_depth))
    rows: list[dict[str, float | int | str]] = [
        row_with_state(
            episode=label,
            step=0,
            source="headless",
            action=0.0,
            aim_depth=float(env.aim_depth),
            prop=float(env.config.prop),
            rudder=0.0,
            stern=0.0,
            reward=0.0,
            state=env_state(env),
        )
    ]
    rows[0]["terminal_code"] = 0
    rows[0]["end_reason"] = ""
    rows[0]["reference_depth"] = float(env.reference_depth.item())
    rows[0]["reference_gap"] = float(abs(env.aim_depth - float(env.reference_depth.item())))
    rows[0]["reference_reached"] = bool(rows[0]["reference_gap"] <= float(env.config.success_depth_threshold))

    for step_idx in range(1, steps + 1):
        action = float(np.clip(action_fn(state, step_idx - 1), -1.0, 1.0))
        pre_step_depth = float(env.depth)
        next_state, reward, done, info = env.step(action)
        state = tensor_to_numpy(next_state)
        stern = float(info.get("stern", 0.0))
        rows.append(
            row_with_state(
                episode=label,
                step=step_idx,
                source="headless",
                action=action,
                aim_depth=float(env.aim_depth),
                prop=float(env.config.prop),
                rudder=0.0,
                stern=stern,
                reward=float(reward),
                state=env_state(env),
            )
        )
        rows[-1]["terminal_code"] = int(info.get("terminal_code", 0))
        rows[-1]["reference_depth"] = float(info.get("reference_depth", env.reference_depth))
        rows[-1]["reference_gap"] = float(info.get("reference_gap", abs(env.aim_depth - float(env.reference_depth.item()))))
        rows[-1]["reference_reached"] = bool(info.get("reference_reached", rows[-1]["reference_gap"] <= float(env.config.success_depth_threshold)))
        rows[-1]["end_reason"] = ""
        if done:
            for flag in ("invalid_state", "unsafe_depth", "success_hold", "timeout"):
                if info.get(flag):
                    rows[-1]["end_reason"] = flag
                    break
            break

    if not rows[-1]["end_reason"]:
        rows[-1]["end_reason"] = "rollout_limit"

    return rows


def save_rollout_plot(
    output_dir: Path,
    rows: list[dict[str, float | int | str]],
    summary: dict[str, object],
    success_depth_threshold: float,
) -> Path | None:
    if plt is None or not rows:
        return None

    steps = np.asarray([int(row["step"]) for row in rows], dtype=np.int32)
    depth = np.asarray([float(row["depth"]) for row in rows], dtype=np.float32)
    pitch_deg = np.asarray([float(row["pitch_deg"]) for row in rows], dtype=np.float32)
    q_deg_s = np.asarray([float(row["q_deg_s"]) for row in rows], dtype=np.float32)
    stern_deg = np.asarray([float(row["stern_deg"]) for row in rows], dtype=np.float32)
    action = np.asarray([float(row["action"]) for row in rows], dtype=np.float32)
    reward = np.asarray([float(row["reward"]) for row in rows], dtype=np.float32)
    w = np.asarray([float(row["w"]) for row in rows], dtype=np.float32)
    depth_rate = np.diff(depth, prepend=depth[0])

    target_depth = float(rows[0]["aim_depth"])
    lower_band = target_depth - success_depth_threshold
    upper_band = target_depth + success_depth_threshold

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), dpi=140)

    ax = axes[0, 0]
    ax.plot(steps, depth, label="depth (m)", linewidth=2.0)
    ax.axhline(target_depth, color="tab:red", linestyle="--", linewidth=1.5, label="target")
    ax.axhspan(lower_band, upper_band, color="tab:green", alpha=0.12, label="success band")
    ax.set_title("Depth Tracking")
    ax.set_xlabel("Step")
    ax.set_ylabel("Depth (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[0, 1]
    ax.plot(steps, pitch_deg, label="pitch (deg)", linewidth=1.8)
    ax.plot(steps, q_deg_s, label="q (deg/s)", linewidth=1.3)
    ax.set_title("Attitude Response")
    ax.set_xlabel("Step")
    ax.set_ylabel("Degrees / deg/s")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1, 0]
    ax.plot(steps, action, label="action", linewidth=1.3)
    ax.plot(steps, stern_deg, label="stern (deg)", linewidth=1.8)
    ax.set_title("Control Command")
    ax.set_xlabel("Step")
    ax.set_ylabel("Normalized / deg")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1, 1]
    ax.plot(steps, stern_deg, color="tab:orange", label="stern (deg)", linewidth=1.6)
    ax.plot(steps, depth_rate, color="tab:blue", label="Δdepth / step", linewidth=1.4)
    ax.plot(steps, w, color="tab:purple", label="w (m/s)", linewidth=1.1)
    ax.set_title("Control Effectiveness")
    ax.set_xlabel("Step")
    ax.set_ylabel("Response")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    episode_summaries = summary.get("episodes", {})
    if isinstance(episode_summaries, dict) and episode_summaries:
        first_key = next(iter(episode_summaries))
        ep = episode_summaries[first_key]
        if isinstance(ep, dict):
            final_depth = ep.get("final_depth")
            avg_reward = ep.get("avg_reward")
            title_bits = []
            if final_depth is not None:
                title_bits.append(f"final_depth={float(final_depth):.3f}m")
            if avg_reward is not None:
                title_bits.append(f"avg_reward={float(avg_reward):.3f}")
            if title_bits:
                fig.suptitle(" | ".join(title_bits), fontsize=12)

    fig.tight_layout()
    plot_path = output_dir / "rollout_analysis.png"
    fig.savefig(plot_path, bbox_inches="tight")
    plt.close(fig)
    return plot_path


def main() -> None:
    args = parse_args()
    run(args, build_env_config(args))


def run(args: argparse.Namespace, config: DepthEnvConfig) -> None:
    output_dir = ensure_dir(args.output_dir)
    env = DepthSingleEnv(config=config, device=args.device)

    grouped_rows: dict[str, list[dict[str, float | int | str]]] = {}
    summary: dict[str, object] = {
        "mode": args.mode,
        "device": args.device,
        "fixed_aim_depth": config.fixed_target_depth,
        "reference_depth_rate_mps": float(config.reference_depth_rate_mps),
        "steps_requested": int(args.steps),
        "episodes": {},
    }

    if args.mode == "manual":
        manual_actions = parse_float_csv(args.manual_actions)
        if not manual_actions:
            raise ValueError("manual mode requires at least one action in --manual_actions")

        for manual_action in manual_actions:
            label = "action_{:.2f}".format(manual_action)
            rows = run_episode(
                env,
                label=label,
                steps=args.steps,
                action_fn=lambda _state, _idx, command=manual_action: command,
            )
            grouped_rows[label] = rows
            summary["episodes"][label] = summarize_episode_rows(rows)
    else:
        model_prefix = resolve_model_prefix(args.model_prefix)
        select_action = load_td3_actor(model_prefix=model_prefix, device=args.device)
        residual_band = max(float(args.residual_pd_switch_band), 0.0)

        def wrapped_action_fn(state: np.ndarray, _idx: int) -> float:
            policy_action = float(select_action(state))
            if residual_band <= 0.0:
                return policy_action
            depth_error = float(state[0]) * float(config.depth_limit)
            abs_depth_error = abs(depth_error)
            if abs_depth_error >= residual_band:
                return policy_action
            mix = abs_depth_error / residual_band
            pitch_deg = float(state[1]) * float(config.pitch_limit_deg)
            w_value = float(state[4]) * float(config.w_limit)
            q_rad_s = float(state[6]) * float(config.q_limit)
            pd_action = (
                float(args.residual_pd_depth_gain) * depth_error
                + float(args.residual_pd_pitch_gain) * pitch_deg
                + float(args.residual_pd_q_gain) * q_rad_s
                + float(args.residual_pd_w_gain) * w_value
            )
            pd_action = float(np.clip(pd_action, -1.0, 1.0))
            return float(mix * policy_action + (1.0 - mix) * pd_action)

        label = "policy_eval"
        rows = run_episode(
            env,
            label=label,
            steps=args.steps,
            action_fn=wrapped_action_fn,
        )
        grouped_rows[label] = rows
        summary["model_prefix"] = model_prefix
        summary["episodes"][label] = summarize_episode_rows(rows)

    for label, rows in grouped_rows.items():
        summary["episodes"][label]["end_reason"] = rows[-1]["end_reason"]

    trajectory_rows = [row for rows in grouped_rows.values() for row in rows]
    trajectory_path = output_dir / "trajectory.csv"
    summary_path = output_dir / "summary.json"

    write_csv(trajectory_path, trajectory_rows)
    write_json(summary_path, summary)
    plot_path = save_rollout_plot(
        output_dir=output_dir,
        rows=trajectory_rows,
        summary=summary,
        success_depth_threshold=float(config.success_depth_threshold),
    )

    print("Rollout mode:", args.mode)
    print("Output dir:", output_dir)
    if summary.get("model_prefix"):
        print("Model prefix:", summary["model_prefix"])
    if plot_path is not None:
        print("Rollout plot:", plot_path)
    for label, episode_summary in summary["episodes"].items():
        print(label, episode_summary)


if __name__ == "__main__":
    main()
