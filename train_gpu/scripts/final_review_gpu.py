#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import os
import shutil
import sys
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np

try:
    import matplotlib

    matplotlib.use(os.environ.get("MPLBACKEND", "Agg"))
    import matplotlib.pyplot as plt  # noqa: E402
except Exception:  # pragma: no cover
    plt = None


THIS_DIR = Path(__file__).resolve().parent
TRAIN_GPU_ROOT = THIS_DIR.parent
PACKAGE_PARENT = TRAIN_GPU_ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from train_gpu.envs import DepthEnvConfig, DepthSingleEnv  # noqa: E402
from train_gpu.scripts import ensure_dir  # noqa: E402
from train_gpu.scripts import load_td3_actor  # noqa: E402
from train_gpu.scripts import read_csv_rows  # noqa: E402
from train_gpu.scripts import read_json  # noqa: E402
from train_gpu.scripts import row_with_state  # noqa: E402
from train_gpu.scripts import summarize_episode_rows  # noqa: E402
from train_gpu.scripts import write_csv  # noqa: E402
from train_gpu.scripts import write_json  # noqa: E402
from train_gpu.scripts.rollout_depth_gpu import save_rollout_plot  # noqa: E402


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate final review artifacts for a GPU depth-control training run.")
    parser.add_argument("--run_dir", required=True)
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--steps", type=int, default=240)
    parser.add_argument("--compare_runs", default="exp_gpu_cpu_aligned_r1,exp_gpu_stability_r1,test_pd_guided_r1,exp_pd_guided_gpu_hardrollback_r1")
    parser.add_argument("--cleanup_failed", type=int, default=0)
    parser.add_argument(
        "--cleanup_runs",
        default="_tmp_cpu_stability_port,_tmp_cpu_stability_port_v2,_tmp_eval_validation,smoke_gpu_hard_rollback,test_cpu_style_env1,test_cpu_style_env4,test_cpu_tiered_reward_r1,test_cpu_tiered_reward_tail60_r1,test_pd_guided_r1,test_pre_success_tail60_r1,test_unclipped_tail_brake_r1",
    )
    return parser.parse_args()


def resolve_device(raw_device: str) -> str:
    if raw_device != "auto":
        return raw_device
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"


def env_state(env: DepthSingleEnv) -> dict[str, float]:
    state = env.state.detach().cpu().numpy().reshape(-1)
    return {key: float(state[index]) for index, key in enumerate(STATE_KEYS)}


def build_env_config(env_config: dict[str, Any], *, max_steps: int, noearly: bool) -> DepthEnvConfig:
    config = DepthEnvConfig()
    valid_fields = {field.name for field in fields(DepthEnvConfig)}
    for key, value in env_config.items():
        if key in valid_fields:
            setattr(config, key, value)
    config.max_steps = int(max_steps)
    if noearly:
        config.success_hold_steps = max(10000, int(max_steps) + 1)
        config.failure_depth_margin = max(float(config.failure_depth_margin), 100.0)
        config.safety_depth_multiplier = max(float(config.safety_depth_multiplier), 100.0)
    return config


def run_policy_episode(
    env: DepthSingleEnv,
    *,
    model_prefix: str,
    label: str,
    steps: int,
    device: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    select_action = load_td3_actor(model_prefix=model_prefix, device=device)
    env.reset(target_depth=env.config.fixed_target_depth)
    rows: list[dict[str, Any]] = [
        row_with_state(
            episode=label,
            step=0,
            source="review",
            action=0.0,
            aim_depth=float(env.aim_depth),
            prop=float(env.config.prop),
            rudder=0.0,
            stern=0.0,
            reward=0.0,
            state=env_state(env),
        )
    ]
    obs = env.observation().detach().cpu().numpy().reshape(-1)
    for step_idx in range(1, steps + 1):
        action = float(np.clip(select_action(obs), -1.0, 1.0))
        next_obs, reward, done, _info = env.step(action)
        obs = next_obs.detach().cpu().numpy().reshape(-1)
        rows.append(
            row_with_state(
                episode=label,
                step=step_idx,
                source="review",
                action=action,
                aim_depth=float(env.aim_depth),
                prop=float(env.config.prop),
                rudder=0.0,
                stern=action * float(env.config.elevator_limit_rad),
                reward=float(reward),
                state=env_state(env),
            )
        )
        if done:
            break
    summary = summarize_episode_rows(rows)
    summary["label"] = label
    return rows, summary


def run_pd_episode(
    env: DepthSingleEnv,
    *,
    label: str,
    steps: int,
    k_depth: float,
    k_pitch: float,
    k_q: float,
    k_w: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    env.reset(target_depth=env.config.fixed_target_depth)
    rows: list[dict[str, Any]] = [
        row_with_state(
            episode=label,
            step=0,
            source="review_pd",
            action=0.0,
            aim_depth=float(env.aim_depth),
            prop=float(env.config.prop),
            rudder=0.0,
            stern=0.0,
            reward=0.0,
            state=env_state(env),
        )
    ]
    for step_idx in range(1, steps + 1):
        state_tensor = env.state.detach().cpu().numpy().reshape(-1)
        depth_value = float(state_tensor[2])
        pitch_value = float(state_tensor[4])
        w_value = float(state_tensor[8])
        q_value = float(state_tensor[10])
        depth_error = float(env.aim_depth) - depth_value
        action = (
            float(k_depth) * depth_error
            + float(k_pitch) * pitch_value
            + float(k_q) * q_value
            + float(k_w) * w_value
        )
        action = float(np.clip(action, -1.0, 1.0))
        _next_obs, reward, done, _info = env.step(action)
        rows.append(
            row_with_state(
                episode=label,
                step=step_idx,
                source="review_pd",
                action=action,
                aim_depth=float(env.aim_depth),
                prop=float(env.config.prop),
                rudder=0.0,
                stern=action * float(env.config.elevator_limit_rad),
                reward=float(reward),
                state=env_state(env),
            )
        )
        if done:
            break
    summary = summarize_episode_rows(rows)
    summary["label"] = label
    summary["gains"] = {
        "k_depth": float(k_depth),
        "k_pitch": float(k_pitch),
        "k_q": float(k_q),
        "k_w": float(k_w),
    }
    return rows, summary


def find_first(values: np.ndarray, predicate) -> int:
    indices = np.nonzero(predicate(values))[0]
    return int(indices[0]) if indices.size else -1


def compute_rollout_metrics(
    rows: list[dict[str, Any]],
    *,
    target_depth: float,
    success_depth_threshold: float,
    dt: float,
) -> dict[str, Any]:
    step_rows = [row for row in rows if int(row["step"]) > 0]
    if not step_rows:
        return {}

    depth = np.asarray([float(row["depth"]) for row in step_rows], dtype=np.float64)
    pitch_deg = np.asarray([float(row["pitch_deg"]) for row in step_rows], dtype=np.float64)
    q_deg_s = np.asarray([float(row["q_deg_s"]) for row in step_rows], dtype=np.float64)
    stern_deg = np.asarray([float(row["stern_deg"]) for row in step_rows], dtype=np.float64)
    rewards = np.asarray([float(row["reward"]) for row in step_rows], dtype=np.float64)
    error = depth - float(target_depth)
    abs_error = np.abs(error)
    in_band = abs_error <= float(success_depth_threshold)
    depth_rate = np.diff(depth, prepend=depth[0]) / max(float(dt), 1e-6)
    band_steps = int(in_band.sum())
    band_enter_step = find_first(in_band, lambda arr: arr)
    first_hit_step = find_first(depth, lambda arr: arr >= float(target_depth))
    settling_step = -1
    for index in range(len(in_band)):
        if bool(np.all(in_band[index:])):
            settling_step = index + 1
            break
    effort_l1 = float(np.sum(np.abs(stern_deg)) * dt)
    effort_tv = float(np.sum(np.abs(np.diff(stern_deg)))) if stern_deg.size > 1 else 0.0
    depth_gain = float(depth[-1] - depth[0])
    peak_overshoot = float(max(float(depth.max() - target_depth), 0.0))
    efficiency = float(depth_gain / max(effort_l1, 1e-6))
    control_effectiveness = float(np.mean(np.abs(depth_rate) / (np.abs(stern_deg) + 1e-6)))
    return {
        "steps": int(len(step_rows)),
        "target_depth": float(target_depth),
        "final_depth": float(depth[-1]),
        "max_depth": float(depth.max()),
        "min_depth": float(depth.min()),
        "peak_overshoot": peak_overshoot,
        "avg_abs_error": float(abs_error.mean()),
        "iae": float(np.sum(abs_error) * dt),
        "avg_reward": float(rewards.mean()),
        "first_hit_step": int(first_hit_step + 1) if first_hit_step >= 0 else -1,
        "band_enter_step": int(band_enter_step + 1) if band_enter_step >= 0 else -1,
        "band_steps": band_steps,
        "band_ratio": float(band_steps / max(len(step_rows), 1)),
        "settling_step": int(settling_step),
        "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))),
        "max_abs_q_deg_s": float(np.max(np.abs(q_deg_s))),
        "mean_abs_stern_deg": float(np.mean(np.abs(stern_deg))),
        "peak_abs_stern_deg": float(np.max(np.abs(stern_deg))),
        "stern_effort_l1_deg_s": effort_l1,
        "stern_total_variation_deg": effort_tv,
        "depth_gain_per_effort": efficiency,
        "control_effectiveness_abs_depth_rate_per_deg": control_effectiveness,
    }


def save_rollout_bundle(
    output_dir: Path,
    *,
    model_prefix: str,
    label: str,
    env_config: dict[str, Any],
    steps: int,
    device: str,
) -> dict[str, Any]:
    bundle_dir = ensure_dir(output_dir / label)
    config = build_env_config(env_config, max_steps=steps, noearly=True)
    env = DepthSingleEnv(config=config, device=device)
    rows, episode_summary = run_policy_episode(
        env,
        model_prefix=model_prefix,
        label=label,
        steps=steps,
        device=device,
    )
    trajectory_path = bundle_dir / "trajectory.csv"
    summary_path = bundle_dir / "summary.json"
    write_csv(trajectory_path, rows)
    summary_payload = {
        "label": label,
        "model_prefix": model_prefix,
        "env_config": asdict(config),
        "episode_summary": episode_summary,
    }
    plot_summary = {"episodes": {label: episode_summary}}
    plot_path = save_rollout_plot(
        output_dir=bundle_dir,
        rows=rows,
        summary=plot_summary,
        success_depth_threshold=float(config.success_depth_threshold),
    )
    metrics = compute_rollout_metrics(
        rows,
        target_depth=float(config.fixed_target_depth or 0.0),
        success_depth_threshold=float(config.success_depth_threshold),
        dt=float(config.dt),
    )
    summary_payload["metrics"] = metrics
    write_json(summary_path, summary_payload)
    return {
        "label": label,
        "dir": str(bundle_dir),
        "trajectory_csv": str(trajectory_path),
        "summary_json": str(summary_path),
        "plot_path": str(plot_path) if plot_path else "",
        "metrics": metrics,
        "rows": rows,
    }


def maybe_save_rollout_bundle(
    output_dir: Path,
    *,
    model_prefix: str,
    label: str,
    env_config: dict[str, Any],
    steps: int,
    device: str,
) -> dict[str, Any] | None:
    actor_path = Path(model_prefix + "_actor.pt")
    if not actor_path.is_file():
        return None
    return save_rollout_bundle(
        output_dir,
        model_prefix=model_prefix,
        label=label,
        env_config=env_config,
        steps=steps,
        device=device,
    )


def save_pd_bundle(
    output_dir: Path,
    *,
    label: str,
    env_config: dict[str, Any],
    steps: int,
    device: str,
    k_depth: float,
    k_pitch: float,
    k_q: float,
    k_w: float,
) -> dict[str, Any]:
    bundle_dir = ensure_dir(output_dir / label)
    config = build_env_config(env_config, max_steps=steps, noearly=True)
    env = DepthSingleEnv(config=config, device=device)
    rows, episode_summary = run_pd_episode(
        env,
        label=label,
        steps=steps,
        k_depth=k_depth,
        k_pitch=k_pitch,
        k_q=k_q,
        k_w=k_w,
    )
    trajectory_path = bundle_dir / "trajectory.csv"
    summary_path = bundle_dir / "summary.json"
    write_csv(trajectory_path, rows)
    summary_payload = {
        "label": label,
        "controller": "pd",
        "env_config": asdict(config),
        "episode_summary": episode_summary,
    }
    plot_summary = {"episodes": {label: episode_summary}}
    plot_path = save_rollout_plot(
        output_dir=bundle_dir,
        rows=rows,
        summary=plot_summary,
        success_depth_threshold=float(config.success_depth_threshold),
    )
    metrics = compute_rollout_metrics(
        rows,
        target_depth=float(config.fixed_target_depth or 0.0),
        success_depth_threshold=float(config.success_depth_threshold),
        dt=float(config.dt),
    )
    summary_payload["metrics"] = metrics
    write_json(summary_path, summary_payload)
    return {
        "label": label,
        "dir": str(bundle_dir),
        "trajectory_csv": str(trajectory_path),
        "summary_json": str(summary_path),
        "plot_path": str(plot_path) if plot_path else "",
        "metrics": metrics,
        "rows": rows,
    }


def float_array(rows: list[dict[str, str]], key: str) -> np.ndarray:
    values = []
    for row in rows:
        raw = row.get(key, "")
        if raw in ("", None):
            values.append(np.nan)
            continue
        if raw in ("True", "False"):
            values.append(1.0 if raw == "True" else 0.0)
            continue
        values.append(float(raw))
    return np.asarray(values, dtype=np.float64)


def plot_training_overview(
    eval_rows: list[dict[str, str]],
    *,
    target_depth: float,
    success_depth_threshold: float,
    output_path: Path,
) -> None:
    if plt is None or not eval_rows:
        return

    steps = float_array(eval_rows, "global_steps")
    final_depth = float_array(eval_rows, "final_depth")
    eval_score = float_array(eval_rows, "eval_score")
    lambda_bc = float_array(eval_rows, "lambda_bc")
    band_steps = float_array(eval_rows, "band_steps")
    avg_abs_err = float_array(eval_rows, "avg_abs_depth_error")
    rollback_count = float_array(eval_rows, "rollback_count")
    degrade = float_array(eval_rows, "hard_anchor_degrade_streak")
    lower = float(target_depth) - float(success_depth_threshold)
    upper = float(target_depth) + float(success_depth_threshold)

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), dpi=140)

    ax = axes[0, 0]
    ax.plot(steps, final_depth, color="tab:blue", linewidth=2.0, label="final_depth")
    ax.axhline(target_depth, color="tab:red", linestyle="--", linewidth=1.4, label="target")
    ax.axhspan(lower, upper, color="tab:green", alpha=0.12, label="success band")
    best_mask = np.isfinite(final_depth) & (final_depth >= lower) & (final_depth <= upper)
    ax.scatter(steps[best_mask], final_depth[best_mask], color="tab:green", s=22, zorder=4, label="in-band eval")
    rb_delta = np.diff(np.nan_to_num(rollback_count, nan=0.0), prepend=np.nan_to_num(rollback_count[:1], nan=0.0))
    rb_mask = rb_delta > 0.0
    ax.scatter(steps[rb_mask], final_depth[rb_mask], color="tab:orange", marker="x", s=50, zorder=5, label="rollback")
    ax.set_title("Convergence: Final Depth")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Depth (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[0, 1]
    ax.plot(steps, eval_score, color="tab:purple", linewidth=1.8, label="eval_score")
    ax.plot(steps, avg_abs_err, color="tab:gray", linewidth=1.5, label="avg_abs_depth_error")
    ax.set_title("Eval Quality")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Score / Error")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1, 0]
    ax.plot(steps, lambda_bc, color="tab:brown", linewidth=1.8, label="lambda_bc")
    ax.plot(steps, degrade, color="tab:orange", linewidth=1.3, label="anchor_degrade_streak")
    ax.set_title("BC Guidance and Anchor Guard")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Value")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1, 1]
    ax.plot(steps, band_steps, color="tab:green", linewidth=1.8, label="band_steps")
    ax.step(steps, rollback_count, where="post", color="tab:red", linewidth=1.4, label="rollback_count")
    ax.set_title("Hold Quality and Recovery")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Count")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_run_comparison(run_root: Path, run_names: list[str], output_path: Path) -> list[dict[str, Any]]:
    comparison: list[dict[str, Any]] = []
    if plt is None:
        return comparison

    fig, ax = plt.subplots(1, 1, figsize=(12, 6), dpi=140)
    for run_name in run_names:
        run_dir = run_root / run_name
        eval_path = run_dir / "eval_history.csv"
        if not eval_path.is_file():
            continue
        rows = read_csv_rows(eval_path)
        if not rows:
            continue
        steps = float_array(rows, "global_steps")
        final_depth = float_array(rows, "final_depth")
        ax.plot(steps, final_depth, linewidth=1.8, label=run_name)
        comparison.append(
            {
                "run": run_name,
                "eval_count": len(rows),
                "best_in_band": bool(np.any((final_depth >= 2.75) & (final_depth <= 3.25))),
                "last_final_depth": float(final_depth[-1]),
                "best_abs_error": float(np.nanmin(np.abs(final_depth - 3.0))),
            }
        )
    ax.axhline(3.0, color="tab:red", linestyle="--", linewidth=1.3, label="target")
    ax.axhspan(2.75, 3.25, color="tab:green", alpha=0.10, label="success band")
    ax.set_title("Run Comparison: Final Depth vs Global Steps")
    ax.set_xlabel("Global steps")
    ax.set_ylabel("Final depth (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)
    return comparison


def plot_rollout_compare(
    best_rows: list[dict[str, Any]],
    final_rows: list[dict[str, Any]],
    *,
    target_depth: float,
    success_depth_threshold: float,
    output_path: Path,
) -> None:
    if plt is None:
        return

    best_step_rows = [row for row in best_rows if int(row["step"]) > 0]
    final_step_rows = [row for row in final_rows if int(row["step"]) > 0]

    best_steps = np.asarray([int(row["step"]) for row in best_step_rows], dtype=np.int32)
    final_steps = np.asarray([int(row["step"]) for row in final_step_rows], dtype=np.int32)
    best_depth = np.asarray([float(row["depth"]) for row in best_step_rows], dtype=np.float64)
    final_depth = np.asarray([float(row["depth"]) for row in final_step_rows], dtype=np.float64)
    best_stern = np.asarray([float(row["stern_deg"]) for row in best_step_rows], dtype=np.float64)
    final_stern = np.asarray([float(row["stern_deg"]) for row in final_step_rows], dtype=np.float64)
    best_pitch = np.asarray([float(row["pitch_deg"]) for row in best_step_rows], dtype=np.float64)
    final_pitch = np.asarray([float(row["pitch_deg"]) for row in final_step_rows], dtype=np.float64)

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), dpi=140, sharex=False)

    ax = axes[0]
    ax.plot(best_steps, best_depth, linewidth=2.0, label="best_noearly depth")
    ax.plot(final_steps, final_depth, linewidth=1.8, label="final depth")
    ax.axhline(target_depth, color="tab:red", linestyle="--", linewidth=1.3, label="target")
    ax.axhspan(
        target_depth - success_depth_threshold,
        target_depth + success_depth_threshold,
        color="tab:green",
        alpha=0.12,
        label="success band",
    )
    ax.set_title("Final Effect: Best Checkpoint vs Final Checkpoint")
    ax.set_ylabel("Depth (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1]
    ax.plot(best_steps, best_stern, linewidth=1.8, label="best_noearly stern (deg)")
    ax.plot(final_steps, final_stern, linewidth=1.6, label="final stern (deg)")
    ax.plot(best_steps, best_pitch, linewidth=1.3, label="best_noearly pitch (deg)")
    ax.plot(final_steps, final_pitch, linewidth=1.2, label="final pitch (deg)")
    ax.set_title("Control Effectiveness / Stern Usage")
    ax.set_xlabel("Step")
    ax.set_ylabel("Degrees")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def plot_rl_vs_pd_compare(
    rl_rows: list[dict[str, Any]],
    pd_rows: list[dict[str, Any]],
    *,
    target_depth: float,
    success_depth_threshold: float,
    output_path: Path,
) -> None:
    if plt is None:
        return

    rl_step_rows = [row for row in rl_rows if int(row["step"]) > 0]
    pd_step_rows = [row for row in pd_rows if int(row["step"]) > 0]

    rl_steps = np.asarray([int(row["step"]) for row in rl_step_rows], dtype=np.int32)
    pd_steps = np.asarray([int(row["step"]) for row in pd_step_rows], dtype=np.int32)
    rl_depth = np.asarray([float(row["depth"]) for row in rl_step_rows], dtype=np.float64)
    pd_depth = np.asarray([float(row["depth"]) for row in pd_step_rows], dtype=np.float64)
    rl_stern = np.asarray([float(row["stern_deg"]) for row in rl_step_rows], dtype=np.float64)
    pd_stern = np.asarray([float(row["stern_deg"]) for row in pd_step_rows], dtype=np.float64)
    rl_pitch = np.asarray([float(row["pitch_deg"]) for row in rl_step_rows], dtype=np.float64)
    pd_pitch = np.asarray([float(row["pitch_deg"]) for row in pd_step_rows], dtype=np.float64)

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), dpi=140, sharex=False)

    ax = axes[0]
    ax.plot(rl_steps, rl_depth, linewidth=2.0, label="RL best_noearly depth")
    ax.plot(pd_steps, pd_depth, linewidth=1.8, label="PD guide depth")
    ax.axhline(target_depth, color="tab:red", linestyle="--", linewidth=1.3, label="target")
    ax.axhspan(
        target_depth - success_depth_threshold,
        target_depth + success_depth_threshold,
        color="tab:green",
        alpha=0.12,
        label="success band",
    )
    ax.set_title("RL vs PD: Depth")
    ax.set_ylabel("Depth (m)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[1]
    ax.plot(rl_steps, rl_stern, linewidth=1.8, label="RL stern (deg)")
    ax.plot(pd_steps, pd_stern, linewidth=1.6, label="PD stern (deg)")
    ax.set_title("RL vs PD: Stern Command")
    ax.set_ylabel("Stern (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    ax = axes[2]
    ax.plot(rl_steps, rl_pitch, linewidth=1.8, label="RL pitch (deg)")
    ax.plot(pd_steps, pd_pitch, linewidth=1.6, label="PD pitch (deg)")
    ax.set_title("RL vs PD: Pitch Response")
    ax.set_xlabel("Step")
    ax.set_ylabel("Pitch (deg)")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")

    fig.tight_layout()
    fig.savefig(output_path, bbox_inches="tight")
    plt.close(fig)


def cleanup_runs(run_root: Path, run_names: list[str]) -> list[dict[str, Any]]:
    report: list[dict[str, Any]] = []
    for run_name in run_names:
        run_dir = run_root / run_name
        if not run_dir.exists():
            report.append({"run": run_name, "status": "missing"})
            continue
        if not run_dir.is_dir():
            report.append({"run": run_name, "status": "not_dir"})
            continue
        size_bytes = 0
        for path in run_dir.rglob("*"):
            if path.is_file():
                try:
                    size_bytes += path.stat().st_size
                except OSError:
                    pass
        shutil.rmtree(run_dir)
        report.append({"run": run_name, "status": "deleted", "size_bytes": int(size_bytes)})
    return report


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    output_dir = ensure_dir(Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir / "final_review")
    resolved_device = resolve_device(args.device)

    train_summary = read_json(run_dir / "train_summary.json")
    train_args = dict(train_summary.get("args", {}))
    train_summary_meta = dict(train_summary.get("summary", {}))
    env_config = dict(train_summary.get("env_config", {}))
    eval_rows = read_csv_rows(run_dir / "eval_history.csv")
    target_depth = float(env_config.get("fixed_target_depth", 3.0))
    success_depth_threshold = float(env_config.get("success_depth_threshold", 0.25))

    best_prefix = str(run_dir / "td3_depth_best_noearly")
    anchor_prefix = str(run_dir / "td3_depth_best_noearly_anchor")
    final_prefix = str(run_dir / "td3_depth_final")

    best_bundle = save_rollout_bundle(
        output_dir,
        model_prefix=best_prefix,
        label="best_noearly_showcase",
        env_config=env_config,
        steps=int(args.steps),
        device=resolved_device,
    )
    anchor_bundle = maybe_save_rollout_bundle(
        output_dir,
        model_prefix=anchor_prefix,
        label="hard_anchor_showcase",
        env_config=env_config,
        steps=int(args.steps),
        device=resolved_device,
    )
    final_bundle = save_rollout_bundle(
        output_dir,
        model_prefix=final_prefix,
        label="final_checkpoint_showcase",
        env_config=env_config,
        steps=int(args.steps),
        device=resolved_device,
    )
    pd_bundle = save_pd_bundle(
        output_dir,
        label="pd_guide_showcase",
        env_config=env_config,
        steps=int(args.steps),
        device=resolved_device,
        k_depth=float(train_args.get("pd_k_depth", 1.6)),
        k_pitch=float(train_args.get("pd_k_pitch", 4.0)),
        k_q=float(train_args.get("pd_k_q", 1.0)),
        k_w=float(train_args.get("pd_k_w", 0.0)),
    )

    plot_training_overview(
        eval_rows,
        target_depth=target_depth,
        success_depth_threshold=success_depth_threshold,
        output_path=output_dir / "training_overview.png",
    )
    compare_runs = [token.strip() for token in str(args.compare_runs).split(",") if token.strip()]
    comparison = plot_run_comparison(run_dir.parent, compare_runs, output_dir / "run_comparison.png")
    plot_rollout_compare(
        best_bundle["rows"],
        final_bundle["rows"],
        target_depth=target_depth,
        success_depth_threshold=success_depth_threshold,
        output_path=output_dir / "best_vs_final_rollout.png",
    )
    plot_rl_vs_pd_compare(
        best_bundle["rows"],
        pd_bundle["rows"],
        target_depth=target_depth,
        success_depth_threshold=success_depth_threshold,
        output_path=output_dir / "best_vs_pd_rollout.png",
    )

    review_payload: dict[str, Any] = {
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "device": resolved_device,
        "steps": int(args.steps),
        "target_depth": target_depth,
        "success_depth_threshold": success_depth_threshold,
        "best_eval": train_summary_meta.get("best_eval", {}),
        "best_success_eval": train_summary_meta.get("best_success_eval", {}),
        "hard_anchor_eval": train_summary_meta.get("hard_anchor_eval", {}),
        "rollback_count": int(train_summary_meta.get("rollback_count", 0)),
        "hold_tail_episodes": int(train_summary_meta.get("hold_tail_episodes", 0)),
        "pre_success_hold_tail_episodes": int(train_summary_meta.get("pre_success_hold_tail_episodes", 0)),
        "pd_demo_transition_count": int(train_summary_meta.get("pd_demo_transition_count", 0)),
        "artifacts": {
            "training_overview_png": str(output_dir / "training_overview.png"),
            "run_comparison_png": str(output_dir / "run_comparison.png"),
            "best_vs_final_rollout_png": str(output_dir / "best_vs_final_rollout.png"),
            "best_vs_pd_rollout_png": str(output_dir / "best_vs_pd_rollout.png"),
        },
        "showcases": {
            "best_noearly": {key: value for key, value in best_bundle.items() if key != "rows"},
            "final_checkpoint": {key: value for key, value in final_bundle.items() if key != "rows"},
            "pd_guide": {key: value for key, value in pd_bundle.items() if key != "rows"},
        },
        "comparison_runs": comparison,
    }
    if anchor_bundle is not None:
        review_payload["showcases"]["hard_anchor"] = {key: value for key, value in anchor_bundle.items() if key != "rows"}

    cleanup_report: list[dict[str, Any]] = []
    if bool(args.cleanup_failed):
        cleanup_names = [token.strip() for token in str(args.cleanup_runs).split(",") if token.strip()]
        cleanup_report = cleanup_runs(run_dir.parent, cleanup_names)
        review_payload["cleanup_report"] = cleanup_report

    write_json(output_dir / "final_review.json", review_payload)
    if cleanup_report:
        write_json(output_dir / "cleanup_report.json", {"runs": cleanup_report})

    print("Final review dir:", output_dir)
    print("Best showcase:", best_bundle["summary_json"])
    print("Final review json:", output_dir / "final_review.json")
    if cleanup_report:
        deleted = [row["run"] for row in cleanup_report if row.get("status") == "deleted"]
        print("Deleted runs:", ",".join(deleted))


if __name__ == "__main__":
    main()
