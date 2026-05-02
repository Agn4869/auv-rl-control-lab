#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
TRAIN_GPU_ROOT = THIS_DIR.parent
PACKAGE_PARENT = TRAIN_GPU_ROOT.parent
if str(PACKAGE_PARENT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_PARENT))

from train_gpu.presets import format_available_presets  # noqa: E402
from train_gpu.scripts import read_csv_rows  # noqa: E402
from train_gpu.scripts import read_json  # noqa: E402
from train_gpu.scripts import write_json  # noqa: E402


ROLLOUT_ENV_KEYS = (
    "prop",
    "fixed_target_depth",
    "random_rudder",
    "max_steps",
    "reset_initial_depth",
    "reset_initial_depth_jitter",
    "reset_initial_u",
    "reset_initial_u_jitter",
    "enable_proximity_reward",
    "proximity_reward_mode",
    "success_depth_threshold",
    "success_pitch_limit_deg",
    "success_depth_rate_threshold",
    "success_q_limit_deg_s",
    "success_stern_limit_deg",
    "success_hold_steps",
    "success_bonus",
    "reward_success_step_bonus",
    "reward_hold_base",
    "reward_hold_growth",
    "reward_hold_max_steps",
    "reward_hold_milestone1_steps",
    "reward_hold_milestone1_bonus",
    "reward_hold_milestone2_steps",
    "reward_hold_milestone2_bonus",
    "reward_hold_milestone3_steps",
    "reward_hold_milestone3_bonus",
    "overshoot_margin",
    "failure_depth_margin",
    "reward_depth_coeff",
    "reward_pitch_coeff",
    "reward_q_coeff",
    "reward_elevator_delta_coeff",
    "reward_elevator_mag_coeff",
    "reward_overshoot_coeff",
    "reward_proximity_threshold_tier1",
    "reward_proximity_bonus_tier1",
    "reward_proximity_threshold_tier2",
    "reward_proximity_bonus_tier2",
    "reward_proximity_threshold_tier3",
    "reward_proximity_bonus_tier3",
    "reward_proximity_threshold_tier4",
    "reward_proximity_bonus_tier4",
    "reward_proximity_near_gain",
    "reward_proximity_near_scale_base",
    "reward_proximity_near_scale_slope",
    "reward_proximity_near_scale_min",
    "reward_proximity_near_scale_max",
    "reward_proximity_near_alpha",
    "reward_proximity_mid_gain",
    "reward_proximity_mid_scale_base",
    "reward_proximity_mid_scale_slope",
    "reward_proximity_mid_scale_min",
    "reward_proximity_mid_scale_max",
    "reward_proximity_mid_alpha",
    "reward_proximity_overshoot_scale",
    "reward_progress_coeff",
    "reward_progress_gate",
    "reward_progress_taper_band",
    "reward_progress_taper_ratio",
    "reward_progress_taper_min_band",
    "reward_progress_taper_max_band",
    "reward_progress_taper_min_scale",
    "reward_shallow_progress_scale",
    "reward_stall_penalty",
    "reward_stall_progress_threshold",
    "reward_action_scale_far",
    "reward_target_overshoot_linear_coeff",
    "reward_near_target_band",
    "reward_near_target_pitch_scale",
    "reward_near_target_q_scale",
    "reward_near_target_elevator_scale",
    "near_target_stern_limit_band",
    "near_target_stern_limit_min_scale",
    "reward_brake_zone",
    "reward_brake_depth_rate_coeff",
    "reward_brake_stern_coeff",
    "reward_brake_wrong_sign_coeff",
    "reward_brake_depth_rate_threshold",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run PPO baseline and custom TD3 under the same preset, then write a unified comparison bundle."
    )
    parser.add_argument("--task_preset", default="stage1_reach_v1")
    parser.add_argument("--td3_runtime_preset", default="p620_v1")
    parser.add_argument("--ppo_runtime_preset", default="p620_v1")
    parser.add_argument("--python_exe", default=sys.executable)
    parser.add_argument("--rollout_steps", type=int, default=240)
    parser.add_argument("--tail_window", type=int, default=80)
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--list_presets", action="store_true")
    parser.add_argument(
        "--td3_set",
        action="append",
        default=[],
        help="Extra TD3 override in key=value form. Repeatable.",
    )
    parser.add_argument(
        "--ppo_set",
        action="append",
        default=[],
        help="Extra PPO override in key=value form. Repeatable.",
    )
    args = parser.parse_args()
    if not bool(args.list_presets) and not str(args.output_dir).strip():
        parser.error("the following arguments are required: --output_dir")
    return args


def parse_override_items(items: list[str]) -> list[str]:
    args: list[str] = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if "=" in text:
            key, value = text.split("=", 1)
            args.extend([f"--{key.strip()}", value.strip()])
        else:
            args.append(f"--{text.lstrip('-')}")
    return args


def run_command(command: list[str], *, cwd: Path, log_path: Path) -> None:
    result = subprocess.run(
        command,
        cwd=str(cwd),
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as handle:
        handle.write("COMMAND:\n")
        handle.write(" ".join(command))
        handle.write("\n\nSTDOUT:\n")
        handle.write(result.stdout or "")
        handle.write("\n\nSTDERR:\n")
        handle.write(result.stderr or "")
    if result.returncode != 0:
        raise RuntimeError(f"command failed ({result.returncode}): {' '.join(command)}")


def preferred_rollout_artifact(train_summary: dict[str, Any], *, algo: str) -> tuple[Path, Path]:
    artifacts = dict(train_summary.get("artifacts", {}))
    if str(algo).lower() == "ppo":
        summary_path = artifacts.get("best_rollout_summary_path") or artifacts.get("final_rollout_summary_path")
        trajectory_path = artifacts.get("best_rollout_trajectory_path") or artifacts.get("final_rollout_trajectory_path")
        return Path(str(summary_path)), Path(str(trajectory_path))
    raise ValueError(f"unsupported algo: {algo}")


def _maybe_float(value: Any) -> float | None:
    if value in ("", None):
        return None
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric):
        return None
    return numeric


def _terminal_code(rows: list[dict[str, str]]) -> int | None:
    step_rows = [row for row in rows if int(float(row.get("step", 0))) > 0]
    if not step_rows:
        return None
    value = _maybe_float(step_rows[-1].get("terminal_code"))
    return int(value) if value is not None else None


def compute_common_rollout_metrics(
    rows: list[dict[str, str]],
    *,
    target_depth: float,
    success_depth_threshold: float,
    dt: float,
    tail_window: int,
) -> dict[str, Any]:
    step_rows = [row for row in rows if int(float(row.get("step", 0))) > 0]
    if not step_rows:
        return {}

    depth = np.asarray([float(row["depth"]) for row in step_rows], dtype=np.float64)
    pitch_deg = np.asarray([float(row["pitch_deg"]) for row in step_rows], dtype=np.float64)
    q_deg_s = np.asarray([float(row["q_deg_s"]) for row in step_rows], dtype=np.float64)
    stern_deg = np.asarray([float(row["stern_deg"]) for row in step_rows], dtype=np.float64)
    rewards = np.asarray([float(row["reward"]) for row in step_rows], dtype=np.float64)
    actions = np.asarray([float(row["action"]) for row in step_rows], dtype=np.float64)
    depth_errors = np.abs(depth - float(target_depth))
    depth_rate = np.diff(depth, prepend=depth[0]) / max(float(dt), 1e-6)
    band_min = float(target_depth) - float(success_depth_threshold)
    band_max = float(target_depth) + float(success_depth_threshold)
    in_band = (depth >= band_min) & (depth <= band_max)
    first_hit_indices = np.nonzero(depth >= float(target_depth))[0]
    effective_tail_window = max(min(int(tail_window), len(step_rows)), 1)

    tail_depth = depth[-effective_tail_window:]
    tail_errors = depth_errors[-effective_tail_window:]
    tail_pitch_deg = pitch_deg[-effective_tail_window:]
    tail_q_deg_s = q_deg_s[-effective_tail_window:]
    tail_stern_deg = stern_deg[-effective_tail_window:]
    tail_depth_rate = depth_rate[-effective_tail_window:]

    return {
        "steps": int(len(step_rows)),
        "avg_reward": float(rewards.mean()) if rewards.size else 0.0,
        "final_depth": float(depth[-1]),
        "min_depth": float(depth.min()),
        "max_depth": float(depth.max()),
        "peak_overshoot": float(max(float(depth.max() - target_depth), 0.0)),
        "avg_abs_depth_error": float(depth_errors.mean()) if depth_errors.size else 0.0,
        "band_steps": int(in_band.sum()),
        "band_ratio": float(in_band.sum() / max(len(step_rows), 1)),
        "tail_window": int(effective_tail_window),
        "tail_mean_depth": float(tail_depth.mean()) if tail_depth.size else 0.0,
        "tail_mean_abs_depth_error": float(np.mean(np.abs(tail_errors))) if tail_errors.size else 0.0,
        "tail_mean_abs_pitch_deg": float(np.mean(np.abs(tail_pitch_deg))) if tail_pitch_deg.size else 0.0,
        "tail_mean_abs_q_deg_s": float(np.mean(np.abs(tail_q_deg_s))) if tail_q_deg_s.size else 0.0,
        "tail_mean_abs_stern_deg": float(np.mean(np.abs(tail_stern_deg))) if tail_stern_deg.size else 0.0,
        "tail_mean_abs_depth_rate": float(np.mean(np.abs(tail_depth_rate))) if tail_depth_rate.size else 0.0,
        "first_hit_step": int(first_hit_indices[0] + 1) if first_hit_indices.size else -1,
        "final_depth_in_band": bool(band_min <= float(depth[-1]) <= band_max),
        "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))) if pitch_deg.size else 0.0,
        "max_abs_q_deg_s": float(np.max(np.abs(q_deg_s))) if q_deg_s.size else 0.0,
        "action_mean": float(actions.mean()) if actions.size else 0.0,
        "action_std": float(actions.std()) if actions.size else 0.0,
        "action_min": float(actions.min()) if actions.size else 0.0,
        "action_max": float(actions.max()) if actions.size else 0.0,
        "terminal_code": _terminal_code(step_rows),
    }


def extract_train_metrics(train_summary: dict[str, Any]) -> dict[str, Any]:
    summary = dict(train_summary.get("summary", {}))
    return {
        "device": summary.get("device", ""),
        "num_envs": int(summary.get("num_envs", 0) or 0),
        "total_steps": int(summary.get("total_steps", 0) or 0),
        "steps_per_second": float(summary.get("steps_per_second", 0.0) or 0.0),
        "output_dir": summary.get("output_dir", ""),
        "best_eval_summary_path": summary.get("best_eval_summary_path", ""),
        "best_model_prefix": summary.get("best_model_prefix", ""),
    }


def build_td3_rollout_command(
    *,
    python_exe: str,
    train_summary: dict[str, Any],
    rollout_dir: Path,
    rollout_steps: int,
) -> list[str]:
    summary = dict(train_summary.get("summary", {}))
    env_config = dict(train_summary.get("env_config", {}))
    model_prefix = (
        summary.get("best_model_prefix")
        or dict(train_summary.get("artifacts", {})).get("best_model_prefix")
        or summary.get("model_prefix")
        or dict(train_summary.get("artifacts", {})).get("model_prefix")
    )
    if not model_prefix:
        raise ValueError("TD3 train summary does not contain a usable model prefix")

    command = [
        str(python_exe),
        str(TRAIN_GPU_ROOT / "scripts" / "rollout_depth_gpu.py"),
        "--mode",
        "policy",
        "--model_prefix",
        str(model_prefix),
        "--device",
        str(summary.get("device", "cpu")),
        "--steps",
        str(int(rollout_steps)),
        "--max_steps",
        str(max(int(rollout_steps), int(env_config.get("max_steps", rollout_steps) or rollout_steps))),
        "--output_dir",
        str(rollout_dir),
    ]

    key_map = {
        "fixed_target_depth": "fixed_aim_depth",
    }
    bool_keys = {"random_rudder", "enable_proximity_reward"}
    for key in ROLLOUT_ENV_KEYS:
        if key not in env_config:
            continue
        arg_name = key_map.get(key, key)
        value = env_config[key]
        if arg_name in bool_keys:
            command.extend([f"--{arg_name}", str(int(bool(value)))])
        elif value is not None:
            command.extend([f"--{arg_name}", str(value)])
    return command


def shared_env_signature(env_config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "fixed_target_depth",
        "prop",
        "max_steps",
        "enable_proximity_reward",
        "proximity_reward_mode",
        "success_depth_threshold",
        "success_hold_steps",
        "reward_depth_coeff",
        "reward_progress_coeff",
        "reward_overshoot_coeff",
        "near_target_stern_limit_band",
        "near_target_stern_limit_min_scale",
    )
    return {key: env_config.get(key) for key in keys}


def write_markdown_report(payload: dict[str, Any], path: Path) -> None:
    td3 = payload["algorithms"]["td3"]
    ppo = payload["algorithms"]["ppo"]
    lines = [
        "# PPO vs TD3 Comparison",
        "",
        f"- task_preset: `{payload['task_preset']}`",
        f"- rollout_steps: `{payload['runtime']['rollout_steps']}`",
        f"- tail_window: `{payload['runtime']['tail_window']}`",
        "",
        "| Metric | TD3 | PPO |",
        "| --- | ---: | ---: |",
        f"| total_steps | {td3['train']['total_steps']} | {ppo['train']['total_steps']} |",
        f"| steps_per_second | {td3['train']['steps_per_second']:.3f} | {ppo['train']['steps_per_second']:.3f} |",
        f"| final_depth | {td3['rollout']['metrics']['final_depth']:.6f} | {ppo['rollout']['metrics']['final_depth']:.6f} |",
        f"| max_depth | {td3['rollout']['metrics']['max_depth']:.6f} | {ppo['rollout']['metrics']['max_depth']:.6f} |",
        f"| peak_overshoot | {td3['rollout']['metrics']['peak_overshoot']:.6f} | {ppo['rollout']['metrics']['peak_overshoot']:.6f} |",
        f"| tail_mean_abs_depth_error | {td3['rollout']['metrics']['tail_mean_abs_depth_error']:.6f} | {ppo['rollout']['metrics']['tail_mean_abs_depth_error']:.6f} |",
        f"| tail_mean_abs_depth_rate | {td3['rollout']['metrics']['tail_mean_abs_depth_rate']:.6f} | {ppo['rollout']['metrics']['tail_mean_abs_depth_rate']:.6f} |",
        f"| tail_mean_abs_pitch_deg | {td3['rollout']['metrics']['tail_mean_abs_pitch_deg']:.6f} | {ppo['rollout']['metrics']['tail_mean_abs_pitch_deg']:.6f} |",
        f"| tail_mean_abs_stern_deg | {td3['rollout']['metrics']['tail_mean_abs_stern_deg']:.6f} | {ppo['rollout']['metrics']['tail_mean_abs_stern_deg']:.6f} |",
        f"| first_hit_step | {td3['rollout']['metrics']['first_hit_step']} | {ppo['rollout']['metrics']['first_hit_step']} |",
        f"| terminal_code | {td3['rollout']['metrics']['terminal_code']} | {ppo['rollout']['metrics']['terminal_code']} |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    if bool(args.list_presets):
        print(format_available_presets())
        return

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    td3_run_dir = output_dir / "td3_run"
    ppo_run_dir = output_dir / "ppo_run"
    td3_rollout_dir = output_dir / "td3_policy_rollout_best"

    td3_command = [
        str(args.python_exe),
        str(TRAIN_GPU_ROOT / "scripts" / "train_depth_gpu.py"),
        "--task_preset",
        str(args.task_preset),
        "--runtime_preset",
        str(args.td3_runtime_preset),
        "--output_dir",
        str(td3_run_dir),
        "--eval_max_steps",
        str(int(args.rollout_steps)),
        "--save_model",
    ]
    td3_command.extend(parse_override_items(list(args.td3_set)))

    ppo_command = [
        str(args.python_exe),
        str(TRAIN_GPU_ROOT / "scripts" / "train_ppo_baseline.py"),
        "--task_preset",
        str(args.task_preset),
        "--runtime_preset",
        str(args.ppo_runtime_preset),
        "--output_dir",
        str(ppo_run_dir),
        "--eval_rollout_steps",
        str(int(args.rollout_steps)),
        "--save_model",
    ]
    ppo_command.extend(parse_override_items(list(args.ppo_set)))

    run_command(td3_command, cwd=PACKAGE_PARENT, log_path=output_dir / "logs" / "td3_train.log")
    run_command(ppo_command, cwd=PACKAGE_PARENT, log_path=output_dir / "logs" / "ppo_train.log")

    td3_train_summary = read_json(td3_run_dir / "train_summary.json")
    ppo_train_summary = read_json(ppo_run_dir / "train_summary.json")

    td3_rollout_command = build_td3_rollout_command(
        python_exe=str(args.python_exe),
        train_summary=td3_train_summary,
        rollout_dir=td3_rollout_dir,
        rollout_steps=int(args.rollout_steps),
    )
    run_command(td3_rollout_command, cwd=PACKAGE_PARENT, log_path=output_dir / "logs" / "td3_rollout.log")

    td3_rollout_summary_path = td3_rollout_dir / "summary.json"
    td3_rollout_trajectory_path = td3_rollout_dir / "trajectory.csv"
    ppo_rollout_summary_path, ppo_rollout_trajectory_path = preferred_rollout_artifact(ppo_train_summary, algo="ppo")

    td3_rows = read_csv_rows(td3_rollout_trajectory_path)
    ppo_rows = read_csv_rows(ppo_rollout_trajectory_path)

    td3_env_config = dict(td3_train_summary.get("env_config", {}))
    ppo_env_config = dict(ppo_train_summary.get("env_config", {}))
    td3_target_depth = float(td3_env_config.get("fixed_target_depth") or 0.0)
    ppo_target_depth = float(ppo_env_config.get("fixed_target_depth") or 0.0)

    td3_metrics = compute_common_rollout_metrics(
        td3_rows,
        target_depth=td3_target_depth,
        success_depth_threshold=float(td3_env_config.get("success_depth_threshold", 0.2) or 0.2),
        dt=float(td3_env_config.get("dt", 0.1) or 0.1),
        tail_window=int(args.tail_window),
    )
    ppo_metrics = compute_common_rollout_metrics(
        ppo_rows,
        target_depth=ppo_target_depth,
        success_depth_threshold=float(ppo_env_config.get("success_depth_threshold", 0.2) or 0.2),
        dt=float(ppo_env_config.get("dt", 0.1) or 0.1),
        tail_window=int(args.tail_window),
    )

    comparison = {
        "comparison_version": 1,
        "task_preset": str(args.task_preset),
        "runtime": {
            "python_exe": str(args.python_exe),
            "rollout_steps": int(args.rollout_steps),
            "tail_window": int(args.tail_window),
            "output_dir": str(output_dir),
        },
        "shared_env_signature": {
            "td3": shared_env_signature(td3_env_config),
            "ppo": shared_env_signature(ppo_env_config),
        },
        "algorithms": {
            "td3": {
                "train": extract_train_metrics(td3_train_summary),
                "rollout": {
                    "summary_path": str(td3_rollout_summary_path),
                    "trajectory_path": str(td3_rollout_trajectory_path),
                    "summary": read_json(td3_rollout_summary_path),
                    "metrics": td3_metrics,
                },
                "train_summary_path": str(td3_run_dir / "train_summary.json"),
            },
            "ppo": {
                "train": extract_train_metrics(ppo_train_summary),
                "rollout": {
                    "summary_path": str(ppo_rollout_summary_path),
                    "trajectory_path": str(ppo_rollout_trajectory_path),
                    "summary": read_json(ppo_rollout_summary_path),
                    "metrics": ppo_metrics,
                },
                "train_summary_path": str(ppo_run_dir / "train_summary.json"),
            },
        },
    }

    comparison_json = output_dir / "comparison.json"
    comparison_md = output_dir / "comparison.md"
    write_json(comparison_json, comparison)
    write_markdown_report(comparison, comparison_md)

    print(f"comparison_json: {comparison_json}")
    print(f"comparison_md: {comparison_md}")


if __name__ == "__main__":
    main()
