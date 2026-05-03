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
    "action_mode",
    "stern_rate_limit_deg_s",
    "fixed_target_depth",
    "random_rudder",
    "max_steps",
    "reset_initial_depth",
    "reset_initial_depth_jitter",
    "reset_initial_u",
    "reset_initial_u_jitter",
    "reset_initial_w",
    "reset_initial_w_jitter",
    "reset_initial_pitch_deg",
    "reset_initial_pitch_jitter_deg",
    "reset_initial_q_deg_s",
    "reset_initial_q_jitter_deg_s",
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
    "near_target_stern_limit_mode",
    "reward_brake_zone",
    "reward_brake_depth_rate_coeff",
    "reward_brake_stern_coeff",
    "reward_brake_wrong_sign_coeff",
    "reward_brake_depth_rate_threshold",
)


BENCHMARK_ENV_KEYS = tuple(
    dict.fromkeys(
        (
            "dt",
            "fixed_target_depth",
            "min_target_depth",
            "max_target_depth",
            "safety_depth_multiplier",
            "depth_limit",
            "pitch_limit_deg",
            "u_limit",
            "v_limit",
            "w_limit",
            "p_limit",
            "q_limit",
            "r_limit",
            "stability_signal",
            *ROLLOUT_ENV_KEYS,
        )
    )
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
    parser.add_argument("--selection_mode", choices=("final", "native_best", "metric_best"), default="final")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--list_presets", action="store_true")
    parser.add_argument(
        "--allow_unaligned_env",
        action="store_true",
        help="Allow TD3/PPO environment or reward differences and mark the run as unaligned.",
    )
    parser.add_argument(
        "--shared_set",
        action="append",
        default=[],
        help="Extra override in key=value form applied to both TD3 and PPO. Repeatable.",
    )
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


def parse_override_map(items: list[str]) -> dict[str, str]:
    overrides: dict[str, str] = {}
    for item in items:
        text = str(item).strip()
        if not text or "=" not in text:
            continue
        key, value = text.split("=", 1)
        overrides[key.strip().lstrip("-")] = value.strip()
    return overrides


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


def compare_override_maps(
    *,
    shared_items: list[str],
    td3_items: list[str],
    ppo_items: list[str],
) -> list[dict[str, Any]]:
    shared = parse_override_map(shared_items)
    td3 = {**shared, **parse_override_map(td3_items)}
    ppo = {**shared, **parse_override_map(ppo_items)}
    diffs: list[dict[str, Any]] = []
    for key in BENCHMARK_ENV_KEYS:
        td3_has = key in td3
        ppo_has = key in ppo
        if not td3_has and not ppo_has:
            continue
        td3_value = td3.get(key)
        ppo_value = ppo.get(key)
        if td3_value != ppo_value:
            diffs.append({"key": key, "td3": td3_value, "ppo": ppo_value})
    return diffs


def normalize_for_compare(value: Any) -> Any:
    if isinstance(value, float):
        return round(value, 12)
    if isinstance(value, (int, str, bool)) or value is None:
        return value
    return str(value)


def compare_env_configs(td3_env: dict[str, Any], ppo_env: dict[str, Any]) -> list[dict[str, Any]]:
    diffs: list[dict[str, Any]] = []
    for key in BENCHMARK_ENV_KEYS:
        td3_value = normalize_for_compare(td3_env.get(key))
        ppo_value = normalize_for_compare(ppo_env.get(key))
        if td3_value != ppo_value:
            diffs.append({"key": key, "td3": td3_value, "ppo": ppo_value})
    return diffs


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


def preferred_rollout_artifact(
    train_summary: dict[str, Any],
    *,
    algo: str,
    selection_mode: str,
) -> tuple[Path, Path, str]:
    artifacts = dict(train_summary.get("artifacts", {}))
    if str(algo).lower() == "ppo":
        if selection_mode == "metric_best":
            metric_summary_path = artifacts.get("metric_best_summary_path")
            metric_summary = read_json(metric_summary_path) if metric_summary_path else {}
            summary_path = metric_summary.get("rollout_summary_path") or artifacts.get("best_rollout_summary_path")
            trajectory_path = metric_summary.get("rollout_trajectory_path") or artifacts.get("best_rollout_trajectory_path")
            policy_source = "ppo_metric_best" if metric_summary_path else "native_best_fallback"
        elif selection_mode == "native_best":
            summary_path = artifacts.get("best_rollout_summary_path") or artifacts.get("final_rollout_summary_path")
            trajectory_path = artifacts.get("best_rollout_trajectory_path") or artifacts.get("final_rollout_trajectory_path")
            policy_source = "ppo_eval_callback_best" if artifacts.get("best_rollout_summary_path") else "final_fallback"
        else:
            summary_path = artifacts.get("final_rollout_summary_path")
            trajectory_path = artifacts.get("final_rollout_trajectory_path")
            policy_source = "final"
        return Path(str(summary_path)), Path(str(trajectory_path)), policy_source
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
    rollout_steps_requested: int,
    success_pitch_limit_deg: float,
    success_depth_rate_threshold: float,
    success_q_limit_deg_s: float,
    success_stern_limit_deg: float,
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
    tail_success_mask = (
        (tail_depth >= band_min)
        & (tail_depth <= band_max)
        & (np.abs(tail_pitch_deg) <= float(success_pitch_limit_deg))
        & (np.abs(tail_depth_rate) <= float(success_depth_rate_threshold))
        & (np.abs(tail_q_deg_s) <= float(success_q_limit_deg_s))
        & (np.abs(tail_stern_deg) <= float(success_stern_limit_deg))
    )
    first_hit_step = int(first_hit_indices[0] + 1) if first_hit_indices.size else -1
    if first_hit_indices.size:
        post_hit_slice = slice(int(first_hit_indices[0]), None)
        post_hit_depth_errors = depth_errors[post_hit_slice]
        post_hit_depth_rate = depth_rate[post_hit_slice]
        post_hit_pitch_deg = pitch_deg[post_hit_slice]
        post_hit_stern_deg = stern_deg[post_hit_slice]
        post_hit_in_band = in_band[post_hit_slice]
    else:
        post_hit_depth_errors = np.asarray([], dtype=np.float64)
        post_hit_depth_rate = np.asarray([], dtype=np.float64)
        post_hit_pitch_deg = np.asarray([], dtype=np.float64)
        post_hit_stern_deg = np.asarray([], dtype=np.float64)
        post_hit_in_band = np.asarray([], dtype=bool)

    terminal_code = _terminal_code(step_rows)
    if terminal_code and terminal_code > 0:
        rollout_end_reason = "environment_terminal"
    elif len(step_rows) >= int(rollout_steps_requested):
        rollout_end_reason = "truncated_by_rollout_budget"
    else:
        rollout_end_reason = "stopped_before_budget_without_terminal_code"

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
        "tail_success_constraint_steps": int(tail_success_mask.sum()),
        "tail_success_constraint_ratio": float(tail_success_mask.sum() / max(effective_tail_window, 1)),
        "tail_hold_pass": bool(tail_success_mask.size > 0 and bool(np.all(tail_success_mask))),
        "post_hit_steps": int(post_hit_depth_errors.size),
        "post_hit_mean_abs_depth_error": (
            float(np.mean(np.abs(post_hit_depth_errors))) if post_hit_depth_errors.size else None
        ),
        "post_hit_mean_abs_depth_rate": (
            float(np.mean(np.abs(post_hit_depth_rate))) if post_hit_depth_rate.size else None
        ),
        "post_hit_mean_abs_pitch_deg": (
            float(np.mean(np.abs(post_hit_pitch_deg))) if post_hit_pitch_deg.size else None
        ),
        "post_hit_mean_abs_stern_deg": (
            float(np.mean(np.abs(post_hit_stern_deg))) if post_hit_stern_deg.size else None
        ),
        "post_hit_in_band_ratio": (
            float(post_hit_in_band.sum() / max(post_hit_in_band.size, 1)) if post_hit_in_band.size else None
        ),
        "first_hit_step": first_hit_step,
        "final_depth_in_band": bool(band_min <= float(depth[-1]) <= band_max),
        "max_abs_pitch_deg": float(np.max(np.abs(pitch_deg))) if pitch_deg.size else 0.0,
        "max_abs_q_deg_s": float(np.max(np.abs(q_deg_s))) if q_deg_s.size else 0.0,
        "action_mean": float(actions.mean()) if actions.size else 0.0,
        "action_std": float(actions.std()) if actions.size else 0.0,
        "action_min": float(actions.min()) if actions.size else 0.0,
        "action_max": float(actions.max()) if actions.size else 0.0,
        "terminal_code": terminal_code,
        "rollout_end_reason": rollout_end_reason,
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
    selection_mode: str,
) -> list[str]:
    summary = dict(train_summary.get("summary", {}))
    env_config = dict(train_summary.get("env_config", {}))
    artifacts = dict(train_summary.get("artifacts", {}))
    if selection_mode in ("native_best", "metric_best"):
        model_prefix = summary.get("best_model_prefix") or artifacts.get("best_model_prefix")
    else:
        model_prefix = summary.get("model_prefix") or artifacts.get("model_prefix")
    model_prefix = model_prefix or summary.get("model_prefix") or artifacts.get("model_prefix")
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
    return {key: env_config.get(key) for key in BENCHMARK_ENV_KEYS}


def write_markdown_report(payload: dict[str, Any], path: Path) -> None:
    td3 = payload["algorithms"]["td3"]
    ppo = payload["algorithms"]["ppo"]
    lines = [
        "# PPO vs TD3 Comparison",
        "",
        f"- task_preset: `{payload['task_preset']}`",
        f"- alignment_status: `{payload['benchmark_contract']['alignment_status']}`",
        f"- selection_mode: `{payload['benchmark_contract']['selection_mode']}`",
        f"- rollout_steps: `{payload['runtime']['rollout_steps']}`",
        f"- tail_window: `{payload['runtime']['tail_window']}`",
        "- tail metrics are last-window diagnostics, not strict steady-state proof.",
        "- terminal_code=0 with rollout_end_reason=truncated_by_rollout_budget means the benchmark budget ended first.",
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
        f"| tail_hold_pass | {td3['rollout']['metrics']['tail_hold_pass']} | {ppo['rollout']['metrics']['tail_hold_pass']} |",
        f"| post_hit_steps | {td3['rollout']['metrics']['post_hit_steps']} | {ppo['rollout']['metrics']['post_hit_steps']} |",
        f"| first_hit_step | {td3['rollout']['metrics']['first_hit_step']} | {ppo['rollout']['metrics']['first_hit_step']} |",
        f"| terminal_code | {td3['rollout']['metrics']['terminal_code']} | {ppo['rollout']['metrics']['terminal_code']} |",
        f"| rollout_end_reason | {td3['rollout']['metrics']['rollout_end_reason']} | {ppo['rollout']['metrics']['rollout_end_reason']} |",
        "",
    ]
    if payload["benchmark_contract"]["env_config_diff"]:
        lines.extend(
            [
                "## Environment Differences",
                "",
                "| Key | TD3 | PPO |",
                "| --- | --- | --- |",
            ]
        )
        for row in payload["benchmark_contract"]["env_config_diff"]:
            lines.append(f"| `{row['key']}` | `{row['td3']}` | `{row['ppo']}` |")
        lines.append("")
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

    preflight_env_override_diff = compare_override_maps(
        shared_items=list(args.shared_set),
        td3_items=list(args.td3_set),
        ppo_items=list(args.ppo_set),
    )
    if preflight_env_override_diff and not bool(args.allow_unaligned_env):
        details = ", ".join(row["key"] for row in preflight_env_override_diff[:8])
        raise ValueError(
            "TD3/PPO benchmark-critical env overrides differ. "
            f"Use --shared_set for shared task/reward overrides, or pass --allow_unaligned_env. Keys: {details}"
        )

    shared_override_args = parse_override_items(list(args.shared_set))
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
    td3_command.extend(shared_override_args)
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
    ppo_command.extend(shared_override_args)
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
        selection_mode=str(args.selection_mode),
    )
    run_command(td3_rollout_command, cwd=PACKAGE_PARENT, log_path=output_dir / "logs" / "td3_rollout.log")

    td3_rollout_summary_path = td3_rollout_dir / "summary.json"
    td3_rollout_trajectory_path = td3_rollout_dir / "trajectory.csv"
    ppo_rollout_summary_path, ppo_rollout_trajectory_path, ppo_policy_source = preferred_rollout_artifact(
        ppo_train_summary,
        algo="ppo",
        selection_mode=str(args.selection_mode),
    )

    td3_rows = read_csv_rows(td3_rollout_trajectory_path)
    ppo_rows = read_csv_rows(ppo_rollout_trajectory_path)

    td3_env_config = dict(td3_train_summary.get("env_config", {}))
    ppo_env_config = dict(ppo_train_summary.get("env_config", {}))
    env_config_diff = compare_env_configs(td3_env_config, ppo_env_config)
    if env_config_diff and not bool(args.allow_unaligned_env):
        details = ", ".join(row["key"] for row in env_config_diff[:8])
        raise RuntimeError(
            "TD3/PPO environment configs differ after training. "
            f"Use --shared_set for shared task/reward overrides, or pass --allow_unaligned_env. Keys: {details}"
        )
    alignment_status = "unaligned" if env_config_diff or preflight_env_override_diff else "aligned"
    td3_target_depth = float(td3_env_config.get("fixed_target_depth") or 0.0)
    ppo_target_depth = float(ppo_env_config.get("fixed_target_depth") or 0.0)

    td3_metrics = compute_common_rollout_metrics(
        td3_rows,
        target_depth=td3_target_depth,
        success_depth_threshold=float(td3_env_config.get("success_depth_threshold", 0.2) or 0.2),
        dt=float(td3_env_config.get("dt", 0.1) or 0.1),
        tail_window=int(args.tail_window),
        rollout_steps_requested=int(args.rollout_steps),
        success_pitch_limit_deg=float(td3_env_config.get("success_pitch_limit_deg", 0.0) or 0.0),
        success_depth_rate_threshold=float(td3_env_config.get("success_depth_rate_threshold", 0.0) or 0.0),
        success_q_limit_deg_s=float(td3_env_config.get("success_q_limit_deg_s", 0.0) or 0.0),
        success_stern_limit_deg=float(td3_env_config.get("success_stern_limit_deg", 0.0) or 0.0),
    )
    ppo_metrics = compute_common_rollout_metrics(
        ppo_rows,
        target_depth=ppo_target_depth,
        success_depth_threshold=float(ppo_env_config.get("success_depth_threshold", 0.2) or 0.2),
        dt=float(ppo_env_config.get("dt", 0.1) or 0.1),
        tail_window=int(args.tail_window),
        rollout_steps_requested=int(args.rollout_steps),
        success_pitch_limit_deg=float(ppo_env_config.get("success_pitch_limit_deg", 0.0) or 0.0),
        success_depth_rate_threshold=float(ppo_env_config.get("success_depth_rate_threshold", 0.0) or 0.0),
        success_q_limit_deg_s=float(ppo_env_config.get("success_q_limit_deg_s", 0.0) or 0.0),
        success_stern_limit_deg=float(ppo_env_config.get("success_stern_limit_deg", 0.0) or 0.0),
    )

    comparison = {
        "comparison_version": 2,
        "task_preset": str(args.task_preset),
        "benchmark_contract": {
            "benchmark_version": 2,
            "alignment_status": alignment_status,
            "allow_unaligned_env": bool(args.allow_unaligned_env),
            "selection_mode": str(args.selection_mode),
            "selection_mode_note": (
                "final compares each trainer final policy. native_best compares trainer-native best policies. "
                "metric_best uses PPO control-metric checkpoints when available."
            ),
            "td3_policy_source": "td3_native_best" if str(args.selection_mode) in ("native_best", "metric_best") else "final",
            "ppo_policy_source": ppo_policy_source,
            "preflight_env_override_diff": preflight_env_override_diff,
            "env_config_diff": env_config_diff,
            "metric_notes": {
                "tail_mean_abs": "Last-window diagnostics over the final tail_window rollout rows, not strict steady-state proof.",
                "tail_hold_pass": "Strict all-tail pass against depth, pitch, depth-rate, q-rate, and stern limits.",
                "terminal_code_0": "No environment terminal code was observed; check rollout_end_reason for budget truncation.",
            },
        },
        "runtime": {
            "python_exe": str(args.python_exe),
            "rollout_steps": int(args.rollout_steps),
            "tail_window": int(args.tail_window),
            "output_dir": str(output_dir),
            "shared_set": list(args.shared_set),
            "td3_set": list(args.td3_set),
            "ppo_set": list(args.ppo_set),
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
