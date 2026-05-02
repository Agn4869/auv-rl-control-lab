#!/usr/bin/env python3
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np


THIS_DIR = Path(__file__).resolve().parent
PACKAGE_ROOT = THIS_DIR.parent
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from scripts import DEFAULT_PROP
from scripts import LEGACY_DEPTH_DIR
from scripts import ensure_dir
from scripts import load_td3_actor
from scripts import parse_float_csv
from scripts import resolve_model_prefix
from scripts import row_with_state
from scripts import summarize_episode_rows
from scripts import write_csv
from scripts import write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Minimal Gazebo-backed evaluator for the legacy depth-control chain."
    )
    parser.add_argument("--mode", choices=("manual", "policy"), default="manual")
    parser.add_argument("--steps", type=int, default=120)
    parser.add_argument("--fixed_aim_depth", type=float, default=8.0)
    parser.add_argument("--random_rudder", type=int, default=0)
    parser.add_argument("--manual_actions", default="0.5,-0.5,1.0,-1.0")
    parser.add_argument("--model_prefix", default="")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--state_wait_timeout", type=float, default=5.0)
    parser.add_argument("--output_dir", required=True)
    return parser.parse_args()


def load_legacy_env_module():
    if str(LEGACY_DEPTH_DIR) not in sys.path:
        sys.path.insert(0, str(LEGACY_DEPTH_DIR))

    try:
        import ArmsAUVDepthControlEnvR  # type: ignore
    except Exception as exc:  # pragma: no cover - requires ROS runtime
        raise RuntimeError(
            "Failed to import the legacy Gazebo depth env from {}. "
            "Source the ROS workspace or set TRAIN_GPU_LEGACY_DEPTH_DIR before running this evaluator.".format(
                LEGACY_DEPTH_DIR
            )
        ) from exc

    return ArmsAUVDepthControlEnvR


def init_ros_node() -> None:
    import rospy  # type: ignore

    if not rospy.core.is_initialized():
        rospy.init_node("train_gpu_eval_depth", anonymous=True)


def build_env(args: argparse.Namespace):
    legacy_env = load_legacy_env_module()
    init_ros_node()

    env = legacy_env.ArmsAUVDepthControlSixDOFEnvR()
    env.fixed_aim_depth = float(args.fixed_aim_depth)
    env.min_aim_depth = float(args.fixed_aim_depth)
    env.max_aim_depth = float(args.fixed_aim_depth)
    env.aim_depth = float(args.fixed_aim_depth)
    env.random_rudder = bool(args.random_rudder)
    env.max_step = int(args.steps)
    env.max_T = env.max_step * env.dt
    env._state_wait_timeout = max(float(args.state_wait_timeout), float(env._state_wait_timeout))
    return env


def env_state(env) -> dict[str, float]:
    return {
        "x": float(env.x),
        "y": float(env.y),
        "depth": float(env.depth),
        "roll": float(env.roll),
        "pitch": float(env.pitch),
        "yaw": float(env.yaw),
        "u": float(env.u),
        "v": float(env.v),
        "w": float(env.w),
        "p": float(env.p),
        "q": float(env.q),
        "r": float(env.r),
    }


def run_episode(env, *, label: str, steps: int, action_fn) -> list[dict[str, float | int | str]]:
    state = np.asarray(env.reset(), dtype=np.float32)
    env.endReset()

    rows: list[dict[str, float | int | str]] = [
        row_with_state(
            episode=label,
            step=0,
            source="gazebo",
            action=0.0,
            aim_depth=float(env.aim_depth),
            prop=DEFAULT_PROP,
            rudder=float(getattr(env, "rudder", 0.0)),
            stern=float(getattr(env, "elevator", 0.0)),
            reward=0.0,
            state=env_state(env),
        )
    ]

    for step_idx in range(1, steps + 1):
        action = float(np.clip(action_fn(state, step_idx - 1), -1.0, 1.0))
        next_state, reward, _done, _info = env.step(action)
        state = np.asarray(next_state, dtype=np.float32)
        rows.append(
            row_with_state(
                episode=label,
                step=step_idx,
                source="gazebo",
                action=action,
                aim_depth=float(env.aim_depth),
                prop=DEFAULT_PROP,
                rudder=float(getattr(env, "rudder", 0.0)),
                stern=float(getattr(env, "elevator", 0.0)),
                reward=float(reward),
                state=env_state(env),
            )
        )

    return rows


def main() -> None:
    args = parse_args()
    output_dir = ensure_dir(args.output_dir)
    env = build_env(args)

    grouped_rows: dict[str, list[dict[str, float | int | str]]] = {}
    summary: dict[str, object] = {
        "mode": args.mode,
        "fixed_aim_depth": float(args.fixed_aim_depth),
        "random_rudder": int(bool(args.random_rudder)),
        "steps_requested": int(args.steps),
        "dt": float(env.dt),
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
        label = "policy_eval"
        rows = run_episode(
            env,
            label=label,
            steps=args.steps,
            action_fn=lambda state, _idx: select_action(state),
        )
        grouped_rows[label] = rows
        summary["model_prefix"] = model_prefix
        summary["episodes"][label] = summarize_episode_rows(rows)

    trajectory_rows = [row for rows in grouped_rows.values() for row in rows]
    trajectory_path = output_dir / "trajectory.csv"
    summary_path = output_dir / "summary.json"

    write_csv(trajectory_path, trajectory_rows)
    write_json(summary_path, summary)

    print("Evaluation mode:", args.mode)
    print("Output dir:", output_dir)
    if summary.get("model_prefix"):
        print("Model prefix:", summary["model_prefix"])
    for label, episode_summary in summary["episodes"].items():
        print(label, episode_summary)


if __name__ == "__main__":
    main()
