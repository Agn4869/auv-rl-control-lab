#!/usr/bin/env python3
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np


from auv_depth_rl.artifacts import DEFAULT_AIM_DEPTH
from auv_depth_rl.artifacts import DEFAULT_DT
from auv_depth_rl.artifacts import DEFAULT_PROP
from auv_depth_rl.artifacts import D2R
from auv_depth_rl.artifacts import ELEVATOR_LIMIT_RAD
from auv_depth_rl.artifacts import R2D
from auv_depth_rl.artifacts import default_initial_state
from auv_depth_rl.artifacts import ensure_dir
from auv_depth_rl.artifacts import episode_rows
from auv_depth_rl.artifacts import legacy_reference_step
from auv_depth_rl.artifacts import read_csv_rows
from auv_depth_rl.artifacts import read_json
from auv_depth_rl.artifacts import reference_reward
from auv_depth_rl.artifacts import state_from_mapping
from auv_depth_rl.artifacts import state_from_row
from auv_depth_rl.artifacts import write_csv
from auv_depth_rl.artifacts import write_json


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
    parser = argparse.ArgumentParser(
        description="Replay a trajectory through the optional legacy Gazebo adapter or the headless env."
    )
    parser.add_argument("--trajectory_csv", required=True)
    parser.add_argument("--summary_json", default="")
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--episode", default="")
    parser.add_argument("--backend", choices=("legacy", "headless"), default="legacy")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dt", type=float, default=DEFAULT_DT)
    parser.add_argument("--default_prop", type=float, default=DEFAULT_PROP)
    parser.add_argument("--default_aim_depth", type=float, default=DEFAULT_AIM_DEPTH)
    return parser.parse_args()


def numeric_value(row: dict[str, Any], key: str) -> float | None:
    value = row.get(key)
    if value in ("", None):
        return None
    return float(value)


def detect_signal_columns(rows: list[dict[str, Any]]) -> list[str]:
    candidates = (
        ("x", ("x",)),
        ("y", ("y",)),
        ("depth", ("depth",)),
        ("roll", ("roll_deg", "roll_rad")),
        ("pitch", ("pitch_deg", "pitch_rad")),
        ("yaw", ("yaw_deg", "yaw_rad")),
        ("u", ("u",)),
        ("v", ("v",)),
        ("w", ("w",)),
        ("p", ("p_deg_s", "p_rad_s")),
        ("q", ("q_deg_s", "q_rad_s")),
        ("r", ("r_deg_s", "r_rad_s")),
        ("reward", ("reward",)),
    )
    selected: list[str] = []
    for _signal_name, column_candidates in candidates:
        for candidate in column_candidates:
            if any(row.get(candidate) not in ("", None) for row in rows):
                selected.append(candidate)
                break
    return selected


def reference_value_for_column(
    column: str,
    state: dict[str, float],
    aim_depth: float,
    reward: float | None = None,
) -> float:
    if column in ("x", "y", "depth", "u", "v", "w"):
        return float(state[column])
    if column == "reward":
        if reward is not None:
            return float(reward)
        return reference_reward(state, aim_depth)
    if column == "roll_rad":
        return float(state["roll"])
    if column == "roll_deg":
        return float(state["roll"]) * R2D
    if column == "pitch_rad":
        return float(state["pitch"])
    if column == "pitch_deg":
        return float(state["pitch"]) * R2D
    if column == "yaw_rad":
        return float(state["yaw"])
    if column == "yaw_deg":
        return float(state["yaw"]) * R2D
    if column == "p_rad_s":
        return float(state["p"])
    if column == "p_deg_s":
        return float(state["p"]) * R2D
    if column == "q_rad_s":
        return float(state["q"])
    if column == "q_deg_s":
        return float(state["q"]) * R2D
    if column == "r_rad_s":
        return float(state["r"])
    if column == "r_deg_s":
        return float(state["r"]) * R2D
    raise KeyError("Unsupported comparison column: {}".format(column))


def comparison_metrics(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "rmse": 0.0,
            "mean_abs_error": 0.0,
            "max_abs_error": 0.0,
        }
    return {
        "rmse": float(math.sqrt(np.mean(array * array))),
        "mean_abs_error": float(np.mean(np.abs(array))),
        "max_abs_error": float(np.max(np.abs(array))),
    }


def resolve_episode_initial_state(
    rows: list[dict[str, Any]],
    summary_payload: dict[str, Any] | None,
    episode_name: str,
) -> tuple[dict[str, float], str]:
    if summary_payload is not None:
        episodes = summary_payload.get("episodes", {})
        if episode_name in episodes:
            episode_summary = episodes[episode_name]
            if isinstance(episode_summary, dict) and "initial_state" in episode_summary:
                return state_from_mapping(episode_summary["initial_state"]), "summary.initial_state"

    for row in rows:
        if int(float(row.get("step", 0))) == 0:
            return state_from_row(row), "trajectory.step0"

    return default_initial_state(), "assumed_zero_state"


def resolve_episode_aim_depth(
    rows: list[dict[str, Any]],
    summary_payload: dict[str, Any] | None,
    default_aim_depth: float,
) -> float:
    for row in rows:
        value = row.get("aim_depth")
        if value not in ("", None):
            return float(value)

    if summary_payload is not None:
        value = summary_payload.get("fixed_aim_depth")
        if value not in ("", None):
            return float(value)

    return float(default_aim_depth)


def state_vector_from_mapping(state: dict[str, float]) -> list[float]:
    return [float(state[key]) for key in STATE_KEYS]


def state_from_vector(values: Any) -> dict[str, float]:
    if hasattr(values, "detach"):
        values = values.detach().cpu()
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size != len(STATE_KEYS):
        raise ValueError("Expected {} state values, got {}".format(len(STATE_KEYS), array.size))
    return {
        key: float(array[index])
        for index, key in enumerate(STATE_KEYS)
    }


def command_from_row(row: dict[str, Any], default_prop: float) -> tuple[float, float, float, float]:
    stern = numeric_value(row, "stern_rad")
    if stern is None:
        stern_deg = numeric_value(row, "stern_deg")
        if stern_deg is not None:
            stern = stern_deg * D2R
        else:
            action = numeric_value(row, "action")
            stern = 0.0 if action is None else action * ELEVATOR_LIMIT_RAD

    rudder = numeric_value(row, "rudder_rad")
    if rudder is None:
        rudder_deg = numeric_value(row, "rudder_deg")
        rudder = 0.0 if rudder_deg is None else rudder_deg * D2R

    prop = numeric_value(row, "prop")
    if prop is None:
        prop = float(default_prop)

    action = numeric_value(row, "action")
    if action is None:
        action = float(stern) / ELEVATOR_LIMIT_RAD if ELEVATOR_LIMIT_RAD else 0.0

    return float(action), float(prop), float(rudder), float(stern)


class LegacyReplayBackend:
    def __init__(self, *, initial_state: dict[str, float], aim_depth: float, dt: float, default_prop: float) -> None:
        self.state = dict(initial_state)
        self.aim_depth = float(aim_depth)
        self.dt = float(dt)
        self.default_prop = float(default_prop)

    @property
    def name(self) -> str:
        return "legacy"

    def step(self, row: dict[str, Any]) -> tuple[dict[str, float], float, bool, dict[str, float]]:
        action, prop, rudder, stern = command_from_row(row, self.default_prop)
        self.state = legacy_reference_step(self.state, prop=prop, stern=stern, rudder=rudder, dt=self.dt)
        reward = float(reference_reward(self.state, self.aim_depth))
        return self.state, reward, False, {
            "action": float(action),
            "prop": float(prop),
            "rudder": float(rudder),
            "stern": float(stern),
        }


class HeadlessReplayBackend:
    def __init__(
        self,
        *,
        initial_state: dict[str, float],
        aim_depth: float,
        dt: float,
        default_prop: float,
        device: str,
    ) -> None:
        try:
            import torch
            from auv_depth_rl.envs import DepthEnvConfig, DepthSingleEnv
        except Exception as exc:
            raise RuntimeError("Failed to import the headless auv_depth_rl env implementation.") from exc

        if device == "auto":
            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            resolved_device = device

        config = DepthEnvConfig(
            dt=float(dt),
            prop=float(default_prop),
            fixed_target_depth=float(aim_depth),
            random_rudder=False,
        )
        self.env = DepthSingleEnv(config=config, device=resolved_device)
        self.env.reset(target_depth=float(aim_depth), initial_state=state_vector_from_mapping(initial_state))
        self.device = resolved_device

    @property
    def name(self) -> str:
        return "headless"

    def step(self, row: dict[str, Any]) -> tuple[dict[str, float], float, bool, dict[str, float]]:
        action, _prop, _rudder, _stern = command_from_row(row, float(self.env.config.prop))
        _obs, reward, done, _info = self.env.step(action)
        stern = float(np.clip(action, -1.0, 1.0)) * float(self.env.config.elevator_limit_rad)
        return state_from_vector(self.env.state), float(reward), bool(done), {
            "action": float(action),
            "prop": float(self.env.config.prop),
            "rudder": 0.0,
            "stern": stern,
        }


def build_replay_backend(
    *,
    backend: str,
    initial_state: dict[str, float],
    aim_depth: float,
    dt: float,
    default_prop: float,
    device: str,
) -> LegacyReplayBackend | HeadlessReplayBackend:
    if backend == "legacy":
        return LegacyReplayBackend(
            initial_state=initial_state,
            aim_depth=aim_depth,
            dt=dt,
            default_prop=default_prop,
        )
    if backend == "headless":
        return HeadlessReplayBackend(
            initial_state=initial_state,
            aim_depth=aim_depth,
            dt=dt,
            default_prop=default_prop,
            device=device,
        )
    raise ValueError("Unsupported backend: {}".format(backend))


def compare_episode(
    *,
    episode_name: str,
    rows: list[dict[str, Any]],
    summary_payload: dict[str, Any] | None,
    backend: str,
    device: str,
    dt: float,
    default_prop: float,
    default_aim_depth: float,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ordered_rows = sorted(rows, key=lambda row: int(float(row.get("step", 0))))
    state, initial_state_source = resolve_episode_initial_state(ordered_rows, summary_payload, episode_name)
    aim_depth = resolve_episode_aim_depth(ordered_rows, summary_payload, default_aim_depth)
    replay = build_replay_backend(
        backend=backend,
        initial_state=state,
        aim_depth=aim_depth,
        dt=dt,
        default_prop=default_prop,
        device=device,
    )

    step_rows = [row for row in ordered_rows if int(float(row.get("step", 0))) > 0]
    signal_columns = detect_signal_columns(step_rows)

    comparison_rows: list[dict[str, Any]] = []
    error_values: dict[str, list[float]] = {column: [] for column in signal_columns}
    done_step: int | None = None

    for row in step_rows:
        state, reward, done, command = replay.step(row)
        step = int(float(row.get("step", 0)))
        if done and done_step is None:
            done_step = step

        comparison_row: dict[str, Any] = {
            "episode": episode_name,
            "backend": replay.name,
            "step": step,
            "action": float(command["action"]),
            "prop": float(command["prop"]),
            "rudder_rad": float(command["rudder"]),
            "stern_rad": float(command["stern"]),
            "backend_done": bool(done),
        }

        for column in signal_columns:
            observed = numeric_value(row, column)
            if observed is None:
                continue
            reference = reference_value_for_column(column, state, aim_depth, reward)
            abs_error = observed - reference
            comparison_row["{}_obs".format(column)] = float(observed)
            comparison_row["{}_ref".format(column)] = float(reference)
            comparison_row["{}_abs_err".format(column)] = float(abs_error)
            error_values[column].append(float(abs_error))

        comparison_rows.append(comparison_row)

    episode_summary = {
        "backend": replay.name,
        "steps": len(step_rows),
        "aim_depth": float(aim_depth),
        "initial_state_source": initial_state_source,
        "done_step": done_step,
        "signal_metrics": {
            column: comparison_metrics(error_values[column])
            for column in signal_columns
            if error_values[column]
        },
    }
    if replay.name == "headless":
        episode_summary["device"] = replay.device
    return comparison_rows, episode_summary


def main() -> None:
    args = parse_args()
    trajectory_path = Path(args.trajectory_csv).expanduser().resolve()
    if not trajectory_path.is_file():
        raise FileNotFoundError("Trajectory CSV not found: {}".format(trajectory_path))

    if args.summary_json:
        summary_path = Path(args.summary_json).expanduser().resolve()
    else:
        summary_path = trajectory_path.with_name("summary.json")
    summary_payload = read_json(summary_path) if summary_path.is_file() else None

    if args.output_dir:
        output_dir = ensure_dir(args.output_dir)
    else:
        default_output_name = "{}_compare".format(trajectory_path.stem)
        if args.backend != "legacy":
            default_output_name = "{}_{}".format(default_output_name, args.backend)
        output_dir = ensure_dir(trajectory_path.parent / default_output_name)

    rows = read_csv_rows(trajectory_path)
    grouped = episode_rows(rows)
    if args.episode:
        if args.episode not in grouped:
            raise KeyError("Episode not found in trajectory: {}".format(args.episode))
        grouped = {args.episode: grouped[args.episode]}

    comparison_rows: list[dict[str, Any]] = []
    summary: dict[str, Any] = {
        "backend": args.backend,
        "device": args.device if args.backend == "headless" else "",
        "trajectory_csv": str(trajectory_path),
        "summary_json": str(summary_path) if summary_path.is_file() else "",
        "dt": float(args.dt),
        "default_prop": float(args.default_prop),
        "episodes": {},
    }

    for episode_name, episode_data in grouped.items():
        episode_rows_out, episode_summary = compare_episode(
            episode_name=episode_name,
            rows=episode_data,
            summary_payload=summary_payload,
            backend=args.backend,
            device=args.device,
            dt=float(args.dt),
            default_prop=float(args.default_prop),
            default_aim_depth=float(args.default_aim_depth),
        )
        comparison_rows.extend(episode_rows_out)
        summary["episodes"][episode_name] = episode_summary

    write_csv(output_dir / "comparison.csv", comparison_rows)
    write_json(output_dir / "comparison_summary.json", summary)

    print("Trajectory CSV:", trajectory_path)
    print("Output dir:", output_dir)
    for episode_name, episode_summary in summary["episodes"].items():
        print(episode_name, episode_summary)


if __name__ == "__main__":
    main()
