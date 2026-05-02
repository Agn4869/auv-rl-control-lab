"""Shared helpers for minimal train_gpu evaluation and comparison scripts."""

from __future__ import annotations

import csv
import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np


D2R = math.pi / 180.0
R2D = 1.0 / D2R

TRAIN_GPU_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE_ROOT = TRAIN_GPU_ROOT.parent
CATKIN_DOCKING_ROOT = WORKSPACE_ROOT
LEGACY_DEPTH_DIR = Path(
    os.environ.get(
        "TRAIN_GPU_LEGACY_DEPTH_DIR",
        str(
            WORKSPACE_ROOT
            / "src"
            / "multibeam_sonar_docking"
            / "scripts"
            / "3dauv_matlab"
            / "depth_control"
        ),
    )
).expanduser().resolve()
TRAIN_RUNS_ROOT = Path(
    os.environ.get("TRAIN_GPU_RUNS_ROOT", str(WORKSPACE_ROOT / "train_runs"))
).expanduser().resolve()
DEFAULT_PROP = 2.4
DEFAULT_DT = 0.1
DEFAULT_AIM_DEPTH = 8.0
ELEVATOR_LIMIT_RAD = 20.0 * D2R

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


def ensure_dir(path: str | Path) -> Path:
    directory = Path(path).expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def parse_float_csv(raw_value: str) -> list[float]:
    values = []
    for token in raw_value.split(","):
        token = token.strip()
        if token:
            values.append(float(token))
    return values


def resolve_model_prefix(explicit_prefix: str = "") -> str:
    if explicit_prefix:
        return str(Path(explicit_prefix).expanduser().resolve())

    patterns = [
        str(TRAIN_GPU_ROOT / "runs" / "**" / "td3_depth_final_actor.pt"),
        str(TRAIN_RUNS_ROOT / "**" / "td3_depth_final_actor.pt"),
        str(TRAIN_RUNS_ROOT / "**" / "td3_2_final_actor.pt"),
    ]
    candidates: list[str] = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern, recursive=True))
    if not candidates:
        raise FileNotFoundError(
            "No compatible TD3 actor checkpoint found under {} or {}".format(
                TRAIN_GPU_ROOT / "runs",
                TRAIN_RUNS_ROOT,
            )
        )

    latest_actor = max(candidates, key=lambda path: Path(path).stat().st_mtime)
    return latest_actor[: -len("_actor.pt")]


def default_initial_state() -> dict[str, float]:
    return {key: 0.0 for key in STATE_KEYS}


def state_from_mapping(mapping: dict[str, Any] | None = None) -> dict[str, float]:
    state = default_initial_state()
    if mapping is None:
        return state

    for key in STATE_KEYS:
        if key in mapping and mapping[key] not in ("", None):
            state[key] = float(mapping[key])
    return state


def state_to_jsonable(state: dict[str, float]) -> dict[str, float]:
    return {key: float(state[key]) for key in STATE_KEYS}


def write_csv(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    rows = list(rows)
    if not rows:
        return

    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: str | Path, payload: dict[str, Any]) -> None:
    with Path(path).open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def episode_rows(rows: Iterable[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        label = str(row.get("episode", "episode_0"))
        grouped.setdefault(label, []).append(row)
    return grouped


def mean_std_min_max(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
        }
    return {
        "mean": float(array.mean()),
        "std": float(array.std()),
        "min": float(array.min()),
        "max": float(array.max()),
    }


def summarize_episode_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    step_rows = [row for row in rows if int(float(row.get("step", 0))) > 0]
    rewards = [float(row["reward"]) for row in step_rows if row.get("reward") not in ("", None)]
    depths = [float(row["depth"]) for row in step_rows if row.get("depth") not in ("", None)]
    actions = [float(row["action"]) for row in step_rows if row.get("action") not in ("", None)]

    summary = {
        "steps": int(len(step_rows)),
        "initial_state": state_to_jsonable(state_from_row(rows[0])) if rows else state_to_jsonable(default_initial_state()),
        "final_state": state_to_jsonable(state_from_row(rows[-1])) if rows else state_to_jsonable(default_initial_state()),
        "avg_reward": float(np.mean(rewards)) if rewards else 0.0,
        "final_depth": float(depths[-1]) if depths else 0.0,
        "min_depth": float(np.min(depths)) if depths else 0.0,
        "max_depth": float(np.max(depths)) if depths else 0.0,
        "action_stats": mean_std_min_max(actions),
    }
    return summary


def _sign(value: float) -> int:
    return -1 if value < 0.0 else 1


def _angle_filter_inner(rad: float) -> float:
    if -math.pi < rad <= math.pi:
        return rad
    if rad > math.pi:
        return rad - 2.0 * math.pi
    return rad + 2.0 * math.pi


def angle_filter(rad: float) -> float:
    filtered = abs(rad) % (2.0 * math.pi)
    return _angle_filter_inner(_sign(rad) * filtered)


def legacy_reference_step(
    state: dict[str, float],
    *,
    prop: float,
    stern: float,
    rudder: float,
    dt: float = DEFAULT_DT,
) -> dict[str, float]:
    m = 8.25
    w_force = 81.0
    buoyancy = 81.0
    z_g = 0.003
    i_xx = 0.0164
    i_yy = 0.50789 * 2.0
    i_zz = 0.50789 * 2.0

    x_dotu = -0.8362
    y_dotv = -13.722
    y_dotr = -0.7118
    z_dotw = -13.142
    z_dotq = 0.2693
    k_dotp = -1.162
    m_dotw = -0.1343
    m_dotq = -0.804
    n_dotv = 0.2096
    n_dotr = -0.7511

    x_uu = -2.0558
    y_v = -26.088
    y_r = 21.677
    z_w = -25.189
    z_q = -20.746
    k_p = 0.0
    m_w = 3.2826
    m_q = -4.325
    n_v = -2.0113
    n_r = -4.1603

    y_uudr = -7.6 * 0.9
    z_uuds = -7.6
    m_uuds = -2.7
    n_uudr = 2.7 * 0.9

    u = float(state["u"])
    v = float(state["v"])
    w = float(state["w"])
    p = float(state["p"])
    q = float(state["q"])
    r = float(state["r"])
    x = float(state["x"])
    y = float(state["y"])
    depth = float(state["depth"])
    roll = float(state["roll"])
    pitch = float(state["pitch"])
    yaw = float(state["yaw"])

    f = np.zeros(6, dtype=np.float64)
    f[0] = -m * v * r + m * w * q + m * z_g * p * r
    f[1] = -m * w * p + m * u * r + m * z_g * q * r
    f[2] = -m * u * q + m * v * p - m * z_g * (p * p + q * q)
    f[3] = (i_zz - i_yy) * q * r + m * z_g * (w * p - u * r)
    f[4] = (i_xx - i_zz) * r * p - m * z_g * (v * r - w * p)
    f[5] = (i_yy - i_xx) * p * q

    hs = np.zeros(6, dtype=np.float64)
    hs[0] = -(w_force - buoyancy) * math.sin(pitch)
    hs[1] = (w_force - buoyancy) * math.cos(pitch) * math.sin(roll)
    hs[2] = (w_force - buoyancy) * math.cos(pitch) * math.cos(roll)
    hs[3] = -z_g * w_force * math.cos(pitch) * math.sin(roll)
    hs[4] = -z_g * w_force * math.sin(pitch)

    hy = np.zeros(6, dtype=np.float64)
    hy[0] = x_uu * u * u
    hy[1] = y_v * v + y_r * r
    hy[2] = z_w * w + z_q * q
    hy[3] = k_p * p
    hy[4] = m_w * w + m_q * q
    hy[5] = n_v * v + n_r * r

    hc = np.zeros(6, dtype=np.float64)
    hc[0] = prop
    hc[1] = y_uudr * u * u * rudder
    hc[2] = z_uuds * u * u * stern
    hc[4] = m_uuds * u * u * stern
    hc[5] = n_uudr * u * u * rudder

    a = np.zeros((6, 6), dtype=np.float64)
    a[0, 0] = m - x_dotu
    a[0, 4] = m * z_g
    a[1, 1] = m - y_dotv
    a[1, 3] = -m * z_g
    a[1, 5] = -y_dotr
    a[2, 2] = m - z_dotw
    a[2, 4] = -z_dotq
    a[3, 1] = -m * z_g
    a[3, 3] = i_xx - k_dotp
    a[4, 0] = m * z_g
    a[4, 2] = -m_dotw
    a[4, 4] = i_yy - m_dotq
    a[5, 1] = -n_dotv
    a[5, 5] = i_zz - n_dotr

    acc = np.linalg.solve(a, -f + hy + hs + hc)

    dot_x = u * math.cos(yaw) * math.cos(pitch) - v * math.sin(yaw) + w * math.cos(yaw) * math.sin(pitch)
    dot_y = u * math.sin(yaw) * math.cos(pitch) + v * math.cos(yaw) + w * math.sin(yaw) * math.sin(pitch)
    dot_depth = -u * math.sin(pitch) + w * math.cos(pitch)
    dot_pitch = q
    dot_yaw = r

    next_state = {
        "u": float(u + acc[0] * dt),
        "v": float(v + acc[1] * dt),
        "w": float(w + acc[2] * dt),
        "p": 0.0,
        "q": float(q + acc[4] * dt),
        "r": float(r + acc[5] * dt),
        "x": float(x + dot_x * dt),
        "y": float(y + dot_y * dt),
        "depth": float(depth + dot_depth * dt),
        "roll": 0.0,
        "pitch": float(angle_filter(pitch + dot_pitch * dt)),
        "yaw": float(angle_filter(yaw + dot_yaw * dt)),
    }
    if next_state["depth"] < 0.0:
        next_state["depth"] = 0.0
    return next_state


def reference_reward(state: dict[str, float], aim_depth: float) -> float:
    depth_penalty = -abs(float(state["depth"]) - float(aim_depth)) * 1.6
    roll_rate_penalty = -abs(float(state["p"])) * 0.2 * R2D
    return float(depth_penalty + roll_rate_penalty)


def state_from_row(row: dict[str, Any]) -> dict[str, float]:
    state = default_initial_state()

    direct_keys = ("x", "y", "depth", "u", "v", "w")
    for key in direct_keys:
        value = row.get(key)
        if value not in ("", None):
            state[key] = float(value)

    angle_mappings = {
        "roll": ("roll_rad", "roll_deg"),
        "pitch": ("pitch_rad", "pitch_deg"),
        "yaw": ("yaw_rad", "yaw_deg"),
        "p": ("p_rad_s", "p_deg_s"),
        "q": ("q_rad_s", "q_deg_s"),
        "r": ("r_rad_s", "r_deg_s"),
    }
    for state_key, candidate_keys in angle_mappings.items():
        for candidate in candidate_keys:
            value = row.get(candidate)
            if value in ("", None):
                continue
            numeric_value = float(value)
            if candidate.endswith("_deg") or candidate.endswith("_deg_s"):
                numeric_value *= D2R
            state[state_key] = numeric_value
            break

    return state


def row_with_state(
    *,
    episode: str,
    step: int,
    source: str,
    action: float,
    aim_depth: float,
    prop: float,
    rudder: float,
    stern: float,
    reward: float,
    state: dict[str, float],
) -> dict[str, Any]:
    row = {
        "episode": episode,
        "step": int(step),
        "source": source,
        "action": float(action),
        "reward": float(reward),
        "aim_depth": float(aim_depth),
        "prop": float(prop),
        "rudder_rad": float(rudder),
        "rudder_deg": float(rudder) * R2D,
        "stern_rad": float(stern),
        "stern_deg": float(stern) * R2D,
        "x": float(state["x"]),
        "y": float(state["y"]),
        "depth": float(state["depth"]),
        "roll_rad": float(state["roll"]),
        "roll_deg": float(state["roll"]) * R2D,
        "pitch_rad": float(state["pitch"]),
        "pitch_deg": float(state["pitch"]) * R2D,
        "yaw_rad": float(state["yaw"]),
        "yaw_deg": float(state["yaw"]) * R2D,
        "u": float(state["u"]),
        "v": float(state["v"]),
        "w": float(state["w"]),
        "p_rad_s": float(state["p"]),
        "p_deg_s": float(state["p"]) * R2D,
        "q_rad_s": float(state["q"]),
        "q_deg_s": float(state["q"]) * R2D,
        "r_rad_s": float(state["r"]),
        "r_deg_s": float(state["r"]) * R2D,
    }
    return row


def load_td3_actor(model_prefix: str, *, device: str = "auto") -> Callable[[np.ndarray], float]:
    import torch
    import torch.nn as nn
    import torch.nn.functional as functional

    actor_path = Path(model_prefix + "_actor.pt")
    if not actor_path.is_file():
        raise FileNotFoundError("Actor checkpoint not found: {}".format(actor_path))

    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        resolved_device = device

    class CompatibleTD3Actor(nn.Module):
        def __init__(self, state_dim: int = 8, action_dim: int = 1, max_action: float = 1.0):
            super().__init__()
            self.l1 = nn.Linear(state_dim, 256)
            self.l2 = nn.Linear(256, 256)
            self.l3 = nn.Linear(256, action_dim)
            self.register_buffer(
                "action_scale",
                torch.full((action_dim,), float(max_action), dtype=torch.float32),
            )

        def forward(self, state: torch.Tensor) -> torch.Tensor:
            action = functional.relu(self.l1(state))
            action = functional.relu(self.l2(action))
            action = torch.tanh(self.l3(action))
            return action * self.action_scale

    state_dict = torch.load(actor_path, map_location=resolved_device)
    max_action = 1.0
    if "action_scale" in state_dict:
        scale_tensor = torch.as_tensor(state_dict["action_scale"], dtype=torch.float32).reshape(-1)
        if scale_tensor.numel() > 0:
            max_action = float(scale_tensor[0].item())
    actor = CompatibleTD3Actor(max_action=max_action).to(resolved_device)
    actor.load_state_dict(state_dict, strict=False)
    actor.eval()

    def select_action(state: np.ndarray) -> float:
        with torch.no_grad():
            tensor = torch.as_tensor(state, dtype=torch.float32, device=resolved_device).view(1, -1)
            action = actor(tensor).cpu().numpy().reshape(-1)
        return float(action[0])

    return select_action
