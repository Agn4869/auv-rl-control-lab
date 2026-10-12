from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch


D2R = float(torch.pi / 180.0)
R2D = 1.0 / D2R

STATE_DIM = 12
OBS_DIM = 9
ACTION_DIM = 1

IDX_X = 0
IDX_Y = 1
IDX_DEPTH = 2
IDX_ROLL = 3
IDX_PITCH = 4
IDX_YAW = 5
IDX_U = 6
IDX_V = 7
IDX_W = 8
IDX_P = 9
IDX_Q = 10
IDX_R = 11


@dataclass
class DepthEnvConfig:
    dt: float = 0.1
    prop: float = 2.4
    rudder_limit_rad: float = float(30.0 * D2R)
    elevator_limit_rad: float = float(20.0 * D2R)
    action_mode: str = "stern_direct"
    action_ema_alpha: float = 1.0
    stern_rate_limit_deg_s: float = 10.0
    near_target_stern_limit_band: float = 0.0
    near_target_stern_limit_min_scale: float = 1.0
    near_target_stern_limit_mode: str = "symmetric"
    reference_depth_rate_mps: float = 0.0
    fixed_target_depth: Optional[float] = None
    min_target_depth: float = 2.0
    max_target_depth: float = 20.0
    random_rudder: bool = False
    max_steps: int = 1000
    reset_initial_depth: float = 0.0
    reset_initial_depth_jitter: float = 0.0
    reset_initial_u: float = 0.0
    reset_initial_u_jitter: float = 0.0
    reset_initial_w: float = 0.0
    reset_initial_w_jitter: float = 0.0
    reset_initial_pitch_deg: float = 0.0
    reset_initial_pitch_jitter_deg: float = 0.0
    reset_initial_q_deg_s: float = 0.0
    reset_initial_q_jitter_deg_s: float = 0.0
    safety_depth_multiplier: float = 2.0
    depth_limit: float = 20.0
    pitch_limit_deg: float = 50.0
    u_limit: float = 0.6
    v_limit: float = 0.0018
    w_limit: float = 0.106
    p_limit: float = float(5.0 * D2R)
    q_limit: float = 0.2
    r_limit: float = float(25.6 * D2R)
    stability_signal: str = "p"
    enable_proximity_reward: bool = True
    proximity_reward_mode: str = "continuous_dual"
    success_depth_threshold: float = 0.2
    success_pitch_limit_deg: float = 10.0
    success_depth_rate_threshold: float = 0.05
    success_q_limit_deg_s: float = 3.0
    success_stern_limit_deg: float = 3.0
    success_hold_steps: int = 5
    success_bonus: float = 8.0
    reward_success_step_bonus: float = 0.0
    reward_hold_base: float = 0.0
    reward_hold_growth: float = 0.0
    reward_hold_max_steps: int = 40
    reward_hold_milestone1_steps: int = 0
    reward_hold_milestone1_bonus: float = 0.0
    reward_hold_milestone2_steps: int = 0
    reward_hold_milestone2_bonus: float = 0.0
    reward_hold_milestone3_steps: int = 0
    reward_hold_milestone3_bonus: float = 0.0
    overshoot_margin: float = 0.5
    failure_depth_margin: float = 1.5
    reward_depth_coeff: float = 1.6
    reward_pitch_coeff: float = 0.005
    reward_q_coeff: float = 0.005
    reward_elevator_delta_coeff: float = 0.005
    reward_elevator_mag_coeff: float = 0.001
    reward_overshoot_coeff: float = 1.0
    reward_proximity_threshold_tier1: float = 1.5
    reward_proximity_bonus_tier1: float = 1.2
    reward_proximity_threshold_tier2: float = 1.0
    reward_proximity_bonus_tier2: float = 2.5
    reward_proximity_threshold_tier3: float = 0.6
    reward_proximity_bonus_tier3: float = 4.5
    reward_proximity_threshold_tier4: float = 0.3
    reward_proximity_bonus_tier4: float = 7.0
    reward_proximity_near_gain: float = 10.0
    reward_proximity_near_scale_base: float = 0.45
    reward_proximity_near_scale_slope: float = 0.05
    reward_proximity_near_scale_min: float = 0.55
    reward_proximity_near_scale_max: float = 0.85
    reward_proximity_near_alpha: float = 1.35
    reward_proximity_mid_gain: float = 3.0
    reward_proximity_mid_scale_base: float = 1.20
    reward_proximity_mid_scale_slope: float = 0.10
    reward_proximity_mid_scale_min: float = 1.50
    reward_proximity_mid_scale_max: float = 2.20
    reward_proximity_mid_alpha: float = 1.20
    reward_proximity_overshoot_scale: float = 0.25
    reward_progress_coeff: float = 2.5
    reward_progress_gate: float = 0.8
    reward_progress_taper_band: float = 0.0
    reward_progress_taper_ratio: float = 0.0
    reward_progress_taper_min_band: float = 0.0
    reward_progress_taper_max_band: float = 0.0
    reward_progress_taper_min_scale: float = 0.0
    reward_shallow_progress_scale: float = 1.0
    reward_stall_penalty: float = 0.08
    reward_stall_progress_threshold: float = 0.01
    reward_action_scale_far: float = 0.35
    reward_target_overshoot_linear_coeff: float = 0.0
    reward_near_target_band: float = 0.0
    reward_near_target_pitch_scale: float = 0.0
    reward_near_target_q_scale: float = 0.0
    reward_near_target_elevator_scale: float = 0.0
    reward_brake_zone: float = 0.8
    reward_brake_depth_rate_coeff: float = 2.5
    reward_brake_stern_coeff: float = 0.02
    reward_brake_wrong_sign_coeff: float = 0.05
    reward_brake_depth_rate_threshold: float = 0.02
    dtype: str = "float32"

    @property
    def torch_dtype(self) -> torch.dtype:
        return getattr(torch, self.dtype)


def as_tensor(value, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=dtype)
    return torch.as_tensor(value, device=device, dtype=dtype)


def zeros_state(batch_size: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    return torch.zeros((batch_size, STATE_DIM), device=device, dtype=dtype)


def default_reset_state(
    batch_size: int,
    config: DepthEnvConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    state = zeros_state(batch_size, device, dtype)

    reset_initial_depth = torch.full(
        (batch_size,),
        float(config.reset_initial_depth),
        device=device,
        dtype=dtype,
    )
    if float(config.reset_initial_depth_jitter) > 0.0:
        reset_initial_depth = reset_initial_depth + torch.empty(
            (batch_size,),
            device=device,
            dtype=dtype,
        ).uniform_(
            -float(config.reset_initial_depth_jitter),
            float(config.reset_initial_depth_jitter),
        )
    state[:, IDX_DEPTH] = torch.clamp_min(reset_initial_depth, 0.0)

    reset_initial_u = torch.full(
        (batch_size,),
        float(config.reset_initial_u),
        device=device,
        dtype=dtype,
    )
    if float(config.reset_initial_u_jitter) > 0.0:
        reset_initial_u = reset_initial_u + torch.empty(
            (batch_size,),
            device=device,
            dtype=dtype,
        ).uniform_(
            -float(config.reset_initial_u_jitter),
            float(config.reset_initial_u_jitter),
        )
    state[:, IDX_U] = torch.clamp_min(reset_initial_u, 0.0)
    reset_initial_w = torch.full(
        (batch_size,),
        float(config.reset_initial_w),
        device=device,
        dtype=dtype,
    )
    if float(config.reset_initial_w_jitter) > 0.0:
        reset_initial_w = reset_initial_w + torch.empty(
            (batch_size,),
            device=device,
            dtype=dtype,
        ).uniform_(
            -float(config.reset_initial_w_jitter),
            float(config.reset_initial_w_jitter),
        )
    state[:, IDX_W] = reset_initial_w

    reset_initial_pitch = torch.full(
        (batch_size,),
        float(config.reset_initial_pitch_deg) * D2R,
        device=device,
        dtype=dtype,
    )
    if float(config.reset_initial_pitch_jitter_deg) > 0.0:
        reset_initial_pitch = reset_initial_pitch + torch.empty(
            (batch_size,),
            device=device,
            dtype=dtype,
        ).uniform_(
            -float(config.reset_initial_pitch_jitter_deg) * D2R,
            float(config.reset_initial_pitch_jitter_deg) * D2R,
        )
    state[:, IDX_PITCH] = reset_initial_pitch

    reset_initial_q = torch.full(
        (batch_size,),
        float(config.reset_initial_q_deg_s) * D2R,
        device=device,
        dtype=dtype,
    )
    if float(config.reset_initial_q_jitter_deg_s) > 0.0:
        reset_initial_q = reset_initial_q + torch.empty(
            (batch_size,),
            device=device,
            dtype=dtype,
        ).uniform_(
            -float(config.reset_initial_q_jitter_deg_s) * D2R,
            float(config.reset_initial_q_jitter_deg_s) * D2R,
        )
    state[:, IDX_Q] = reset_initial_q
    return state


def wrap_angle(angle: torch.Tensor) -> torch.Tensor:
    two_pi = 2.0 * torch.pi
    wrapped = torch.remainder(angle + torch.pi, two_pi) - torch.pi
    return torch.where(wrapped <= -torch.pi, wrapped + two_pi, wrapped)


def sample_target_depth(
    batch_size: int,
    config: DepthEnvConfig,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    if config.fixed_target_depth is not None:
        return torch.full((batch_size,), float(config.fixed_target_depth), device=device, dtype=dtype)
    low = float(config.min_target_depth)
    high = float(config.max_target_depth)
    return torch.empty((batch_size,), device=device, dtype=dtype).uniform_(low, high)


def initialize_reference_depth(
    current_depth: torch.Tensor,
    target_depth: torch.Tensor,
    config: DepthEnvConfig,
) -> torch.Tensor:
    current_depth = current_depth.reshape(-1)
    target_depth = target_depth.reshape(-1)
    if float(config.reference_depth_rate_mps) <= 0.0:
        return target_depth.clone()
    return current_depth.clone()


def advance_reference_depth(
    reference_depth: torch.Tensor,
    target_depth: torch.Tensor,
    config: DepthEnvConfig,
) -> torch.Tensor:
    reference_depth = reference_depth.reshape(-1)
    target_depth = target_depth.reshape(-1)
    rate = max(float(config.reference_depth_rate_mps), 0.0)
    if rate <= 0.0:
        return target_depth.clone()
    max_delta = torch.full_like(reference_depth, rate * float(config.dt))
    delta = target_depth - reference_depth
    step = torch.minimum(torch.abs(delta), max_delta)
    return reference_depth + torch.sign(delta) * step


def observation_from_state(
    state: torch.Tensor,
    reference_depth: torch.Tensor,
    target_depth: torch.Tensor,
) -> torch.Tensor:
    reference_depth = reference_depth.reshape(-1)
    target_depth = target_depth.reshape(-1)
    pitch_deg = state[:, IDX_PITCH] * R2D
    return torch.stack(
        (
            state[:, IDX_DEPTH] - reference_depth,
            pitch_deg,
            state[:, IDX_U],
            state[:, IDX_V],
            state[:, IDX_W],
            state[:, IDX_P],
            state[:, IDX_Q],
            state[:, IDX_R],
            target_depth - reference_depth,
        ),
        dim=1,
    )


def normalized_observation(
    state: torch.Tensor,
    reference_depth: torch.Tensor,
    target_depth: torch.Tensor,
    config: DepthEnvConfig,
) -> torch.Tensor:
    obs = observation_from_state(state, reference_depth, target_depth)
    scales = torch.tensor(
        [
            config.depth_limit,
            config.pitch_limit_deg,
            config.u_limit,
            config.v_limit,
            config.w_limit,
            config.p_limit,
            config.q_limit,
            config.r_limit,
            config.depth_limit,
        ],
        device=state.device,
        dtype=state.dtype,
    )
    return obs / scales


def stern_from_action(
    action: torch.Tensor,
    config: DepthEnvConfig,
    *,
    current_depth: Optional[torch.Tensor] = None,
    target_depth: Optional[torch.Tensor] = None,
    prev_stern: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    action = torch.as_tensor(action, dtype=torch.float32).reshape(-1)
    action = action.clamp(-1.0, 1.0)
    stern_limit = torch.full_like(action, float(config.elevator_limit_rad))
    stern_min = -stern_limit
    stern_max = stern_limit
    band = max(float(config.near_target_stern_limit_band), 0.0)
    min_scale = min(max(float(config.near_target_stern_limit_min_scale), 0.0), 1.0)
    if band > 0.0 and min_scale < 1.0 and current_depth is not None and target_depth is not None:
        current_depth = torch.as_tensor(current_depth, device=action.device, dtype=action.dtype).reshape(-1)
        target_depth = torch.as_tensor(target_depth, device=action.device, dtype=action.dtype).reshape(-1)
        if current_depth.numel() == 1 and action.numel() > 1:
            current_depth = current_depth.expand(action.numel())
        if target_depth.numel() == 1 and action.numel() > 1:
            target_depth = target_depth.expand(action.numel())
        if current_depth.numel() != action.numel() or target_depth.numel() != action.numel():
            raise ValueError("current_depth and target_depth must broadcast to match action")
        depth_error = torch.abs(current_depth - target_depth)
        limit_scale = min_scale + (1.0 - min_scale) * torch.clamp(depth_error / band, min=0.0, max=1.0)
        limited_stern = stern_limit * limit_scale
        limit_mode = str(config.near_target_stern_limit_mode)
        if limit_mode == "symmetric":
            stern_min = -limited_stern
            stern_max = limited_stern
        elif limit_mode == "positive_only":
            stern_max = limited_stern
        elif limit_mode == "positive_brake":
            stern_max = torch.where(current_depth >= target_depth, torch.zeros_like(limited_stern), limited_stern)
        else:
            raise ValueError(f"unknown near_target_stern_limit_mode: {config.near_target_stern_limit_mode}")
    if str(config.action_mode) == "stern_rate":
        if prev_stern is None:
            prev_stern = torch.zeros_like(action)
        prev_stern = torch.as_tensor(prev_stern, device=action.device, dtype=action.dtype).reshape(-1)
        if prev_stern.numel() == 1 and action.numel() > 1:
            prev_stern = prev_stern.expand(action.numel())
        if prev_stern.numel() != action.numel():
            raise ValueError("prev_stern must broadcast to match action")
        rate_limit = float(config.stern_rate_limit_deg_s) * D2R * float(config.dt)
        stern = prev_stern + action * rate_limit
        return torch.minimum(torch.maximum(stern, stern_min), stern_max)
    if str(config.action_mode) != "stern_direct":
        raise ValueError(f"unknown action_mode: {config.action_mode}")
    stern = action * stern_limit
    return torch.minimum(torch.maximum(stern, stern_min), stern_max)


def actuation_from_action(
    action: torch.Tensor,
    config: DepthEnvConfig,
    *,
    current_depth: Optional[torch.Tensor] = None,
    target_depth: Optional[torch.Tensor] = None,
    prev_stern: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    action = action.reshape(-1)
    stern = stern_from_action(
        action,
        config,
        current_depth=current_depth,
        target_depth=target_depth,
        prev_stern=prev_stern,
    )
    prop = torch.full_like(stern, float(config.prop))
    if config.random_rudder:
        rudder = torch.empty_like(stern).uniform_(
            -float(config.rudder_limit_rad),
            float(config.rudder_limit_rad),
            generator=generator,
        )
    else:
        rudder = torch.zeros_like(stern)
    return prop, stern, rudder


__all__ = [
    "ACTION_DIM",
    "advance_reference_depth",
    "D2R",
    "DepthEnvConfig",
    "IDX_DEPTH",
    "IDX_P",
    "IDX_PITCH",
    "IDX_Q",
    "IDX_R",
    "IDX_ROLL",
    "IDX_U",
    "IDX_V",
    "IDX_W",
    "IDX_X",
    "IDX_Y",
    "IDX_YAW",
    "initialize_reference_depth",
    "OBS_DIM",
    "R2D",
    "STATE_DIM",
    "actuation_from_action",
    "as_tensor",
    "default_reset_state",
    "normalized_observation",
    "observation_from_state",
    "sample_target_depth",
    "stern_from_action",
    "wrap_angle",
    "zeros_state",
]
