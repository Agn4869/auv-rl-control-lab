from __future__ import annotations

import torch

from .utils import IDX_DEPTH, IDX_PITCH, IDX_Q, IDX_U, IDX_W, R2D, DepthEnvConfig, stern_from_action


# Only additive terms, not diagnostic scales or proximity subtotals.
REWARD_KEYS = (
    "reward_depth",
    "reward_pitch",
    "reward_q",
    "reward_elevator_delta",
    "reward_elevator_mag",
    "reward_overshoot",
    "reward_brake_depth_rate",
    "reward_brake_stern",
    "reward_brake_wrong_sign",
    "reward_proximity_bonus",
    "reward_progress",
    "reward_stall",
    "reward_success_step_bonus",
    "reward_stable_hold",
    "reward_hold_milestone",
    "reward_success_bonus",
)


def _batched_state(state: torch.Tensor) -> tuple[torch.Tensor, bool]:
    if state.ndim == 1:
        return state.unsqueeze(0), True
    if state.ndim != 2:
        raise ValueError("state must have shape [batch, 12] or [12]")
    return state, False


def _coerce_vector(value: torch.Tensor | float, batch: int, like: torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=like.device, dtype=like.dtype).reshape(-1)
    if tensor.numel() == 1:
        tensor = tensor.expand(batch)
    if tensor.numel() != batch:
        raise ValueError("value must be scalar or match batch size")
    return tensor


def _compute_progress_taper_band(
    target_depth: torch.Tensor,
    config: DepthEnvConfig,
) -> torch.Tensor:
    taper_band = torch.full_like(target_depth, float(config.reward_progress_taper_band))
    if float(config.reward_progress_taper_ratio) > 0.0:
        taper_band = target_depth * float(config.reward_progress_taper_ratio)
        if float(config.reward_progress_taper_min_band) > 0.0:
            taper_band = torch.clamp(taper_band, min=float(config.reward_progress_taper_min_band))
        if float(config.reward_progress_taper_max_band) > 0.0:
            taper_band = torch.clamp(taper_band, max=float(config.reward_progress_taper_max_band))
    return taper_band


def _compute_near_target_scale(
    depth_error: torch.Tensor,
    config: DepthEnvConfig,
) -> torch.Tensor:
    band = float(config.reward_near_target_band)
    if band <= 0.0:
        return torch.zeros_like(depth_error)
    return torch.clamp(1.0 - depth_error / band, min=0.0, max=1.0)


def _compute_proximity_reward(
    depth_error: torch.Tensor,
    target_depth: torch.Tensor,
    target_overshoot: torch.Tensor,
    config: DepthEnvConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if str(config.proximity_reward_mode).lower() == "tiered":
        proximity_bonus = torch.zeros_like(depth_error)
        tier1 = depth_error <= float(config.reward_proximity_threshold_tier1)
        tier2 = depth_error <= float(config.reward_proximity_threshold_tier2)
        tier3 = depth_error <= float(config.reward_proximity_threshold_tier3)
        tier4 = depth_error <= float(config.reward_proximity_threshold_tier4)
        proximity_bonus = torch.where(
            tier1,
            torch.full_like(depth_error, float(config.reward_proximity_bonus_tier1)),
            proximity_bonus,
        )
        proximity_bonus = torch.where(
            tier2,
            torch.full_like(depth_error, float(config.reward_proximity_bonus_tier2)),
            proximity_bonus,
        )
        proximity_bonus = torch.where(
            tier3,
            torch.full_like(depth_error, float(config.reward_proximity_bonus_tier3)),
            proximity_bonus,
        )
        proximity_bonus = torch.where(
            tier4,
            torch.full_like(depth_error, float(config.reward_proximity_bonus_tier4)),
            proximity_bonus,
        )
        zero = torch.zeros_like(depth_error)
        return proximity_bonus, zero, zero, zero, zero

    near_scale = torch.clamp(
        float(config.reward_proximity_near_scale_base)
        + float(config.reward_proximity_near_scale_slope) * target_depth,
        min=float(config.reward_proximity_near_scale_min),
        max=float(config.reward_proximity_near_scale_max),
    )
    mid_scale = torch.clamp(
        float(config.reward_proximity_mid_scale_base)
        + float(config.reward_proximity_mid_scale_slope) * target_depth,
        min=float(config.reward_proximity_mid_scale_min),
        max=float(config.reward_proximity_mid_scale_max),
    )
    near_bonus = float(config.reward_proximity_near_gain) * torch.exp(
        -torch.pow(depth_error / torch.clamp(near_scale, min=1e-6), float(config.reward_proximity_near_alpha))
    )
    mid_bonus = float(config.reward_proximity_mid_gain) * torch.exp(
        -torch.pow(depth_error / torch.clamp(mid_scale, min=1e-6), float(config.reward_proximity_mid_alpha))
    )
    proximity_bonus = near_bonus + mid_bonus
    proximity_bonus = torch.where(
        target_overshoot > 0.0,
        proximity_bonus * float(config.reward_proximity_overshoot_scale),
        proximity_bonus,
    )
    return proximity_bonus, near_bonus, mid_bonus, near_scale, mid_scale


def compute_depth_reward(
    state: torch.Tensor,
    target_depth: torch.Tensor,
    prev_action: torch.Tensor,
    action: torch.Tensor,
    prev_abs_depth_error: torch.Tensor,
    success_counter: torch.Tensor,
    config: DepthEnvConfig,
    *,
    reference_depth: torch.Tensor | None = None,
    stern: torch.Tensor | None = None,
    prev_stern: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    state, squeeze = _batched_state(state)
    batch = state.shape[0]
    target_depth = _coerce_vector(target_depth, batch, state)
    if reference_depth is None:
        reference_depth = target_depth
    reference_depth = _coerce_vector(reference_depth, batch, state)
    prev_abs_depth_error = _coerce_vector(prev_abs_depth_error, batch, state)
    action = _coerce_vector(action, batch, state)
    prev_action = _coerce_vector(prev_action, batch, state)
    success_counter = torch.as_tensor(success_counter, device=state.device, dtype=torch.long).reshape(-1)
    if success_counter.numel() == 1:
        success_counter = success_counter.expand(batch)
    if success_counter.numel() != batch:
        raise ValueError("success_counter must be scalar or match batch size")

    reference_gap = torch.abs(reference_depth - target_depth)
    reference_reached = reference_gap <= float(config.success_depth_threshold)
    depth_error = torch.abs(state[:, IDX_DEPTH] - reference_depth)
    pitch_deg = state[:, IDX_PITCH] * R2D
    q_deg_s = state[:, IDX_Q] * R2D
    depth_rate = -state[:, IDX_U] * torch.sin(state[:, IDX_PITCH]) + state[:, IDX_W] * torch.cos(state[:, IDX_PITCH])
    if str(config.action_mode) == "stern_rate" and (stern is None or prev_stern is None):
        raise ValueError("stern_rate rewards require explicit stern and prev_stern")
    if stern is None:
        stern = stern_from_action(
            action,
            config,
            current_depth=state[:, IDX_DEPTH],
            target_depth=reference_depth,
            prev_stern=prev_stern,
        )
    else:
        stern = _coerce_vector(stern, batch, state)
    if prev_stern is None:
        prev_stern = stern_from_action(
            prev_action,
            config,
            current_depth=state[:, IDX_DEPTH],
            target_depth=reference_depth,
        )
    else:
        prev_stern = _coerce_vector(prev_stern, batch, state)
    elevator_deg = stern * R2D
    elevator_delta_deg = (stern - prev_stern) * R2D
    overshoot = torch.clamp(state[:, IDX_DEPTH] - (reference_depth + float(config.overshoot_margin)), min=0.0)
    reference_overshoot = torch.clamp(state[:, IDX_DEPTH] - reference_depth, min=0.0)
    target_overshoot = torch.clamp(state[:, IDX_DEPTH] - target_depth, min=0.0)
    depth_progress = prev_abs_depth_error - depth_error
    in_progress_band = depth_error > float(config.reward_progress_gate)
    action_scale = torch.where(
        in_progress_band,
        torch.full_like(depth_error, float(config.reward_action_scale_far)),
        torch.ones_like(depth_error),
    )
    shallow_progress_scale = torch.where(
        state[:, IDX_DEPTH] < reference_depth,
        torch.full_like(depth_error, float(config.reward_shallow_progress_scale)),
        torch.ones_like(depth_error),
    )

    near_target_scale = _compute_near_target_scale(depth_error, config)
    brake_zone = max(float(config.reward_brake_zone), 0.0)
    brake_scale = torch.zeros_like(depth_error)
    if brake_zone > 0.0:
        brake_scale = torch.clamp(1.0 - depth_error / brake_zone, min=0.0, max=1.0)
    brake_scale = torch.where(reference_overshoot > 0.0, torch.ones_like(brake_scale), brake_scale)
    pitch_penalty_scale = 1.0 + near_target_scale * float(config.reward_near_target_pitch_scale)
    q_penalty_scale = 1.0 + near_target_scale * float(config.reward_near_target_q_scale)
    elevator_penalty_scale = 1.0 + near_target_scale * float(config.reward_near_target_elevator_scale)

    reward_depth = -float(config.reward_depth_coeff) * depth_error
    reward_pitch = -float(config.reward_pitch_coeff) * pitch_penalty_scale * torch.abs(pitch_deg)
    reward_q = -float(config.reward_q_coeff) * q_penalty_scale * torch.abs(q_deg_s)
    reward_elevator_delta = -float(config.reward_elevator_delta_coeff) * action_scale * torch.abs(elevator_delta_deg)
    reward_elevator_mag = (
        -float(config.reward_elevator_mag_coeff)
        * action_scale
        * elevator_penalty_scale
        * torch.abs(elevator_deg)
    )
    reward_overshoot = -float(config.reward_overshoot_coeff) * (
        overshoot
        + float(config.reward_target_overshoot_linear_coeff) * reference_overshoot
        + 2.0 * reference_overshoot * reference_overshoot
    )
    reward_brake_depth_rate = -float(config.reward_brake_depth_rate_coeff) * brake_scale * torch.abs(depth_rate)
    reward_brake_stern = -float(config.reward_brake_stern_coeff) * brake_scale * torch.abs(elevator_deg)
    wrong_sign_threshold = max(float(config.reward_brake_depth_rate_threshold), 0.0)
    wrong_sign_dive = (
        (brake_scale > 0.0)
        & (depth_rate > wrong_sign_threshold)
        & (elevator_deg > 0.0)
    )
    wrong_sign_recover = (
        (reference_overshoot > 0.0)
        & (elevator_deg > 0.0)
    )
    wrong_sign_mask = wrong_sign_dive | wrong_sign_recover
    reward_brake_wrong_sign = torch.where(
        wrong_sign_mask,
        -float(config.reward_brake_wrong_sign_coeff) * brake_scale * torch.abs(elevator_deg),
        torch.zeros_like(depth_error),
    )

    reward_proximity = torch.zeros_like(depth_error)
    proximity_near_bonus = torch.zeros_like(depth_error)
    proximity_mid_bonus = torch.zeros_like(depth_error)
    proximity_near_scale = torch.zeros_like(depth_error)
    proximity_mid_scale = torch.zeros_like(depth_error)
    if bool(config.enable_proximity_reward):
        (
            reward_proximity,
            proximity_near_bonus,
            proximity_mid_bonus,
            proximity_near_scale,
            proximity_mid_scale,
        ) = _compute_proximity_reward(depth_error, reference_depth, reference_overshoot, config)

    progress_scale = torch.ones_like(depth_error)
    progress_taper_band = _compute_progress_taper_band(reference_depth, config)
    taper_mask = progress_taper_band > 0.0
    if taper_mask.any():
        tapered = torch.clamp(depth_error / torch.clamp(progress_taper_band, min=1e-6), max=1.0)
        progress_scale = torch.where(
            taper_mask,
            torch.clamp(tapered, min=float(config.reward_progress_taper_min_scale)),
            progress_scale,
        )
    reward_progress = float(config.reward_progress_coeff) * progress_scale * shallow_progress_scale * depth_progress
    reward_stall = torch.where(
        in_progress_band & (depth_progress < float(config.reward_stall_progress_threshold)),
        torch.full_like(depth_error, -float(config.reward_stall_penalty)),
        torch.zeros_like(depth_error),
    )

    success_pitch_limit_rad = float(config.success_pitch_limit_deg) / R2D
    success_depth_rate_threshold = max(float(config.success_depth_rate_threshold), 0.0)
    success_q_limit_deg_s = max(float(config.success_q_limit_deg_s), 0.0)
    success_stern_limit_deg = max(float(config.success_stern_limit_deg), 0.0)
    success_mask = reference_reached & (depth_error < float(config.success_depth_threshold)) & (
        torch.abs(state[:, IDX_PITCH]) < success_pitch_limit_rad
    )
    if success_depth_rate_threshold > 0.0:
        success_mask = success_mask & (torch.abs(depth_rate) <= success_depth_rate_threshold)
    if success_q_limit_deg_s > 0.0:
        success_mask = success_mask & (torch.abs(q_deg_s) <= success_q_limit_deg_s)
    if success_stern_limit_deg > 0.0:
        success_mask = success_mask & (torch.abs(elevator_deg) <= success_stern_limit_deg)
    in_success_band = success_mask
    next_success_counter = torch.where(in_success_band, success_counter + 1, torch.zeros_like(success_counter))
    success = next_success_counter >= int(config.success_hold_steps)
    success_hold_scale = next_success_counter.to(dtype=state.dtype) / max(int(config.success_hold_steps), 1)
    reward_success_step_bonus = torch.where(
        in_success_band,
        torch.full_like(depth_error, float(config.reward_success_step_bonus)) * success_hold_scale,
        torch.zeros_like(depth_error),
    )
    hold_counter = next_success_counter.to(dtype=state.dtype)
    hold_growth_steps = torch.clamp(
        hold_counter,
        min=0.0,
        max=float(max(int(config.reward_hold_max_steps), 0)),
    )
    reward_stable_hold = torch.where(
        in_success_band,
        torch.full_like(depth_error, float(config.reward_hold_base))
        + torch.full_like(depth_error, float(config.reward_hold_growth)) * hold_growth_steps,
        torch.zeros_like(depth_error),
    )
    reward_hold_milestone = torch.zeros_like(depth_error)
    milestone_specs = (
        (int(config.reward_hold_milestone1_steps), float(config.reward_hold_milestone1_bonus)),
        (int(config.reward_hold_milestone2_steps), float(config.reward_hold_milestone2_bonus)),
        (int(config.reward_hold_milestone3_steps), float(config.reward_hold_milestone3_bonus)),
    )
    for milestone_steps, milestone_bonus in milestone_specs:
        if milestone_steps > 0 and milestone_bonus != 0.0:
            reward_hold_milestone = reward_hold_milestone + torch.where(
                next_success_counter == milestone_steps,
                torch.full_like(depth_error, milestone_bonus),
                torch.zeros_like(depth_error),
            )
    reward_success_bonus = torch.where(
        success,
        torch.full_like(depth_error, float(config.success_bonus)),
        torch.zeros_like(depth_error),
    )

    components: dict[str, torch.Tensor] = {
        "reward_depth": reward_depth,
        "reward_pitch": reward_pitch,
        "reward_q": reward_q,
        "reward_elevator_delta": reward_elevator_delta,
        "reward_elevator_mag": reward_elevator_mag,
        "reward_overshoot": reward_overshoot,
        "reward_brake_depth_rate": reward_brake_depth_rate,
        "reward_brake_stern": reward_brake_stern,
        "reward_brake_wrong_sign": reward_brake_wrong_sign,
        "reward_proximity_bonus": reward_proximity,
        "reward_proximity_near_bonus": proximity_near_bonus,
        "reward_proximity_mid_bonus": proximity_mid_bonus,
        "reward_proximity_near_scale": proximity_near_scale,
        "reward_proximity_mid_scale": proximity_mid_scale,
        "reward_progress": reward_progress,
        "reward_stall": reward_stall,
        "reward_success_step_bonus": reward_success_step_bonus,
        "reward_stable_hold": reward_stable_hold,
        "reward_hold_milestone": reward_hold_milestone,
        "reward_success_bonus": reward_success_bonus,
        "depth_error": depth_error,
        "reference_depth": reference_depth,
        "reference_gap": reference_gap,
        "reference_reached": reference_reached,
        "depth_progress": depth_progress,
        "progress_scale": progress_scale,
        "shallow_progress_scale": shallow_progress_scale,
        "pitch_deg_abs": torch.abs(pitch_deg),
        "q_deg_s": q_deg_s,
        "q_deg_s_abs": torch.abs(q_deg_s),
        "depth_rate": depth_rate,
        "depth_rate_abs": torch.abs(depth_rate),
        "elevator_deg_abs": torch.abs(elevator_deg),
        "elevator_delta_deg_abs": torch.abs(elevator_delta_deg),
        "action_scale": action_scale,
        "near_target_scale": near_target_scale,
        "brake_scale": brake_scale,
        "pitch_penalty_scale": pitch_penalty_scale,
        "q_penalty_scale": q_penalty_scale,
        "elevator_penalty_scale": elevator_penalty_scale,
        "in_progress_band": in_progress_band,
        "overshoot": overshoot,
        "reference_overshoot": reference_overshoot,
        "target_overshoot": target_overshoot,
        "in_success_band": in_success_band,
        "success_counter": next_success_counter,
        "success": success,
    }
    reward = sum(components[key] for key in REWARD_KEYS)
    if squeeze:
        reward = reward[0]
        components = {key: value[0] for key, value in components.items()}
    return reward, components


def compute_legacy_depth_reward(
    state: torch.Tensor,
    target_depth: torch.Tensor,
    prev_action: torch.Tensor,
    action: torch.Tensor,
    prev_abs_depth_error: torch.Tensor,
    success_counter: torch.Tensor,
    config: DepthEnvConfig,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    return compute_depth_reward(
        state=state,
        target_depth=target_depth,
        prev_action=prev_action,
        action=action,
        prev_abs_depth_error=prev_abs_depth_error,
        success_counter=success_counter,
        config=config,
    )


__all__ = [
    "compute_depth_reward",
    "compute_legacy_depth_reward",
]
