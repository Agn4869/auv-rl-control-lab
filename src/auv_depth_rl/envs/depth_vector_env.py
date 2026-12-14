from __future__ import annotations

from typing import Any, Optional

import torch

try:
    from .dynamics import armsauv_dynamic_six_dof_torch
    from .reward import compute_depth_reward
    from .utils import (
        IDX_DEPTH,
        OBS_DIM,
        STATE_DIM,
        DepthEnvConfig,
        actuation_from_action,
        advance_reference_depth,
        default_reset_state,
        initialize_reference_depth,
        normalized_observation,
        sample_target_depth,
        zeros_state,
    )
except ImportError:
    from dynamics import armsauv_dynamic_six_dof_torch
    from reward import compute_depth_reward
    from utils import (
        IDX_DEPTH,
        OBS_DIM,
        STATE_DIM,
        DepthEnvConfig,
        actuation_from_action,
        advance_reference_depth,
        default_reset_state,
        initialize_reference_depth,
        normalized_observation,
        sample_target_depth,
        zeros_state,
    )


class DepthVectorEnv:
    max_action = 1.0

    def __init__(self, num_envs: int, config: Optional[DepthEnvConfig] = None, device: str = "cpu") -> None:
        self.num_envs = int(num_envs)
        self.config = config or DepthEnvConfig()
        self.device = torch.device(device)
        self.dtype = self.config.torch_dtype
        self.state = zeros_state(self.num_envs, self.device, self.dtype)
        self.prev_action = torch.zeros((self.num_envs, 1), device=self.device, dtype=self.dtype)
        self.prev_stern = torch.zeros((self.num_envs,), device=self.device, dtype=self.dtype)
        self.target_depth = sample_target_depth(self.num_envs, self.config, self.device, self.dtype)
        self.reference_depth = initialize_reference_depth(self.state[:, IDX_DEPTH], self.target_depth, self.config)
        self.prev_abs_depth_error = torch.abs(self.state[:, IDX_DEPTH] - self.reference_depth)
        self.success_counter = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.steps = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)
        self.timeout = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.success = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.depth_limit = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.unsafe_depth = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.invalid_state = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.done = torch.zeros((self.num_envs,), device=self.device, dtype=torch.bool)
        self.terminal_code = torch.zeros((self.num_envs,), device=self.device, dtype=torch.long)

    @property
    def observation_dim(self) -> int:
        return OBS_DIM

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def state_dim(self) -> int:
        return STATE_DIM

    @property
    def aim_depth(self) -> torch.Tensor:
        return self.target_depth

    def observation(self) -> torch.Tensor:
        return normalized_observation(self.state, self.reference_depth, self.target_depth, self.config)

    def _coerce_mask(self, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is None:
            return torch.ones((self.num_envs,), device=self.device, dtype=torch.bool)
        mask_tensor = torch.as_tensor(mask, device=self.device, dtype=torch.bool).reshape(-1)
        if mask_tensor.numel() != self.num_envs:
            raise ValueError("reset mask must have length num_envs")
        return mask_tensor

    def _coerce_target_depths(self, target_depths: Any, count: int) -> torch.Tensor:
        target_tensor = torch.as_tensor(target_depths, device=self.device, dtype=self.dtype).reshape(-1)
        if target_tensor.numel() == 1 and count > 1:
            target_tensor = target_tensor.expand(count)
        if target_tensor.numel() != count:
            raise ValueError("target_depths must be scalar or match the number of reset envs")
        return target_tensor

    def _coerce_initial_states(
        self,
        initial_states: Any,
        mask: torch.Tensor,
        count: int,
    ) -> torch.Tensor:
        state_tensor = torch.as_tensor(initial_states, device=self.device, dtype=self.dtype)
        if state_tensor.ndim == 1:
            if state_tensor.numel() != STATE_DIM:
                raise ValueError("initial_states must provide STATE_DIM values")
            return state_tensor.view(1, STATE_DIM).expand(count, STATE_DIM)

        if state_tensor.ndim != 2 or state_tensor.shape[1] != STATE_DIM:
            raise ValueError("initial_states must have shape [STATE_DIM], [count, STATE_DIM], or [num_envs, STATE_DIM]")

        if state_tensor.shape[0] == count:
            return state_tensor
        if state_tensor.shape[0] == 1:
            return state_tensor.expand(count, STATE_DIM)
        if state_tensor.shape[0] == self.num_envs:
            return state_tensor[mask]
        raise ValueError("initial_states must have shape [STATE_DIM], [count, STATE_DIM], or [num_envs, STATE_DIM]")

    def _coerce_actions(self, actions: Any) -> torch.Tensor:
        action_tensor = torch.as_tensor(actions, device=self.device, dtype=self.dtype)
        if action_tensor.ndim == 0:
            action_tensor = action_tensor.view(1, 1)
        elif action_tensor.ndim == 1:
            if action_tensor.numel() == self.num_envs:
                action_tensor = action_tensor.view(self.num_envs, 1)
            elif action_tensor.numel() == 1:
                action_tensor = action_tensor.view(1, 1).expand(self.num_envs, 1)
            else:
                raise ValueError("1D actions must have length 1 or num_envs")
        else:
            action_tensor = action_tensor.reshape(self.num_envs, 1)

        if action_tensor.shape != (self.num_envs, 1):
            raise ValueError("actions must reshape to [num_envs, 1]")
        return action_tensor.clamp(-1.0, 1.0)

    def reset(
        self,
        mask: Optional[torch.Tensor] = None,
        target_depths: Optional[Any] = None,
        initial_states: Optional[Any] = None,
    ) -> torch.Tensor:
        mask = self._coerce_mask(mask)
        count = int(mask.sum().item())
        if count == 0:
            return self.observation()

        if initial_states is None:
            self.state[mask] = default_reset_state(count, self.config, self.device, self.dtype)
        else:
            self.state[mask] = self._coerce_initial_states(initial_states, mask, count)
        self.prev_action[mask] = 0.0
        self.prev_stern[mask] = 0.0
        self.steps[mask] = 0
        self.success_counter[mask] = 0
        self.timeout[mask] = False
        self.success[mask] = False
        self.depth_limit[mask] = False
        self.unsafe_depth[mask] = False
        self.invalid_state[mask] = False
        self.done[mask] = False
        self.terminal_code[mask] = 0
        if target_depths is None:
            self.target_depth[mask] = sample_target_depth(count, self.config, self.device, self.dtype)
        else:
            self.target_depth[mask] = self._coerce_target_depths(target_depths, count)
        self.reference_depth[mask] = initialize_reference_depth(
            self.state[mask, IDX_DEPTH],
            self.target_depth[mask],
            self.config,
        )
        self.prev_abs_depth_error[mask] = torch.abs(self.state[mask, IDX_DEPTH] - self.reference_depth[mask])
        return self.observation()

    def step(self, actions) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        action_tensor = self._coerce_actions(actions)
        action_alpha = min(max(float(self.config.action_ema_alpha), 0.0), 1.0)
        prev_action_before_step = self.prev_action.clone()
        if action_alpha < 1.0:
            applied_action = action_alpha * action_tensor + (1.0 - action_alpha) * prev_action_before_step
            applied_action = applied_action.clamp(-1.0, 1.0)
        else:
            applied_action = action_tensor
        already_done = self.done.clone()
        active = ~already_done

        if active.any():
            prop, stern, rudder = actuation_from_action(
                applied_action[:, 0],
                self.config,
                current_depth=self.state[:, IDX_DEPTH],
                target_depth=self.reference_depth,
                prev_stern=self.prev_stern,
            )
            active_mask = active.nonzero(as_tuple=False).squeeze(-1)
            prev_stern_before_step = self.prev_stern.clone()
            self.state[active_mask] = armsauv_dynamic_six_dof_torch(
                self.state[active_mask],
                prop=prop[active_mask],
                stern=stern[active_mask],
                rudder=rudder[active_mask],
                dt=self.config.dt,
            )
            self.prev_stern[active_mask] = stern[active_mask]
            self.steps[active_mask] = self.steps[active_mask] + 1
        else:
            stern = self.prev_stern.clone()
            prev_stern_before_step = self.prev_stern.clone()

        next_reference_depth = self.reference_depth.clone()
        if active.any():
            next_reference_depth[active] = advance_reference_depth(
                self.reference_depth[active],
                self.target_depth[active],
                self.config,
            )
        reward, components = compute_depth_reward(
            self.state,
            self.target_depth,
            prev_action_before_step,
            applied_action,
            self.prev_abs_depth_error,
            self.success_counter,
            self.config,
            reference_depth=next_reference_depth,
            stern=stern,
            prev_stern=prev_stern_before_step,
        )
        reward = torch.where(already_done, torch.zeros_like(reward), reward)
        self.reference_depth = next_reference_depth
        self.prev_abs_depth_error = components["depth_error"].clone()
        self.success_counter = components["success_counter"].to(dtype=torch.long)
        self.prev_action = applied_action
        safety_depth = torch.minimum(
            torch.full_like(self.target_depth, float(self.config.depth_limit)),
            self.config.safety_depth_multiplier * self.target_depth,
        )
        self.timeout = self.steps >= self.config.max_steps
        self.success = components["success"].to(dtype=torch.bool)
        self.depth_limit = self.state[:, IDX_DEPTH] > (
            self.target_depth + float(self.config.failure_depth_margin)
        )
        self.unsafe_depth = (self.state[:, IDX_DEPTH] > safety_depth) | self.depth_limit
        self.invalid_state = torch.isnan(self.state).any(dim=1)
        self.done = already_done | self.success | self.timeout | self.unsafe_depth | self.invalid_state
        # Terminal events take precedence over a simultaneous time limit.
        self.terminal_code = torch.zeros_like(self.terminal_code)
        for flag, code in ((self.timeout, 3), (self.success, 1),
                           (self.unsafe_depth, 2), (self.invalid_state, 4)):
            self.terminal_code = torch.where(flag, code, self.terminal_code)
        info = components
        info["target_depth"] = self.target_depth.clone()
        info["reference_depth"] = self.reference_depth.clone()
        info["depth"] = self.state[:, IDX_DEPTH].clone()
        info["stern"] = self.prev_stern.clone()
        info["steps"] = self.steps.clone()
        info["success_hold"] = self.success.clone()
        info["depth_limit"] = self.depth_limit.clone()
        # A time limit ends the episode but still permits value bootstrapping.
        info["terminated"] = self.success | self.unsafe_depth | self.invalid_state
        info["truncated"] = self.timeout & ~info["terminated"]
        info["timeout"] = self.timeout.clone()
        info["unsafe_depth"] = self.unsafe_depth.clone()
        info["invalid_state"] = self.invalid_state.clone()
        info["safety_depth"] = safety_depth.clone()
        info["terminal_code"] = self.terminal_code.clone()
        info["already_done"] = already_done
        return self.observation(), reward, self.done.clone(), info
