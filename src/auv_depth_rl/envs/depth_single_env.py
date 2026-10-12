from __future__ import annotations

from typing import Any, Optional

import torch

try:
    from .depth_vector_env import DepthVectorEnv
    from .utils import DepthEnvConfig
except ImportError:
    from depth_vector_env import DepthVectorEnv
    from utils import DepthEnvConfig


class DepthSingleEnv:
    max_action = 1.0

    def __init__(self, config: Optional[DepthEnvConfig] = None, device: str = "cpu") -> None:
        self._vec_env = DepthVectorEnv(num_envs=1, config=config, device=device)

    @property
    def observation_dim(self) -> int:
        return self._vec_env.observation_dim

    @property
    def action_dim(self) -> int:
        return self._vec_env.action_dim

    @property
    def state_dim(self) -> int:
        return self._vec_env.state_dim

    @property
    def config(self) -> DepthEnvConfig:
        return self._vec_env.config

    @property
    def device(self) -> torch.device:
        return self._vec_env.device

    @property
    def dtype(self) -> torch.dtype:
        return self._vec_env.dtype

    @property
    def state(self) -> torch.Tensor:
        return self._vec_env.state[0]

    @property
    def target_depth(self) -> torch.Tensor:
        return self._vec_env.target_depth[0]

    @property
    def reference_depth(self) -> torch.Tensor:
        return self._vec_env.reference_depth[0]

    @property
    def aim_depth(self) -> float:
        return float(self._vec_env.target_depth[0].item())

    @property
    def depth(self) -> float:
        return float(self._vec_env.state[0, 2].item())

    @property
    def safety_depth(self) -> float:
        safety_depth = torch.minimum(
            torch.as_tensor(float(self.config.depth_limit), device=self.device, dtype=self.dtype),
            self.config.safety_depth_multiplier * self._vec_env.target_depth[0],
        )
        return float(safety_depth.item())

    @property
    def steps(self) -> int:
        return int(self._vec_env.steps[0].item())

    @property
    def done(self) -> bool:
        return bool(self._vec_env.done[0].item())

    def observation(self) -> torch.Tensor:
        return self._vec_env.observation()[0]

    def reset(self, target_depth: Optional[float] = None, initial_state: Optional[Any] = None) -> torch.Tensor:
        obs = self._vec_env.reset(target_depths=target_depth, initial_states=initial_state)
        return obs[0]

    def step(self, action: Any) -> tuple[torch.Tensor, float, bool, dict[str, float | bool]]:
        obs, reward, done, info = self._vec_env.step(action)
        scalar_info: dict[str, float | bool] = {}
        for key, value in info.items():
            scalar = value[0]
            if scalar.dtype == torch.bool:
                scalar_info[key] = bool(scalar.item())
            else:
                scalar_info[key] = float(scalar.item())
        return obs[0], float(reward[0].item()), bool(done[0].item()), scalar_info
