"""Small normalized PD controller used for baseline and demonstration rollouts."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PDConfig:
    depth_gain: float = 1.6
    pitch_gain: float = 4.0
    pitch_rate_gain: float = 1.0
    stern_limit: float = 1.0


class PDController:
    """Map depth, pitch, and pitch-rate errors to a normalized stern command."""

    def __init__(self, config: PDConfig | None = None) -> None:
        self.config = config or PDConfig()

    def reset(self) -> None:
        return None

    def step(
        self,
        *,
        target_depth: float,
        depth: float,
        pitch: float,
        pitch_rate: float,
    ) -> float:
        c = self.config
        depth_error = float(target_depth) - float(depth)
        action = (
            c.depth_gain * depth_error
            - c.pitch_gain * float(pitch)
            - c.pitch_rate_gain * float(pitch_rate)
        )
        limit = max(abs(float(c.stern_limit)), 1e-12)
        return max(-1.0, min(1.0, action / limit))


__all__ = ["PDConfig", "PDController"]
