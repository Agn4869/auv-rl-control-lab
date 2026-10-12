"""Portable ADRC baseline adapted from the field depth-control design.

This module contains only the controller mathematics. Hardware, sensor, serial,
MAVLink, and actuator drivers are intentionally outside the public package.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass
class ADRCConfig:
    """ADRC parameters in SI units unless a field name says otherwise."""

    b0: float = -1.589
    dt: float = 0.1
    td_r: float = 0.4
    td_sat: float = 0.1
    td_h: float = 0.2
    eso_h: float = 0.05
    beta01: float = 20.0
    beta02: float = 80.0
    beta03: float = 80.0
    nlsef_c: float = 0.1
    nlsef_r: float = 33.0
    nlsef_h: float = 0.35
    los_depth: float = 5.0
    desired_pitch_limit_deg: float = 25.0
    stern_limit_deg: float = 20.0


class ADRCController:
    """Stateful depth ADRC returning a normalized stern command in ``[-1, 1]``.

    The observer tracks pitch and pitch rate. ``b0`` and the sign of the returned
    action depend on the simulator's stern/pitch convention and must be checked
    against the selected dynamics model before comparing results.
    """

    def __init__(self, config: ADRCConfig | None = None) -> None:
        self.config = config or ADRCConfig()
        self.reset()

    def reset(self, *, depth: float = 0.0, pitch: float = 0.0) -> None:
        self._td_depth = float(depth)
        self._td_depth_rate = 0.0
        self._td_pitch = float(pitch)
        self._td_pitch_rate = 0.0
        self.z1 = float(pitch)
        self.z2 = 0.0
        self.z3 = 0.0
        self.last_action = 0.0

    @staticmethod
    def _sign(value: float) -> float:
        return 1.0 if value >= 0.0 else -1.0

    @classmethod
    def _fhan(cls, x1: float, x2: float, r: float, h: float) -> float:
        if r <= 0.0 or h <= 0.0:
            raise ValueError("ADRC tracking parameters r and h must be positive")
        d = r * h
        d0 = h * d
        y = x1 + h * x2
        a0 = math.sqrt(d * d + 8.0 * r * abs(y))
        if abs(y) > d0:
            a = x2 + 0.5 * (a0 - d) * cls._sign(y)
        else:
            a = x2 + y / h
        if abs(a) > d:
            return -r * cls._sign(a)
        return -r * a / d

    @staticmethod
    def _fal(error: float, alpha: float, delta: float) -> float:
        if delta <= 0.0:
            raise ValueError("ADRC fal delta must be positive")
        if abs(error) <= delta:
            return error / delta ** (1.0 - alpha)
        return abs(error) ** alpha * (1.0 if error >= 0.0 else -1.0)

    def _track(self, target: float, value: float, rate: float) -> tuple[float, float]:
        c = self.config
        error = value - target
        self._td_depth_rate += c.td_h * self._fhan(error, self._td_depth_rate, c.td_r, c.td_h * 3.0)
        depth_rate = max(-c.td_sat, min(c.td_sat, self._td_depth_rate))
        self._td_depth += depth_rate * c.td_h
        return self._td_depth, depth_rate

    def _track_pitch(self, target: float) -> tuple[float, float]:
        c = self.config
        error = self._td_pitch - target
        self._td_pitch_rate += c.td_h * self._fhan(error, self._td_pitch_rate, c.td_r, c.td_h * 3.0)
        self._td_pitch_rate = max(-c.td_sat, min(c.td_sat, self._td_pitch_rate))
        self._td_pitch += self._td_pitch_rate * c.td_h
        return self._td_pitch, self._td_pitch_rate

    def _eso(self, pitch: float, action: float) -> None:
        c = self.config
        error = self.z1 - pitch
        self.z3 += -c.beta03 * self._fal(error, 0.25, c.eso_h) * c.eso_h
        self.z2 += (self.z3 + c.b0 * action - c.beta02 * self._fal(error, 0.5, c.eso_h)) * c.eso_h
        self.z1 += (self.z2 - c.beta01 * error) * c.eso_h

    def step(
        self,
        *,
        target_depth: float,
        depth: float,
        pitch: float,
        pitch_rate: float,
    ) -> float:
        """Return the next normalized stern command.

        ``depth`` and ``target_depth`` are meters; ``pitch`` and ``pitch_rate``
        are radians and radians/second. ``pitch_rate`` is accepted explicitly
        for API symmetry and diagnostics; the ESO estimates the rate used by the
        nonlinear feedback law.
        """

        del pitch_rate
        c = self.config
        _, _ = self._track(float(target_depth), float(depth), 0.0)
        desired_pitch = math.atan2(float(depth) - float(target_depth), max(c.los_depth, 1e-6))
        desired_pitch = max(
            -math.radians(c.desired_pitch_limit_deg),
            min(math.radians(c.desired_pitch_limit_deg), desired_pitch),
        )
        desired_pitch, desired_pitch_rate = self._track_pitch(desired_pitch)
        self._eso(float(pitch), self.last_action)

        pitch_error = desired_pitch - self.z1
        rate_error = desired_pitch_rate - self.z2
        u0 = self._fhan(pitch_error, c.nlsef_c * rate_error, c.nlsef_r, c.nlsef_h)
        if abs(c.b0) <= 1e-12:
            raise ValueError("ADRC b0 must be non-zero")
        stern_angle = u0 - self.z3 / c.b0
        limit = math.radians(c.stern_limit_deg)
        stern_angle = max(-limit, min(limit, stern_angle))
        self.last_action = stern_angle / max(limit, 1e-12)
        return self.last_action

    @property
    def disturbance_estimate(self) -> float:
        return float(self.z3)


__all__ = ["ADRCConfig", "ADRCController"]
