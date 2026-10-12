from __future__ import annotations

import copy
from collections import deque
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def resolve_device(device: Optional[Any] = None) -> torch.device:
    if device is None or str(device).lower() == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _torch_load_compat(path: Any, *, map_location: Any) -> Any:
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # pragma: no cover - older torch versions
        return torch.load(path, map_location=map_location)


def _ensure_action_scale(value: Any, action_dim: int) -> np.ndarray:
    array = np.asarray(value, dtype=np.float32).reshape(-1)
    if array.size == 1:
        return np.full((action_dim,), float(array.item()), dtype=np.float32)
    if array.size != action_dim:
        raise ValueError(
            "expected action scale with {} entries, got {}".format(
                action_dim, array.size
            )
        )
    return array.astype(np.float32, copy=False)


def _clamp_actions(actions: torch.Tensor, limit: torch.Tensor) -> torch.Tensor:
    return torch.maximum(torch.minimum(actions, limit), -limit)


class ReplayBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_size: int = int(2e5),
        device: Optional[Any] = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.max_size = int(max_size)
        self.device = resolve_device(device)

        self.ptr = 0
        self.size = 0

        self.state = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.action = np.zeros((self.max_size, self.action_dim), dtype=np.float32)
        self.next_state = np.zeros((self.max_size, self.state_dim), dtype=np.float32)
        self.reward = np.zeros((self.max_size, 1), dtype=np.float32)
        self.not_done = np.zeros((self.max_size, 1), dtype=np.float32)

    def __len__(self) -> int:
        return self.size

    def _resize(self, new_max_size: int) -> None:
        new_max_size = int(new_max_size)
        if new_max_size <= self.max_size:
            return

        state = np.zeros((new_max_size, self.state_dim), dtype=np.float32)
        action = np.zeros((new_max_size, self.action_dim), dtype=np.float32)
        next_state = np.zeros((new_max_size, self.state_dim), dtype=np.float32)
        reward = np.zeros((new_max_size, 1), dtype=np.float32)
        not_done = np.zeros((new_max_size, 1), dtype=np.float32)

        if self.size > 0:
            state[: self.size] = self.state[: self.size]
            action[: self.size] = self.action[: self.size]
            next_state[: self.size] = self.next_state[: self.size]
            reward[: self.size] = self.reward[: self.size]
            not_done[: self.size] = self.not_done[: self.size]

        self.max_size = new_max_size
        self.state = state
        self.action = action
        self.next_state = next_state
        self.reward = reward
        self.not_done = not_done

    def add(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        reward: float,
        done: float,
    ) -> None:
        self.state[self.ptr] = np.asarray(state, dtype=np.float32).reshape(-1)
        self.action[self.ptr] = np.asarray(action, dtype=np.float32).reshape(-1)
        self.next_state[self.ptr] = np.asarray(next_state, dtype=np.float32).reshape(-1)
        self.reward[self.ptr] = float(reward)
        self.not_done[self.ptr] = 1.0 - float(done)

        self.ptr = (self.ptr + 1) % self.max_size
        self.size = min(self.size + 1, self.max_size)

    def add_batch(
        self,
        state: Any,
        action: Any,
        next_state: Any,
        reward: Any,
        done: Any,
    ) -> None:
        state_array = np.asarray(state, dtype=np.float32)
        action_array = np.asarray(action, dtype=np.float32)
        next_state_array = np.asarray(next_state, dtype=np.float32)
        reward_array = np.asarray(reward, dtype=np.float32).reshape(-1)
        done_array = np.asarray(done, dtype=np.float32).reshape(-1)
        for idx in range(state_array.shape[0]):
            self.add(
                state_array[idx],
                action_array[idx],
                next_state_array[idx],
                float(reward_array[idx]),
                float(done_array[idx]),
            )

    def sample(self, batch_size: int):
        indices = np.random.randint(0, self.size, size=int(batch_size))
        return (
            torch.as_tensor(self.state[indices], device=self.device),
            torch.as_tensor(self.action[indices], device=self.device),
            torch.as_tensor(self.next_state[indices], device=self.device),
            torch.as_tensor(self.reward[indices], device=self.device),
            torch.as_tensor(self.not_done[indices], device=self.device),
        )

    def state_dict(self) -> Dict[str, Any]:
        used = slice(0, self.size)
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "max_size": self.max_size,
            "ptr": self.ptr,
            "size": self.size,
            "state": self.state[used].copy(),
            "action": self.action[used].copy(),
            "next_state": self.next_state[used].copy(),
            "reward": self.reward[used].copy(),
            "not_done": self.not_done[used].copy(),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        size = int(payload.get("size", 0))
        max_size = int(payload.get("max_size", max(size, self.max_size)))
        self._resize(max_size)

        self.ptr = int(payload.get("ptr", size % self.max_size))
        self.size = size

        self.state.fill(0.0)
        self.action.fill(0.0)
        self.next_state.fill(0.0)
        self.reward.fill(0.0)
        self.not_done.fill(0.0)

        if size == 0:
            return

        self.state[:size] = np.asarray(payload["state"], dtype=np.float32)
        self.action[:size] = np.asarray(payload["action"], dtype=np.float32)
        self.next_state[:size] = np.asarray(payload["next_state"], dtype=np.float32)
        self.reward[:size] = np.asarray(payload["reward"], dtype=np.float32)
        self.not_done[:size] = np.asarray(payload["not_done"], dtype=np.float32)


class EliteEpisodeBuffer:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_episodes: int = 16,
        top_k: int = 8,
        max_transitions: int = 4000,
        max_target_overshoot: float = 0.35,
        max_final_error: float = 0.6,
        device: Optional[Any] = None,
    ) -> None:
        self.state_dim = int(state_dim)
        self.action_dim = int(action_dim)
        self.max_episodes = max(1, int(max_episodes))
        self.top_k = max(1, int(top_k))
        self.max_transitions = max(1, int(max_transitions))
        self.max_target_overshoot = max(0.0, float(max_target_overshoot))
        self.max_final_error = max(0.0, float(max_final_error))
        self.device = resolve_device(device)
        self.episodes: list[dict[str, Any]] = []
        self.state = np.zeros((0, self.state_dim), dtype=np.float32)
        self.action = np.zeros((0, self.action_dim), dtype=np.float32)
        self.weight = np.zeros((0,), dtype=np.float32)

    def _target_overshoot(self, row: Mapping[str, Any]) -> float:
        return max(0.0, float(row["max_depth"]) - float(row["aim_depth"]))

    def _final_error(self, row: Mapping[str, Any]) -> float:
        return abs(float(row["final_depth"]) - float(row["aim_depth"]))

    def compute_score(self, row: Mapping[str, Any]) -> float:
        target_overshoot = self._target_overshoot(row)
        final_error = self._final_error(row)
        return (
            float(row["avg_reward"])
            + 2.5 * float(row["success"])
            + 0.20 * float(row["reward_success_bonus_sum"])
            + 0.10 * float(row["success_band_steps"])
            - 0.80 * target_overshoot
            - 0.35 * final_error
            - 0.05 * float(row["avg_abs_pitch_deg"])
        )

    def _qualify_reason(self, row: Mapping[str, Any], score: float) -> str:
        if int(row["success"]) > 0:
            return "success"

        target_overshoot = self._target_overshoot(row)
        final_error = self._final_error(row)
        if target_overshoot <= self.max_target_overshoot and final_error <= self.max_final_error:
            return "stable"

        if len(self.episodes) < self.top_k:
            return "topk"

        top_scores = sorted((episode["score"] for episode in self.episodes), reverse=True)[: self.top_k]
        if top_scores and score >= top_scores[-1]:
            return "topk"
        return ""

    def _reason_priority(self, reason: str) -> int:
        if reason == "success":
            return 4
        if reason == "pd_near":
            return 3
        if reason == "pd_mid":
            return 2
        return 1

    def _rebuild_flat_arrays(self) -> None:
        if not self.episodes:
            self.state = np.zeros((0, self.state_dim), dtype=np.float32)
            self.action = np.zeros((0, self.action_dim), dtype=np.float32)
            self.weight = np.zeros((0,), dtype=np.float32)
            return

        states = [episode["state"] for episode in self.episodes if len(episode["state"])]
        actions = [episode["action"] for episode in self.episodes if len(episode["action"])]
        weights = [episode["weight"] for episode in self.episodes if len(episode["state"])]
        if not states or not actions or not weights:
            self.state = np.zeros((0, self.state_dim), dtype=np.float32)
            self.action = np.zeros((0, self.action_dim), dtype=np.float32)
            self.weight = np.zeros((0,), dtype=np.float32)
            return

        self.state = np.concatenate(states, axis=0).astype(np.float32, copy=False)
        self.action = np.concatenate(actions, axis=0).astype(np.float32, copy=False)
        self.weight = np.concatenate(weights, axis=0).astype(np.float32, copy=False)
        self.weight = np.clip(self.weight, a_min=1e-6, a_max=None)

    def _trim(self) -> None:
        self.episodes.sort(
            key=lambda episode: (
                episode["priority"],
                episode["score"],
                episode["row"]["avg_reward"],
            ),
            reverse=True,
        )
        self.episodes = self.episodes[: self.max_episodes]

        while self.episodes and sum(len(episode["state"]) for episode in self.episodes) > self.max_transitions:
            self.episodes.pop()

        self._rebuild_flat_arrays()

    def maybe_add_episode(
        self,
        states: list[np.ndarray],
        actions: list[np.ndarray],
        row: Mapping[str, Any],
        *,
        guarded_mode: bool = False,
        guarded_topk_min_depth: float = 2.3,
        guarded_topk_max_depth: float = 3.1,
        guarded_topk_max_overshoot: float = 0.35,
        guarded_topk_tail_error_max: float = 0.9,
        guarded_topk_tail_progress_min: float = -0.005,
        pre_success_mode: bool = False,
        pre_success_mid_depth: float = 1.0,
        pre_success_far_progress_min: float = 0.012,
        pre_success_min_progress: float = 0.0,
        transition_weights: Optional[np.ndarray] = None,
        force_reason: str = "",
    ) -> tuple[bool, str]:
        if not states or not actions:
            return False, ""

        score = self.compute_score(row)
        reason = str(force_reason)
        if not reason:
            reason = self._qualify_reason(row, score)
            if not reason:
                return False, ""

        if pre_success_mode and reason == "topk":
            max_depth = float(row["max_depth"])
            avg_progress = float(row["avg_reward_progress"])
            target_overshoot = self._target_overshoot(row)
            if target_overshoot > self.max_target_overshoot or avg_progress < float(pre_success_min_progress):
                return False, "pre_success_reject_topk"
            if max_depth < float(pre_success_mid_depth) and avg_progress < float(pre_success_far_progress_min):
                return False, "pre_success_reject_topk"
            reason = "pre_success_progress"

        if guarded_mode and reason == "topk":
            final_depth = float(row["final_depth"])
            target_overshoot = self._target_overshoot(row)
            if (
                final_depth < float(guarded_topk_min_depth)
                or final_depth > float(guarded_topk_max_depth)
                or target_overshoot > float(guarded_topk_max_overshoot)
                or float(row.get("tail_avg_abs_depth_error", float("inf"))) > float(guarded_topk_tail_error_max)
                or float(row.get("tail_avg_reward_progress", float("-inf"))) < float(guarded_topk_tail_progress_min)
            ):
                return False, "guard_reject_topk"

        episode_state = np.asarray(states, dtype=np.float32).reshape(-1, self.state_dim)
        episode_action = np.asarray(actions, dtype=np.float32).reshape(-1, self.action_dim)
        if transition_weights is None:
            episode_weight = np.ones((len(episode_state),), dtype=np.float32)
        else:
            episode_weight = np.asarray(transition_weights, dtype=np.float32).reshape(-1)
            if len(episode_weight) != len(episode_state):
                raise ValueError("transition_weights must match episode length")
            episode_weight = np.clip(episode_weight, a_min=1e-6, a_max=None)

        episode = {
            "state": episode_state,
            "action": episode_action,
            "weight": episode_weight,
            "row": dict(row),
            "score": float(score),
            "reason": reason,
            "priority": self._reason_priority(reason),
        }
        self.episodes.append(episode)
        self._trim()
        return True, reason

    def can_sample(self) -> bool:
        return len(self.state) > 0

    def sample(self, batch_size: int) -> tuple[torch.Tensor, torch.Tensor] | None:
        if not self.can_sample():
            return None
        batch_size = min(int(batch_size), len(self.state))
        if len(self.weight) == len(self.state) and np.isfinite(self.weight).all() and float(self.weight.sum()) > 0.0:
            probabilities = self.weight / self.weight.sum()
            indices = np.random.choice(len(self.state), size=batch_size, replace=True, p=probabilities)
        else:
            indices = np.random.randint(0, len(self.state), size=batch_size)
        return (
            torch.as_tensor(self.state[indices], device=self.device),
            torch.as_tensor(self.action[indices], device=self.device),
        )

    @property
    def num_episodes(self) -> int:
        return len(self.episodes)

    @property
    def num_transitions(self) -> int:
        return len(self.state)

    def state_dict(self) -> Dict[str, Any]:
        serialized_episodes = []
        for episode in self.episodes:
            serialized_episodes.append(
                {
                    "state": episode["state"].copy(),
                    "action": episode["action"].copy(),
                    "weight": episode["weight"].copy(),
                    "row": dict(episode["row"]),
                    "score": float(episode["score"]),
                    "reason": str(episode["reason"]),
                    "priority": int(episode["priority"]),
                }
            )
        return {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "max_episodes": self.max_episodes,
            "top_k": self.top_k,
            "max_transitions": self.max_transitions,
            "max_target_overshoot": self.max_target_overshoot,
            "max_final_error": self.max_final_error,
            "episodes": serialized_episodes,
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        self.episodes = []
        for episode in payload.get("episodes", []):
            self.episodes.append(
                {
                    "state": np.asarray(episode["state"], dtype=np.float32).reshape(-1, self.state_dim),
                    "action": np.asarray(episode["action"], dtype=np.float32).reshape(-1, self.action_dim),
                    "weight": np.asarray(
                        episode.get(
                            "weight",
                            np.ones((len(np.asarray(episode["state"]).reshape(-1, self.state_dim)),), dtype=np.float32),
                        ),
                        dtype=np.float32,
                    ).reshape(-1),
                    "row": dict(episode["row"]),
                    "score": float(episode["score"]),
                    "reason": str(episode["reason"]),
                    "priority": int(episode["priority"]),
                }
            )
        self._trim()


class AdaptiveBCController:
    def __init__(
        self,
        lambda_init: float = 0.2,
        lambda_min: float = 0.02,
        lambda_max: float = 0.5,
        up_factor: float = 1.12,
        down_factor: float = 0.96,
        window: int = 5,
        tolerance: float = 0.05,
    ) -> None:
        self.lambda_min = float(lambda_min)
        self.lambda_max = float(lambda_max)
        self.lambda_init = self._clamp(lambda_init)
        self.lambda_value = self.lambda_init
        self.up_factor = float(up_factor)
        self.down_factor = float(down_factor)
        self.window = max(2, int(window))
        self.tolerance = float(tolerance)
        self.recent_scores: deque[float] = deque(maxlen=self.window * 2)
        self.degrade_streak = 0
        self.last_trend = "hold"

    def _clamp(self, value: float) -> float:
        return max(self.lambda_min, min(self.lambda_max, float(value)))

    def update(
        self,
        score: float,
        *,
        allow_decrease: bool = True,
        force_increase: bool = False,
    ) -> Dict[str, Any]:
        self.recent_scores.append(float(score))
        trend = "hold"
        prev_mean = None
        curr_mean = None
        delta = 0.0

        if len(self.recent_scores) >= self.window * 2:
            recent = list(self.recent_scores)
            prev_mean = float(np.mean(recent[-2 * self.window : -self.window]))
            curr_mean = float(np.mean(recent[-self.window :]))
            delta = curr_mean - prev_mean
            if force_increase or delta < -self.tolerance:
                self.lambda_value = self._clamp(self.lambda_value * self.up_factor)
                self.degrade_streak += 1
                trend = "worse"
            elif delta > self.tolerance and allow_decrease:
                self.lambda_value = self._clamp(self.lambda_value * self.down_factor)
                self.degrade_streak = 0
                trend = "better"
            elif delta > self.tolerance:
                self.degrade_streak = 0
                trend = "guard_hold"
            else:
                self.degrade_streak = 0

        self.last_trend = trend
        return {
            "lambda_bc": self.lambda_value,
            "trend": trend,
            "degrade_streak": self.degrade_streak,
            "prev_mean": prev_mean,
            "curr_mean": curr_mean,
            "delta": delta,
        }

    def reset_after_rollback(self, relax_factor: float = 0.85) -> float:
        relax_factor = max(0.0, min(1.0, float(relax_factor)))
        self.lambda_value = self._clamp(max(self.lambda_init, self.lambda_value * relax_factor))
        self.degrade_streak = 0
        self.recent_scores.clear()
        self.last_trend = "rollback"
        return self.lambda_value

    def ensure_at_least(self, value: float) -> float:
        self.lambda_value = self._clamp(max(self.lambda_value, float(value)))
        return self.lambda_value

    def state_dict(self) -> Dict[str, Any]:
        return {
            "lambda_min": float(self.lambda_min),
            "lambda_max": float(self.lambda_max),
            "lambda_init": float(self.lambda_init),
            "lambda_value": float(self.lambda_value),
            "up_factor": float(self.up_factor),
            "down_factor": float(self.down_factor),
            "window": int(self.window),
            "tolerance": float(self.tolerance),
            "recent_scores": list(self.recent_scores),
            "degrade_streak": int(self.degrade_streak),
            "last_trend": str(self.last_trend),
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        self.lambda_min = float(payload.get("lambda_min", self.lambda_min))
        self.lambda_max = float(payload.get("lambda_max", self.lambda_max))
        self.lambda_init = self._clamp(float(payload.get("lambda_init", self.lambda_init)))
        self.lambda_value = self._clamp(float(payload.get("lambda_value", self.lambda_value)))
        self.up_factor = float(payload.get("up_factor", self.up_factor))
        self.down_factor = float(payload.get("down_factor", self.down_factor))
        self.window = max(2, int(payload.get("window", self.window)))
        self.tolerance = float(payload.get("tolerance", self.tolerance))
        self.recent_scores = deque(
            [float(score) for score in payload.get("recent_scores", [])],
            maxlen=self.window * 2,
        )
        self.degrade_streak = int(payload.get("degrade_streak", 0))
        self.last_trend = str(payload.get("last_trend", self.last_trend))


class Critic(nn.Module):
    def __init__(self, state_dim: int, action_dim: int) -> None:
        super().__init__()

        self.q1_l1 = nn.Linear(state_dim + action_dim, 256)
        self.q1_l2 = nn.Linear(256, 256)
        self.q1_l3 = nn.Linear(256, 1)

        self.q2_l1 = nn.Linear(state_dim + action_dim, 256)
        self.q2_l2 = nn.Linear(256, 256)
        self.q2_l3 = nn.Linear(256, 1)

    def forward(self, state: torch.Tensor, action: torch.Tensor):
        sa = torch.cat([state, action], dim=1)

        q1 = F.relu(self.q1_l1(sa))
        q1 = F.relu(self.q1_l2(q1))
        q1 = self.q1_l3(q1)

        q2 = F.relu(self.q2_l1(sa))
        q2 = F.relu(self.q2_l2(q2))
        q2 = self.q2_l3(q2)
        return q1, q2

    def q1(self, state: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        sa = torch.cat([state, action], dim=1)
        q1 = F.relu(self.q1_l1(sa))
        q1 = F.relu(self.q1_l2(q1))
        return self.q1_l3(q1)


class Actor(nn.Module):
    def __init__(self, state_dim: int, action_dim: int, max_action: Any) -> None:
        super().__init__()
        scale = _ensure_action_scale(max_action, action_dim)
        self.register_buffer("action_scale", torch.as_tensor(scale, dtype=torch.float32))

        self.l1 = nn.Linear(state_dim, 256)
        self.l2 = nn.Linear(256, 256)
        self.l3 = nn.Linear(256, action_dim)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        action = F.relu(self.l1(state))
        action = F.relu(self.l2(action))
        action = torch.tanh(self.l3(action))
        return action * self.action_scale


class TD3:
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        max_action: Any,
        discount: float = 0.99,
        tau: float = 0.005,
        policy_noise: Any = 0.2,
        noise_clip: Any = 0.2,
        policy_freq: int = 2,
        actor_lr: float = 3e-4,
        critic_lr: float = 3e-4,
        device: Optional[Any] = None,
    ) -> None:
        self.device = resolve_device(device)
        self.action_dim = int(action_dim)

        self.max_action = _ensure_action_scale(max_action, self.action_dim)
        self.policy_noise = _ensure_action_scale(policy_noise, self.action_dim)
        self.noise_clip = _ensure_action_scale(noise_clip, self.action_dim)

        self.max_action_tensor = torch.as_tensor(
            self.max_action, dtype=torch.float32, device=self.device
        ).view(1, -1)
        self.policy_noise_tensor = torch.as_tensor(
            self.policy_noise, dtype=torch.float32, device=self.device
        ).view(1, -1)
        self.noise_clip_tensor = torch.as_tensor(
            self.noise_clip, dtype=torch.float32, device=self.device
        ).view(1, -1)

        self.actor = Actor(state_dim, action_dim, self.max_action).to(self.device)
        self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=actor_lr)

        self.critic = Critic(state_dim, action_dim).to(self.device)
        self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=critic_lr)

        self.discount = float(discount)
        self.tau = float(tau)
        self.policy_freq = int(policy_freq)
        self.total_it = 0
        self.lambda_bc = 0.0
        self.last_train_stats: Dict[str, Any] = {
            "critic_loss": 0.0,
            "actor_td3_loss": 0.0,
            "actor_bc_loss": 0.0,
            "actor_total_loss": 0.0,
            "lambda_bc": 0.0,
            "target_q_mean": 0.0,
            "actor_updated": False,
            "total_it": 0,
        }

    def _restore_config(self, config: Mapping[str, Any]) -> None:
        self.discount = float(config.get("discount", self.discount))
        self.tau = float(config.get("tau", self.tau))
        self.policy_freq = int(config.get("policy_freq", self.policy_freq))
        self.max_action = _ensure_action_scale(config.get("max_action", self.max_action), self.action_dim)
        self.policy_noise = _ensure_action_scale(config.get("policy_noise", self.policy_noise), self.action_dim)
        self.noise_clip = _ensure_action_scale(config.get("noise_clip", self.noise_clip), self.action_dim)
        self.max_action_tensor = torch.as_tensor(
            self.max_action, dtype=torch.float32, device=self.device
        ).view(1, -1)
        self.policy_noise_tensor = torch.as_tensor(
            self.policy_noise, dtype=torch.float32, device=self.device
        ).view(1, -1)
        self.noise_clip_tensor = torch.as_tensor(
            self.noise_clip, dtype=torch.float32, device=self.device
        ).view(1, -1)

    def select_action(self, state: Any) -> np.ndarray:
        state_array = np.asarray(state, dtype=np.float32)
        squeeze = state_array.ndim == 1
        if squeeze:
            state_array = state_array.reshape(1, -1)
        state_tensor = torch.as_tensor(state_array, device=self.device)
        with torch.no_grad():
            action = self.actor(state_tensor)
        action_array = action.cpu().numpy()
        if squeeze:
            return action_array.reshape(-1)
        return action_array

    def set_lambda_bc(self, value: float) -> None:
        self.lambda_bc = max(0.0, float(value))

    def current_learning_rates(self) -> Dict[str, float]:
        return {
            "actor_lr": float(self.actor_optimizer.param_groups[0]["lr"]),
            "critic_lr": float(self.critic_optimizer.param_groups[0]["lr"]),
        }

    def scale_learning_rates(self, factor: float) -> Dict[str, float]:
        factor = max(0.0, float(factor))
        for optimizer in (self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group["lr"] = float(group["lr"]) * factor
        return self.current_learning_rates()

    def train_step(
        self,
        replay_buffer: ReplayBuffer,
        batch_size: int = 256,
        elite_buffer: EliteEpisodeBuffer | None = None,
    ) -> Dict[str, Any]:
        if len(replay_buffer) < batch_size:
            raise ValueError(
                "replay buffer has {} samples, requires at least {}".format(
                    len(replay_buffer), batch_size
                )
            )

        self.total_it += 1
        state, action, next_state, reward, not_done = replay_buffer.sample(batch_size)

        with torch.no_grad():
            noise = torch.randn_like(action) * self.policy_noise_tensor
            noise = _clamp_actions(noise, self.noise_clip_tensor)
            next_action = self.actor_target(next_state) + noise
            next_action = _clamp_actions(next_action, self.max_action_tensor)

            target_q1, target_q2 = self.critic_target(next_state, next_action)
            target_q = torch.minimum(target_q1, target_q2)
            target_q = reward + not_done * self.discount * target_q

        current_q1, current_q2 = self.critic(state, action)
        critic_loss = F.mse_loss(current_q1, target_q) + F.mse_loss(current_q2, target_q)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()

        actor_loss_value = None
        actor_td3_loss_value = 0.0
        actor_bc_loss_value = 0.0
        actor_total_loss_value = 0.0
        actor_updated = False
        if self.total_it % self.policy_freq == 0:
            actor_td3_loss = -self.critic.q1(state, self.actor(state)).mean()
            actor_bc_loss = torch.zeros((), device=self.device)
            if elite_buffer is not None and elite_buffer.can_sample() and self.lambda_bc > 0.0:
                elite_sample = elite_buffer.sample(batch_size)
                if elite_sample is not None:
                    elite_state, elite_action = elite_sample
                    actor_bc_loss = F.mse_loss(self.actor(elite_state), elite_action)
            actor_loss = actor_td3_loss + self.lambda_bc * actor_bc_loss

            self.actor_optimizer.zero_grad()
            actor_loss.backward()
            self.actor_optimizer.step()

            for param, target_param in zip(
                self.critic.parameters(), self.critic_target.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

            for param, target_param in zip(
                self.actor.parameters(), self.actor_target.parameters()
            ):
                target_param.data.copy_(
                    self.tau * param.data + (1.0 - self.tau) * target_param.data
                )

            actor_loss_value = float(actor_loss.item())
            actor_td3_loss_value = float(actor_td3_loss.item())
            actor_bc_loss_value = float(actor_bc_loss.item())
            actor_total_loss_value = float(actor_loss.item())
            actor_updated = True

        stats = {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": actor_loss_value,
            "actor_td3_loss": actor_td3_loss_value,
            "actor_bc_loss": actor_bc_loss_value,
            "actor_total_loss": actor_total_loss_value,
            "lambda_bc": float(self.lambda_bc),
            "target_q_mean": float(target_q.mean().item()),
            "actor_updated": actor_updated,
            "total_it": self.total_it,
        }
        self.last_train_stats = stats
        return stats

    def state_dict(self) -> Dict[str, Any]:
        return {
            "actor": self.actor.state_dict(),
            "actor_target": self.actor_target.state_dict(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic": self.critic.state_dict(),
            "critic_target": self.critic_target.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "total_it": self.total_it,
            "config": {
                "discount": self.discount,
                "tau": self.tau,
                "policy_freq": self.policy_freq,
                "max_action": self.max_action.copy(),
                "policy_noise": self.policy_noise.copy(),
                "noise_clip": self.noise_clip.copy(),
            },
        }

    def load_state_dict(self, payload: Mapping[str, Any]) -> None:
        if "config" in payload:
            self._restore_config(payload["config"])
        self.actor.load_state_dict(payload["actor"])
        if "actor_target" in payload:
            self.actor_target.load_state_dict(payload["actor_target"])
        else:
            self.actor_target = copy.deepcopy(self.actor)
        self.actor_optimizer.load_state_dict(payload["actor_optimizer"])

        self.critic.load_state_dict(payload["critic"])
        if "critic_target" in payload:
            self.critic_target.load_state_dict(payload["critic_target"])
        else:
            self.critic_target = copy.deepcopy(self.critic)
        self.critic_optimizer.load_state_dict(payload["critic_optimizer"])

        self.total_it = int(payload.get("total_it", 0))

    def save(self, prefix: Any) -> None:
        prefix_path = Path(prefix)
        prefix_path.parent.mkdir(parents=True, exist_ok=True)

        torch.save(self.critic.state_dict(), str(prefix_path) + "_critic.pt")
        torch.save(
            self.critic_optimizer.state_dict(),
            str(prefix_path) + "_critic_optimizer.pt",
        )
        torch.save(self.actor.state_dict(), str(prefix_path) + "_actor.pt")
        torch.save(
            self.actor_optimizer.state_dict(),
            str(prefix_path) + "_actor_optimizer.pt",
        )
        torch.save(
            {
                "total_it": self.total_it,
                "max_action": self.max_action,
                "policy_noise": self.policy_noise,
                "noise_clip": self.noise_clip,
                "discount": self.discount,
                "tau": self.tau,
                "policy_freq": self.policy_freq,
            },
            str(prefix_path) + "_meta.pt",
        )

    def load(self, prefix: Any) -> None:
        prefix_path = Path(prefix)

        self.critic.load_state_dict(
            _torch_load_compat(str(prefix_path) + "_critic.pt", map_location=self.device)
        )
        self.critic_optimizer.load_state_dict(
            _torch_load_compat(
                str(prefix_path) + "_critic_optimizer.pt",
                map_location=self.device,
            )
        )
        self.critic_target = copy.deepcopy(self.critic)

        self.actor.load_state_dict(
            _torch_load_compat(str(prefix_path) + "_actor.pt", map_location=self.device)
        )
        self.actor_optimizer.load_state_dict(
            _torch_load_compat(
                str(prefix_path) + "_actor_optimizer.pt",
                map_location=self.device,
            )
        )
        self.actor_target = copy.deepcopy(self.actor)

        meta_path = Path(str(prefix_path) + "_meta.pt")
        if meta_path.exists():
            payload = _torch_load_compat(meta_path, map_location=self.device)
            self._restore_config(payload)
            self.total_it = int(payload.get("total_it", 0))


TD3_2 = TD3


def save_checkpoint(
    path: Any,
    policy: TD3,
    replay_buffer: Optional[ReplayBuffer] = None,
    extra_state: Optional[Mapping[str, Any]] = None,
) -> Path:
    checkpoint_path = Path(path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "policy": policy.state_dict(),
        "replay_buffer": replay_buffer.state_dict() if replay_buffer is not None else None,
        "extra_state": dict(extra_state or {}),
    }
    torch.save(payload, checkpoint_path)
    return checkpoint_path


def load_checkpoint(
    path: Any,
    policy: TD3,
    replay_buffer: Optional[ReplayBuffer] = None,
    map_location: Optional[Any] = None,
) -> Dict[str, Any]:
    checkpoint_path = Path(path)
    payload = _torch_load_compat(checkpoint_path, map_location=resolve_device(map_location or policy.device))
    policy.load_state_dict(payload["policy"])
    if replay_buffer is not None and payload.get("replay_buffer") is not None:
        replay_buffer.load_state_dict(payload["replay_buffer"])
    return payload
