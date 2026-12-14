"""Optional MarineRoboLab integration. Native AUV commands remain independent."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

from marinerobolab import EnvCfg, RewardTerm, Task, TerminationTerm

from .envs.reward import REWARD_KEYS

from .envs import DepthEnvConfig, DepthSingleEnv

_DEFAULTS = ["--task_preset", "stage1_reach_v1", "--runtime_preset", "debug_fast_v1"]


class DepthTask:
    """Adapt a scalar Torch environment without changing its native API."""

    def __init__(self, *, device="cpu", config=None):
        if config is None:
            from .cli.train_td3 import build_env_config, parse_args

            config = build_env_config(parse_args(_DEFAULTS))
        self.env = DepthSingleEnv(config=config, device=device)
        self._done = True

    def reset(self):
        observation = self.env.reset()
        self._done = False
        return observation, {"target_depth": float(self.env.aim_depth)}

    def step(self, action):
        if self._done:
            raise RuntimeError("Call reset() before stepping a new episode")
        obs, reward, done, info = self.env.step(action)
        self._done = done
        return obs, reward, info["terminated"], info["truncated"], info


def _stern(action):
    value = float(action)
    if not math.isfinite(value):
        raise ValueError("Expected a finite normalized stern command")
    return max(-1.0, min(1.0, value))


def depth_cfg():
    """Expose the same additive reward terms as the vectorized trainer."""
    return EnvCfg(
        observations={
            "policy": lambda step: step.observation,
            "depth_error": lambda step: step.observation[0],
        },
        actions={"normalized_stern": _stern},
        rewards={
            key: RewardTerm(lambda step, k=key: step.info[k]) for key in REWARD_KEYS
        },
        terminations={
            key: TerminationTerm(lambda step, k=key: step.info[k], timeout=key == "timeout")
            for key in ("success_hold", "unsafe_depth", "invalid_state", "timeout")
        },
    )


def train(argv):
    from .cli import train_td3

    train_td3.main([*_DEFAULTS, "--output_dir", "runs/auv-td3", *argv])


def play(argv):
    from .cli import rollout

    parser = argparse.ArgumentParser(description="Replay the final TD3 actor and its training environment")
    parser.add_argument("--run", type=Path, default=Path("runs/auv-td3"))
    parser.add_argument("--output_dir", type=Path, default=Path("runs/auv-play"))
    parser.add_argument("--steps", type=int)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)
    if args.steps is not None and args.steps < 1:
        parser.error("--steps must be positive")
    manifest = args.run / "train_summary.json"
    if not manifest.is_file():
        parser.error(f"Missing {manifest}. Train TD3 first or specify --run.")
    data = json.loads(manifest.read_text(encoding="utf-8"))
    if not data["artifacts"]["model_prefix"]:
        parser.error("This run did not save a model")
    config = DepthEnvConfig(**data["env_config"])
    options = rollout.parse_args([
        "--mode", "policy", "--model_prefix", str(args.run / "td3_depth_final"),
        "--steps", str(args.steps or config.max_steps), "--device", args.device,
        "--output_dir", str(args.output_dir),
    ])
    rollout.run(options, config)


def benchmark(argv):
    from .control_benchmark import main

    main(argv)


DEPTH = Task(benchmark=benchmark, make_env=DepthTask, train=train, play=play, env_cfg=depth_cfg)
