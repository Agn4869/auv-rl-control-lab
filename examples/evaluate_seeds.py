"""Compare final TD3 actors under the same saved, fixed-depth environment."""
import argparse
import json
from pathlib import Path

import torch

import marinerobolab as lab
from auv_depth_rl.artifacts import load_td3_actor
from auv_depth_rl.envs import DepthEnvConfig


def evaluate(paths):
    rows = []
    seeds = set()
    config = None
    for path in paths:
        manifest = json.loads((path / "train_summary.json").read_text(encoding="utf-8"))
        if not manifest["artifacts"]["model_prefix"]:
            raise ValueError(f"{path} has no saved model")
        seed = manifest["args"]["seed"]
        if seed in seeds:
            raise ValueError(f"Repeated training seed: {seed}")
        seeds.add(seed)
        saved = DepthEnvConfig(**manifest["env_config"])
        if saved.fixed_target_depth is None or (config is not None and config != saved):
            raise ValueError("All runs must share one fixed-depth environment configuration")
        config = saved
        actor = load_td3_actor(str(path / "td3_depth_final"), device="cpu")
        torch.manual_seed(0)
        env = lab.make("MarineRoboLab-AUV-Depth-v0", config=config)
        episode = lab.rollout(env, lambda obs: actor(obs.numpy()), max_steps=config.max_steps)
        flags = episode.info["termination_terms"]
        reason = next(k for k in ("invalid_state", "unsafe_depth", "success_hold", "timeout")
                      if flags[k])
        rows.append(dict(seed=seed, steps=episode.steps, end_reason=reason,
                         depth_m=episode.info["depth"], reward=episode.total_reward,
                         reward_terms=episode.info["episode_rewards"]))
    return {"target_m": config.fixed_target_depth, "runs": rows,
            "successes": sum(r["end_reason"] == "success_hold" for r in rows)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.runs), indent=2, allow_nan=False))
