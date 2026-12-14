"""Run after installing both distributions in the same Python environment."""
import math

import pytest
import torch

from auv_depth_rl.algorithms.td3 import Actor
from auv_depth_rl.artifacts import load_td3_actor
from auv_depth_rl.envs import DepthEnvConfig

lab = pytest.importorskip("marinerobolab")
TASK = "MarineRoboLab-AUV-Depth-v0"


def test_discovery_and_timeout():
    assert TASK in lab.list_tasks()
    config = DepthEnvConfig(fixed_target_depth=3.0, max_steps=2)
    env = lab.make(TASK, config=config)
    obs, info = env.reset()
    assert obs.shape == (9,) and info["target_depth"] == 3.0
    episode = lab.rollout(env, lambda obs: 0.0, max_steps=10)
    assert episode.steps == 2 and episode.truncated and not episode.terminated
    assert math.isfinite(episode.total_reward)
    with pytest.raises(RuntimeError, match="reset"):
        env.step(0.0)


@pytest.mark.parametrize("dim", [8, 9])
def test_policy_shape_from_checkpoint(tmp_path, dim):
    prefix = str(tmp_path / "test")
    actor = Actor(dim, 1, 1.0)
    weights = actor.state_dict()
    if dim == 8:
        del weights["action_scale"]
    torch.save(weights, prefix + "_actor.pt")
    policy = load_td3_actor(prefix, device="cpu")
    obs = torch.ones(dim)
    assert policy(obs.numpy()) == pytest.approx(actor(obs).item(), abs=1e-6)


def test_train_and_replay_saved_config(tmp_path):
    import json

    spec = lab.task(TASK)
    run = tmp_path / "train"
    out = tmp_path / "play"
    spec.train(["--output_dir", str(run), "--total_steps", "32",
                "--batch_size", "8", "--start_timesteps", "8",
                "--train_updates_per_step", "1", "--eval_interval", "0",
                "--fixed_aim_depth", "2.5", "--max_steps", "8"])
    assert (run / "td3_depth_final_actor.pt").is_file()
    spec.play(["--run", str(run), "--output_dir", str(out)])
    summary = json.loads((out / "summary.json").read_text())
    assert summary["fixed_aim_depth"] == 2.5
    assert summary["episodes"]["policy_eval"]["steps"] == 8
    assert summary["episodes"]["policy_eval"]["end_reason"] == "timeout"
    assert (out / "trajectory.csv").is_file()
