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


def test_managed_and_native_transitions_match():
    from auv_depth_rl.envs import DepthSingleEnv

    config = DepthEnvConfig(fixed_target_depth=3.0, max_steps=5)
    native = DepthSingleEnv(config=config)
    managed = lab.make(TASK, config=config)
    assert torch.equal(native.reset(), managed.reset()[0])
    for action in (2.0, 0.1, -0.4, -1.0, 0.0):
        obs, reward, done, info = native.step(action)
        got, total, terminal, timeout, details = managed.step(action)
        assert torch.equal(obs, got)
        assert total == pytest.approx(reward, abs=1e-6)
        assert len(details["reward_terms"]) == 16
        assert details["observations"]["depth_error"] == obs[0]
        assert done == (terminal or timeout)
        assert terminal == info["terminated"]
    assert timeout and not terminal


def test_custom_reward_and_finite_action():
    cfg = lab.load_env_cfg(TASK)
    cfg.rewards = {"effort": lab.RewardTerm(lambda t: abs(t.action), -2)}
    env = lab.make(TASK, cfg=cfg)
    env.reset()
    with pytest.raises(ValueError, match="finite"):
        env.step(float("nan"))
    assert env.step(0.25)[1] == -0.5
    assert "effort" not in lab.load_env_cfg(TASK).rewards


def test_vector_bootstrap_mask():
    from auv_depth_rl.envs import DepthVectorEnv

    cfg = DepthEnvConfig(fixed_target_depth=3.0, max_steps=1)
    env = DepthVectorEnv(num_envs=2, config=cfg, device="cpu")
    env.reset()
    env.state[1, 2] = 5.0
    _, _, done, info = env.step(torch.zeros(2))
    assert done.tolist() == [True, True]
    assert info["terminated"].tolist() == [False, True]
    assert info["truncated"].tolist() == [True, False]
    assert info["terminal_code"].tolist() == [3, 2]


def test_control_benchmark(tmp_path):
    from auv_depth_rl.control_benchmark import compare, controllers, save_report
    from auv_depth_rl.marinerobolab import DepthTask

    cfg = DepthTask().env.config
    methods = controllers(cfg)
    runs = compare(cfg, methods)
    assert set(runs) == {"PD", "ADRC"}
    assert all(run.reason == "success_hold" for run in runs.values())
    assert all(abs(run.samples[-1].value - 3) < 0.3 for run in runs.values())
    report = save_report(tmp_path, runs, {})
    assert report["common_steps"] == min(len(run.samples) for run in runs.values())
    assert len({r["common"]["duration_s"] for r in report["methods"].values()}) == 1
    for name in ("tracking.csv", "metrics.json", "tracking.png"):
        assert (tmp_path / name).stat().st_size > 0
    cfg.max_steps = 5
    again = compare(cfg, methods)
    assert runs["ADRC"].samples[:5] == again["ADRC"].samples
    cfg.action_mode = "stern_rate"
    with pytest.raises(ValueError, match="direct"):
        compare(cfg, methods)
