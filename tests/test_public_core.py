import math

import torch

from auv_depth_rl.controllers import ADRCController, PDController
from auv_depth_rl.envs import DepthEnvConfig, DepthSingleEnv, DepthVectorEnv


def test_classical_controllers_return_bounded_actions() -> None:
    pd = PDController()
    assert pd.step(target_depth=3.0, depth=0.0, pitch=0.0, pitch_rate=0.0) == 1.0

    adrc = ADRCController()
    adrc.reset(depth=0.0, pitch=0.0)
    actions = [
        adrc.step(target_depth=3.0, depth=0.0, pitch=0.0, pitch_rate=0.0)
        for _ in range(20)
    ]
    assert all(math.isfinite(action) and -1.0 <= action <= 1.0 for action in actions)
    assert math.isfinite(adrc.disturbance_estimate)


def test_single_environment_step_is_finite() -> None:
    config = DepthEnvConfig(fixed_target_depth=3.0, max_steps=8)
    env = DepthSingleEnv(config=config, device="cpu")
    observation = env.reset()
    assert observation.shape == (9,)
    next_observation, reward, done, info = env.step(0.5)
    assert next_observation.shape == (9,)
    assert math.isfinite(float(reward))
    assert isinstance(done, bool)
    assert math.isfinite(float(info["depth"]))


def test_vector_environment_preserves_batch_shape() -> None:
    config = DepthEnvConfig(fixed_target_depth=3.0, max_steps=8)
    env = DepthVectorEnv(num_envs=4, config=config, device="cpu")
    observation = env.reset()
    assert observation.shape == (4, 9)
    next_observation, reward, done, infos = env.step(torch.zeros(4))
    assert next_observation.shape == (4, 9)
    assert reward.shape == (4,)
    assert done.shape == (4,)
    assert infos["depth"].shape == (4,)
