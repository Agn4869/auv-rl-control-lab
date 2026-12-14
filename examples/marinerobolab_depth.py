"""Run the stage-1 PD demonstration through the public MarineRoboLab API."""
from math import radians

import marinerobolab as lab


def main():
    task = lab.make("MarineRoboLab-AUV-Depth-v0", device="cpu")
    cfg = task.backend.env.config

    def pd(obs):
        # Same sign convention and gains as train_td3.seed_pd_demonstrations.
        depth_error = -float(obs[0]) * cfg.depth_limit
        pitch = radians(float(obs[1]) * cfg.pitch_limit_deg)
        pitch_rate = float(obs[6]) * cfg.q_limit
        return max(-1.0, min(1.0, 1.6 * depth_error + 4.0 * pitch + pitch_rate))

    result = lab.rollout(task, pd, max_steps=cfg.max_steps)
    print(f"steps={result.steps} depth={result.info['depth']:.3f} m "
          f"success={result.info['success_hold']}")
    if not result.info["success_hold"] or result.info["unsafe_depth"]:
        raise SystemExit("Depth hold failed")


if __name__ == "__main__":
    main()
