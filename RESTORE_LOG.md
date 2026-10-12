# Migration Notes

The original working directory was an extracted research workspace rather than a clean public package. The public layout now uses:

- `src/auv_depth_rl/` for importable code;
- `scripts/` for optional standalone helpers;
- `docs/` for selected design and benchmark notes;
- `runs/` for ignored local outputs.

The ROS/Gazebo evaluator and real-vessel deployment code remain external integrations. The public package must not be treated as a hardware deployment stack.

The current verification requirement is an import check, a controller bounds check, a deterministic manual rollout, and a short CPU training smoke test. GPU and live Gazebo verification require their respective environments.
