# Vectorized Environment Design

The headless environment keeps dynamics, observation, reward, and actuator mapping in Torch so single-environment and batched training paths share the same equations.

## State

The simulator uses a 12-element state:

```text
x, y, depth, roll, pitch, yaw, u, v, w, p, q, r
```

The default depth task exposes a compact normalized observation and one continuous stern action. `stern_direct` maps the action directly to a bounded stern angle. `stern_rate` treats the action as a bounded stern-rate request and therefore retains previous stern state.

## Batch contract

- State tensors have shape `[batch, 12]`.
- Scalar controls broadcast to the batch.
- Dynamics, reward, and reset operations preserve device and dtype.
- The single-environment wrapper uses the same vectorized equations with batch size one.

## Runtime boundary

The package has no ROS, Gazebo, sensor, serial, or actuator imports on the headless path. Hardware and legacy evaluator integration must remain an explicit external adapter.

## CLI

- `auv-train-td3`: batched TD3 training;
- `auv-train-ppo`: PPO baseline;
- `auv-rollout`: manual or policy rollout;
- `auv-benchmark`: aligned comparison;
- `auv-smoke-test`: minimal end-to-end check.
