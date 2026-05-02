# Headless Training Docker

For a fuller Chinese project guide covering current capabilities, reward design, experiment lessons, and the suggested development roadmap, see:

- `train_gpu/docs/project_guide_zh.md`

This setup is for the `train_gpu` headless stack only. It copies the root `train_gpu/` package, but it excludes the legacy ROS/Gazebo evaluator and cache directories.

## Build

CPU:

```bash
docker build -f Dockerfile.cpu -t wanghr-rl-headless-cpu .
```

GPU:

```bash
docker build -f Dockerfile.gpu -t wanghr-rl-headless-gpu .
```

## Run

The image is self-contained for normal use.

CPU example:

```bash
docker run --rm -it \
  wanghr-rl-headless-cpu \
  python -m train_gpu.scripts.train_depth_gpu --device cpu
```

GPU example:

```bash
docker run --rm -it --gpus all \
  wanghr-rl-headless-gpu \
  python -m train_gpu.scripts.train_depth_gpu --device cuda
```

`rollout_depth_gpu.py` works the same way. `eval_depth_gpu.py` is legacy ROS/Gazebo and is intentionally outside this image.

## Local Smoke Test

If you want to verify the headless stack without Docker, run:

```bash
python -m train_gpu.scripts.smoke_test_headless --device cpu
```

This performs a minimal CPU training run and a manual rollout, then writes artifacts under `train_gpu/runs/smoke_test/`.

## Notes

- `train_gpu` is self-contained for headless training and rollout.
- `eval_depth_gpu.py` still depends on the external ROS/Gazebo workspace and `TRAIN_GPU_LEGACY_DEPTH_DIR` when used outside that environment.
