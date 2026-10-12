# AUV RL Control Lab 项目指南

## 项目定位

本项目是一个不依赖 ROS/Gazebo 运行时的 AUV 定深控制研究核心，统一比较传统控制器和连续动作强化学习策略。

当前主线：

- Torch 六自由度简化动力学；
- 单环境与向量化环境；
- TD3 主算法；
- PPO baseline；
- PD、ADRC 控制器 baseline；
- 统一 rollout、指标和 benchmark 输出。

真实传感器、串口、MAVLink、GPIO/PWM、实艇安全逻辑和 ROS/Gazebo 工作空间不属于本仓库。

## 代码结构

```text
src/auv_depth_rl/
├── envs/             动力学、观测、奖励和环境
├── algorithms/       TD3、ReplayBuffer、示范引导
├── controllers/      PD 和 ADRC
├── cli/              训练、rollout、benchmark、smoke test
├── artifacts.py      轨迹和评估产物工具
└── presets.py        任务和运行 preset
```

## 安装

```bash
python -m pip install -e .[ppo]
```

GPU 环境需要先安装对应 CUDA 版本的 PyTorch；Docker 镜像已经分别处理 CPU 和 GPU PyTorch。

## 常用命令

```bash
auv-train-td3 --list_presets
auv-smoke-test --device cpu --output_dir runs/smoke_test
auv-rollout --mode manual --steps 20 --device cpu --output_dir runs/manual_smoke
```

TD3 调试训练：

```bash
auv-train-td3 \
  --task_preset stage1_reach_v1 \
  --runtime_preset debug_fast_v1 \
  --device cpu \
  --output_dir runs/td3_debug
```

PPO/TD3 对照：

```bash
auv-benchmark \
  --task_preset stage1_reach_v1 \
  --td3_runtime_preset debug_fast_v1 \
  --ppo_runtime_preset debug_fast_v1 \
  --rollout_steps 64 \
  --output_dir runs/benchmark_debug
```

## 控制器边界

`ADRCController` 是面向仿真的数学 baseline，吸收了实艇 ADRC 设计中的 TD、ESO 和非线性误差反馈思想。它输出归一化 stern action，不包含硬件连接代码。

使用 ADRC 前必须重新确认：

- 深度和俯仰的正方向；
- stern 角度正负号；
- `b0` 符号与量纲；
- 采样周期和 ESO 频率；
- 舵角饱和范围。

## 评价原则

只比较相同环境、相同初始状态、相同目标深度、相同动作语义和相同终止条件下的结果。末窗口误差只能作为诊断指标，不能单独证明稳态成功。

## 已知限制

- 当前动力学是研究模型，不等价于经过辨识的实艇模型；
- Gazebo evaluator 是外部可选集成，不属于默认安装路径；
- `runs/`、checkpoint、原始轨迹和日志不进入版本控制；
- 本仓库不是实艇部署软件。
