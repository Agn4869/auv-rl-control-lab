# 3 米定深实验 · TD3 与 PD 示范

在安装了 MarineRoboLab 和本项目 v0.2 的 Python 3.12 环境中，从本仓库根目录运行。使用 CPU 版 PyTorch 2.6.0，固定 8 个环境，每组 4096 个环境步，取最后保存的策略。每次训练使用两次 PD 示范和权重为 100 的行为克隆损失。该预设用于探索，保留原来的 debug_fast_v1 默认值。

```bash
export OMP_NUM_THREADS=1
id=MarineRoboLab-AUV-Depth-v0
for seed in 0 1 2
do
  marinerobolab train "$id" --runtime_preset pd_guided_v1 --seed "$seed" --output_dir "runs/guided-$seed"
  marinerobolab play "$id" --run "runs/guided-$seed" --output_dir "runs/play-$seed"
done
python examples/evaluate_seeds.py runs/guided-0 runs/guided-1 runs/guided-2
```

| 训练种子 | 回放步数 | 最终深度 (m) | 结束原因 |
| --- | ---: | ---: | --- |
| 0 | 320 | 2.997 | 超时 |
| 1 | 320 | 3.816 | 超时 |
| 2 | 166 | 2.871 | 达到持续定深条件 |

[逐项奖励和运行结果](pd_guided_v1.json) 来自单环境管理器。原生回放得到相同的步数、深度与结束原因。三次独立训练中仅一次达到条件，不能据此推断其他工况的稳定性，也不能单独归因于某一项训练改动。

stage1_reach_v1 要求连续 4 步同时满足参考深度、深度误差、俯仰角、深度变化率、俯仰角速度和舵角约束。种子 0 最后一步俯仰角速度约 −4.68°/s，绝对值超过 4°/s 的上限。单看最终深度会误判结果。

## 数据如何进入训练

PD 示范现在直接使用在线环境配置。过去示范把深度归一化分母从 20 改为 100，导致同一 3 米误差的输入幅值从 0.15 变成 0.03。示范和在线经验现在也使用相同的奖励与成功判据。到达时间上限时重置环境，TD3 仍使用重置前的下一状态估值。真正终止时停止估值。额外的延长回合选项默认关闭。

单环境管理器可通过 lab.load_env_cfg 调整，详见 MarineRoboLab 的 docs/tasks.md。单环境改动不会写回向量化训练预设。比较实验时应保存 train_summary.json、最终权重、回放 summary.json 和 trajectory.csv。
