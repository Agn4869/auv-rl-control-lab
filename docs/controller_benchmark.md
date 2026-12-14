# 传统控制器与 TD3 的定深对比

[PD](../src/auv_depth_rl/controllers/pd.py) 和 [ADRC](../src/auv_depth_rl/controllers/adrc.py) 可直接实例化并调用 reset 和 step。控制律本身只用 Python 标准库。下列实验依赖 Torch 数值模型和 MarineRoboLab。按首页说明安装两个仓库后，在本仓库根目录执行。

## 不用权重，先做调参实验

```bash
marinerobolab benchmark MarineRoboLab-AUV-Depth-v0
python examples/tune_depth.py
```

也可以单独指定参数，使用新目录保留原记录。

```bash
marinerobolab benchmark MarineRoboLab-AUV-Depth-v0 --pd-depth-gain 1.2 --adrc-los-depth 5 --output_dir runs/variant
```

[调参示例](../examples/tune_depth.py) 对同一个 3 m 目标扫描深度增益。保持俯仰和角速度增益不变。四组均达到连续 4 步的定深判据。误差和指令总变化按前 12.5 秒计算。

| 深度增益 | 首次满足持续条件 (s) | 跟踪 RMSE (m) | 指令总变化 |
| ---: | ---: | ---: | ---: |
| 0.8 | 14.4 | 2.203 | 1.340 |
| 1.2 | 12.5 | 2.147 | 1.807 |
| 1.6 | 15.7 | 2.133 | 2.011 |
| 2.0 | 17.7 | 2.138 | 2.000 |

![四组 PD 增益的定深和控制指令曲线](pd_sweep.png)

## 加入已训练策略

用[三个训练种子的复现实验](pd_guided_v1.md)准备好权重。使用各自的最终 actor，所有方法复用同一份环境配置和环境随机种子。只加载可信的本地权重。

```bash
marinerobolab benchmark MarineRoboLab-AUV-Depth-v0 --run runs/guided-0 --run runs/guided-1 --run runs/guided-2 --output_dir runs/comparison
```

| 方法 | 结果 | 仿真时长 (s) | 最终深度 (m) | 同时段 RMSE (m) |
| --- | --- | ---: | ---: | ---: |
| PD | 定深成功 | 15.7 | 3.078 | 1.936 |
| ADRC | 定深成功 | 15.2 | 2.722 | 1.990 |
| TD3 种子 0 | 超时 | 32.0 | 2.997 | 1.999 |
| TD3 种子 1 | 超时 | 32.0 | 3.816 | 1.961 |
| TD3 种子 2 | 定深成功 | 16.6 | 2.871 | 1.963 |

![PD、ADRC 和三组 TD3 在相同模型上的深度及指令](controller_tracking.png)

图中竖虚线标记共同统计区间的终点 15.2 s。指令是进入模型限幅和滤波前的归一化请求。每条曲线在达到判据或超时时结束，未检验之后的长期稳态。两张表的统计时长不同，不能跨表直接比较 RMSE。

## 接入自己的控制器

[适配代码](../src/auv_depth_rl/control_benchmark.py) 中的 compare 接受名称到控制器对象的映射。实现 reset(initial) 和 update(feedback, dt) 即可加入比较。反馈深度向下为正，单位 m。pitch 和 pitch_rate 分别使用 rad 和 rad/s。输出采用直接归一化指令，范围为 −1 到 1。当前比较只支持固定深度参考和 stern_direct 模式。

PD 原实现对姿态反馈做减法。适配器将两个反馈增益设为负值以复现仿真示范的加法约定。ADRC 使用原来的姿态符号，每个回合用初始测量重置内部观测器。两套原控制器的默认值和调用方式保持不变。

输出目录包含 tracking.csv、tracking.png 和 metrics.json。JSON 包含实验配置、各回合结果与共同时间段指标。默认输出目录 runs/control 会在重复运行时覆盖。

## 延长到 120 秒后，定深误差如何变化？

![PD 与 ADRC 定深响应、目标附近细节和全程绝对误差](depth_120s.png)

沿用上表的 3 m 工况和默认控制参数，将 max_steps 设为 1200、success_hold_steps 设为 1201，保留异常终止。两条轨迹在原回合内与原始记录逐点一致。原先的 15.2 s 是 ADRC 满足任务条件的时间，此时深度仍为 2.722 m。前 10 s 占这段累计平方误差的 97.23%。

以目标的 ±2%（2.94–3.06 m）为误差带，取最后一次越界后的第一个采样点，并要求保持至 120 s。PD 在 16.0 s 进入并保持，最大深度 3.279 m。ADRC 在 22.1 s 进入并保持，未超调。图中的对数误差在 PD 穿过目标时会出现尖谷，后段数值不代表真实设备精度。
