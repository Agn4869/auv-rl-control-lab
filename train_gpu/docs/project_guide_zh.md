# 项目说明与研发路线图

## 1. 项目定位

这个项目当前的主线目标是：

- 在不依赖 ROS / Gazebo 运行时的前提下，构建一个可本地训练、可 GPU 加速、可复现实验的 AUV 定深强化学习栈。
- 先把 `train_gpu` 这条 headless 路径打磨稳定，再决定哪些能力需要回接到 Gazebo 或更完整的仿真链路。

当前建议只把下面这个目录当作唯一主线：

- `C:\Users\WangHR\Desktop\强化学习\wanghr_rlnew\root\wanghr_rl\wanghr_rl`

## 2. 当前代码范围

当前代码已经明确分成两层：

- `train_gpu/`
  这是当前真正可维护、可训练、可 rollout 的 headless 主线。
- `eval_depth_gpu.py` 及旧 Gazebo 评估链路
  这是 legacy / optional 路径，仍然依赖外部 ROS / Gazebo 工作空间，不应当作为当前日常开发主线。

## 3. 当前已经能做什么

目前已经落地的能力：

- 已有 torch 版 six-DOF 动力学与奖励计算。
- 已有 `DepthSingleEnv` 和 `DepthVectorEnv`，支持单环境与向量化环境。
- 已有本地 headless 训练入口：
  - `train_gpu/scripts/train_depth_gpu.py`
- 已有本地 headless rollout 入口：
  - `train_gpu/scripts/rollout_depth_gpu.py`
- 已有最小烟雾测试入口：
  - `train_gpu/scripts/smoke_test_headless.py`
- 已有训练产物输出：
  - `train_summary.json`
  - `eval_history.csv`
  - `trajectory.csv`
  - `summary.json`
- 已经在本地 `rein` 环境中确认可见 CUDA，并能在 Quadro P620 上启动和完成训练。
- 已经把“近目标动态限舵角”接入了训练与 rollout 链路。

## 4. 当前推荐使用方式

### 4.1 本地推荐环境

当前本机可用的推荐环境是：

- conda env: `rein`
- Python: `3.8.20`
- PyTorch: `2.4.1`
- CUDA runtime reported by torch: `12.1`

注意：

- `base` 环境里可能会误用到 CPU 版 `torch`。
- 如果 `torch.cuda.is_available()` 为 `False`，优先检查是否真的进入了 `rein`。

建议先确认：

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

### 4.2 本地 smoke test

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe -m train_gpu.scripts.smoke_test_headless --device cpu
```

如果要做最小 CUDA 验证，可以直接跑一个很小步数的训练：

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe train_gpu\scripts\train_depth_gpu.py --device cuda --num_envs 8 --total_steps 64 --batch_size 8 --start_timesteps 8 --output_dir train_gpu\runs\smoke_gpu
```

### 4.3 正常训练

最基础的训练入口：

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe train_gpu\scripts\train_depth_gpu.py --device cuda --output_dir train_gpu\runs\my_run
```

### 4.4 rollout 验证

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe train_gpu\scripts\rollout_depth_gpu.py --mode policy --device cuda --model_prefix train_gpu\runs\my_run\td3_depth_best_noearly --output_dir train_gpu\runs\my_run\policy_rollout
```

### 4.5 PPO vs TD3 同指标对照

现在已经有统一 benchmark 入口，可以直接在同一套任务 preset 下完成：

- 自研 `TD3` 训练
- `PPO baseline` 训练
- TD3 best policy rollout
- PPO best policy rollout
- 同指标 `comparison.json` / `comparison.md` 汇总

示例命令：

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe train_gpu\scripts\benchmark_td3_vs_ppo.py --task_preset stage1_reach_v1 --td3_runtime_preset p620_v1 --ppo_runtime_preset p620_v1 --rollout_steps 160 --output_dir train_gpu\runs\compare_stage1_p620_short_v1 --td3_set total_steps=16384 --td3_set eval_interval=4096 --td3_set start_timesteps=4096 --td3_set train_updates_per_step=8 --ppo_set total_steps=16384 --ppo_set eval_interval=4096
```

产物位置：

- `train_gpu/runs/<compare_run>/comparison.json`
- `train_gpu/runs/<compare_run>/comparison.md`
- `train_gpu/runs/<compare_run>/logs/`

当前这套对照已经统一抽取这些核心指标：

- `total_steps`
- `steps_per_second`
- `final_depth`
- `max_depth`
- `peak_overshoot`
- `tail_mean_abs_depth_error`
- `tail_mean_abs_depth_rate`
- `tail_mean_abs_pitch_deg`
- `tail_mean_abs_stern_deg`
- `first_hit_step`
- `terminal_code`

注意：

- 默认 `selection_mode=final`，表示比较两边训练结束后的最终策略。
- `selection_mode=native_best` 允许比较各自 trainer 认定的 best，但这不是严格统一选模标准，只适合作为诊断。
- 任务、reward、终止条件相关 override 应优先使用 `--shared_set key=value`，让 TD3 和 PPO 同时接收同一配置。
- 如果分别使用 `--td3_set` 和 `--ppo_set` 修改 reward / env / termination 字段，脚本会默认拒绝运行；确实要做非公平诊断时，需要显式加 `--allow_unaligned_env`，产物会标记为 `alignment_status=unaligned`。
- `tail_mean_abs_*` 只是 rollout 最后窗口诊断，不等价于严格稳态指标；判断保持能力时优先看 `tail_hold_pass`、`post_hit_*` 和 `rollout_end_reason`。
- `terminal_code=0` 不一定代表成功，短 rollout 中经常只是 `rollout_end_reason=truncated_by_rollout_budget`。
- 默认动作模式是 `stern_direct`；如果要做 `stern_rate` clean benchmark，应通过 `--shared_set action_mode=stern_rate` 与 `--shared_set stern_rate_limit_deg_s=10` 让 TD3 / PPO 共用同一动作语义。
- `stern_rate` 是 stateful 动作模式：策略输出表示“本步 stern 增量请求”，实际进入动力学、reward、eval 与 `trajectory.csv` 的舵角应统一以 `info["stern"]`（落盘后通常是 `stern_deg`）为准，而不是原始 `action`。

### 4.6 Docker 路径

如果以后要做更稳定的复现，可以继续使用根目录现有的 Docker 文件：

- `Dockerfile.cpu`
- `Dockerfile.gpu`

但当前日常调试更推荐直接用本地 `rein` 环境，因为更快，也更容易观察本机 CUDA 问题。

## 5. 核心算法与控制逻辑

### 5.1 环境与控制对象

当前控制对象是 AUV 定深任务。

- 状态使用 six-DOF 相关量：
  - 位置、姿态、线速度、角速度
- 观测默认聚焦在定深任务相关维度：
  - 深度误差
  - pitch
  - 各方向速度 / 角速度
- 动作目前是单一归一化控制输入：
  - `action in [-1, 1]`
  - 默认 `action_mode=stern_direct`，`action` 直接映射为 stern command
  - `stern_rate` 实验中，`action` 表示本步 stern 增量请求；实际 stern 会结合上一时刻舵角按 `stern_rate_limit_deg_s` 累积并裁剪，因此它是 stateful 的

当前主线中：

- `prop` 默认为固定值
- `rudder` 默认为 0 或可选扰动
- 真正进入动力学、reward、eval 与轨迹统计的主控制量是实际 `stern`，统一从 `info["stern"]` 读取

### 5.2 强化学习算法

当前主算法不是“裸 TD3”，而是：

- `TD3` 作为基础连续控制算法
- 搭配 `ReplayBuffer`
- 搭配 `EliteEpisodeBuffer`
- 搭配 `AdaptiveBCController`
- 支持 checkpoint 保存 / 恢复 / rollback

可以把当前训练系统理解成：

- 主体是 TD3
- 但为了降低纯随机探索的难度，又额外加入了“示范引导”和“训练稳定器”

### 5.3 当前已经叠加的稳定化机制

当前代码里已经存在这些增强：

- 向量化采样环境
- 周期性评估与 best checkpoint 选择
- `EliteEpisodeBuffer`
  - 把较优轨迹或较优片段保留下来，供后续训练采样
- `AdaptiveBCController`
  - 用行为克隆权重在 RL 与示范之间做动态调节
- `PD demo seeding`
  - 用简单 PD 控制器先生成一批示范轨迹，降低纯随机探索难度
- hard rollback / bad-state recovery
  - 当训练明显劣化时，允许回退到更稳的锚点状态

### 5.4 动态限舵

最近已经落地了一项重要控制逻辑：

- 近目标动态限舵角

作用是：

- 离目标越近，允许的最大舵角越小
- 用来抑制 near-target 阶段长期大舵角、动作饱和和过冲

要注意的是：

- 动态限舵可以压制“动作过猛”这个症状
- 但它不能自动解决“策略本身学坏了”这个根因

## 6. 当前奖励函数在做什么

当前奖励不是单一的“深度误差奖励”，而是一组组合项。

主要包括：

- 深度误差惩罚
- pitch 惩罚
- q 惩罚
- 舵角变化惩罚
- 舵角大小惩罚
- overshoot 惩罚
- proximity 奖励
- progress 奖励
- stall 惩罚
- near-target brake 惩罚
- success / hold 相关奖励

可以把它粗分成四类：

### 6.1 到目标

- `reward_depth`
- `reward_progress`
- `reward_proximity`

这部分负责鼓励策略先朝目标深度前进。

### 6.2 姿态别太难看

- `reward_pitch`
- `reward_q`

这部分负责抑制姿态和俯仰角速度过大。

### 6.3 动作别太猛

- `reward_elevator_delta`
- `reward_elevator_mag`
- `reward_brake_stern`
- `reward_brake_wrong_sign`

这部分负责约束舵量变化、舵量幅值，以及 near-target 的错误舵向。

### 6.4 到了以后要稳住

- `reward_overshoot`
- `reward_brake_depth_rate`
- `reward_success_step_bonus`
- `reward_hold_base`
- `reward_hold_milestone*`
- `success_bonus`

这部分负责减少过冲，并鼓励在目标附近稳定保持。

## 7. 当前已经明确学到的事情

### 7.1 有些问题不是动力学坏了，而是训练配置坏了

早期实验已经证明：

- 手工动作下，系统动力学本身是能下潜的
- 训练失败很多时候来自 reward、reset、更新密度和探索方式，而不是“模型根本不动”

### 7.2 向量化训练里，更新密度非常关键

在 `3m` 下潜实验里，一个很关键的结论是：

- 向量化收集下，`train_updates_per_step` 太低，会导致“采样很多、学习很少”
- 提高更新密度后，策略更容易先学会明显下潜

这是现阶段最重要的训练工程经验之一。

### 7.3 “先会下潜” 和 “会稳住不冲过头” 是两个阶段

当前所有实验反复说明一件事：

- 能到 `3m`
- 能在 `3m` 附近稳定、不饱和、不过冲

这不是同一个优化阶段。

把两件事同时压到一轮训练里，经常会得到两种坏结果：

- 要么一路猛冲，动作饱和，最后过冲
- 要么惩罚太重，策略干脆不愿下潜

### 7.4 动态限舵是必要的，但不是充分的

最近本地 P620 实验说明：

- 动态限舵能明显压住 near-target 动作过猛
- 但如果策略已经塌成“保守地不下潜”，动态限舵不会把它变好

### 7.5 重 PD 预热能让策略更稳，但可能把策略训得过于保守

在 `p620_pdheavy_stage1_20260502_2032` 这类实验里：

- 重 PD 预热让策略不再疯狂饱和
- 但也容易让动作幅度变得太小，最终停在浅层

这说明 PD demo 是有价值的，但不能简单靠“加大示范数量”解决一切问题。

## 8. 当前已经试错过什么

### 8.1 已经试过的方向

- reset shaping
- shallow progress shaping
- progress taper
- overshoot shaping
- near-target 姿态 / 舵量加权惩罚
- dynamic stern limiting
- 从旧 checkpoint 微调
- 完全从头训练
- 加 `start_timesteps` 随机热身
- 加强 PD demo 预热

### 8.2 当前观察到的典型失败模式

- surface hugging
  - 一直接近表层，不愿下潜
- wrong-sign action
  - 动作方向学反
- overshoot
  - 能下潜，但直接冲过目标深度
- near-target saturation
  - 临近目标时动作仍接近满舵
- timid policy
  - 动作非常小，姿态很稳，但永远下不去

### 8.3 最近几轮 P620 实验的直观看法

- `p620_practical_*`
  - 从旧模型继续训，仍然表现为明显过冲与动作饱和
- `p620_dynamic_stern_*`
  - 动态限舵接入正确，但旧策略仍然接近满动作，说明“症状抑制”不等于“策略改好”
- `p620_scratch_warmup_*`
  - 真从头训练后，不再长期满动作，但容易塌成“不下潜 / 回表层”
- `p620_pdheavy_stage1_*`
  - 重 PD 预热后，策略更平顺，最大深度从约 `0.32m` 提高到约 `1.09m`
  - 但离 `3m` 仍然很远，说明只是部分改善

## 9. 当前阶段的诚实判断

当前项目已经做到：

- headless 训练链路可运行
- 本地 CUDA 可用
- P620 可完成训练和 rollout
- 奖励与控制接口已经足够灵活，适合继续迭代

但当前还没有做到：

- 在小显卡上稳定训练出“既能到 `3m`，又能在 `3m` 附近稳定保持”的可靠策略
- 用统一 recipe 稳定复现 hold 成功
- 把 headless 结果系统性回接到 Gazebo 验证

所以目前最准确的说法是：

- 这个项目已经具备“研发可用性”
- 但还没有达到“任务闭环完全收敛”

## 10. 当前推荐的后续开发方向

### 10.1 先做工程收敛

优先做这些基建：

- 补一份更完整的 README
- 增加环境检查脚本
- 增加硬件 preset / config 文件
- 把 `runs` 当作产物，不再当源码
- 固定主线目录，不再复制平行版本

### 10.2 当前确认的开发策略（2026-05-03）

下面这些不是“待讨论想法”，而是当前已经确认的研发方向：

- 保留两阶段训练思路
- 暂不采用 `PD + residual RL`
- 增加一个 `PPO baseline`
- 用同一套 reward / curriculum 同时比较 `PPO` 和 `TD3`
- 动作空间改造先记录，不立即改代码

当前对动作空间的记录性结论是：

- 后续值得优先探索的候选动作空间：
  - `stern_rate`
  - `depth_rate_target`
- 但当前阶段先不改动作空间实现，先把：
  - 两阶段训练
  - PPO baseline
  - TD3 / PPO 同任务对比
  这三件事做扎实

补充：`stern_rate` 实验已经明确 clean benchmark contract，但这只是实验约定，不代表目标指标已经达成：

```powershell
C:\Users\WangHR\.conda\envs\rein\python.exe train_gpu\scripts\benchmark_td3_vs_ppo.py --task_preset stage1_reach_v1 --td3_runtime_preset p620_v1 --ppo_runtime_preset p620_v1 --rollout_steps 160 --output_dir train_gpu\runs\compare_stage1_p620_stern_rate_clean_v1 --shared_set action_mode=stern_rate --shared_set stern_rate_limit_deg_s=10 --td3_set total_steps=16384 --td3_set eval_interval=4096 --td3_set start_timesteps=4096 --td3_set train_updates_per_step=8 --ppo_set total_steps=16384 --ppo_set eval_interval=4096
```

目标口径：

- `terminal_code=1`
- `tail_hold_pass=true`
- `peak_overshoot` 尽量低
- near-target stern 尽量低，优先看 `post_hit_mean_abs_stern_deg` 与 `tail_mean_abs_stern_deg`

### 10.3 把训练正式拆成两阶段

推荐路线：

- Stage 1：
  只追求“先稳定到达目标深度”
- Stage 2：
  再追求“抑制过冲、抑制 near-target 饱和、提高保持稳定性”

这是当前最值得继续推进的训练策略方向。

### 10.4 为什么要补 PPO baseline

当前这条线已经是典型的“向量化并行机器人控制训练”问题。

现状里：

- `TD3` 是当前主线
- 但任务同时存在：
  - 探索难
  - reward 冲突强
  - 容易陷入局部最优

所以补 `PPO baseline` 的目的不是“马上替代 TD3”，而是：

- 给当前任务建立一个更标准的 on-policy 机器人 RL 参考线
- 用同一套 reward / curriculum 判断问题究竟出在：
  - 任务设计
  - 还是 TD3 训练机制本身

后续建议是：

- `TD3` 保留
- `PPO` 新增
- 所有重要 reward / curriculum 改动，优先在两者上做对照

### 10.5 给不良姿态加更硬的终止条件

建议后续考虑：

- `abs(pitch)` 超阈值直接终止
- `abs(q)` 超阈值直接终止

不要完全依赖 reward 去惩罚极端姿态。

### 10.6 配置化，而不是目录分叉

后续不要再让“每个实验方向 = 一堆 runs 目录名字”。

更推荐：

- `configs/p620_stage1.yaml`
- `configs/p620_stage2.yaml`
- `configs/3070_baseline.yaml`
- `configs/pd_guided.yaml`

把差异主要放进配置，而不是继续复制工程目录。

## 11. 后续协作方式建议

为了让这个项目后面能持续推进，建议约定下面几条：

- 只维护一个主线目录
- 每次重要实验都记录：
  - 命令
  - 环境
  - 目标
  - 结果
  - 结论
- 实验结论优先沉淀到文档，而不是只留在 `runs/` 目录名里
- 代码主线只合并“可复用能力”
  - 例如动态限舵、PD 预热、回滚机制
- 不把临时 runs 当作代码版本管理手段

## 12. 建议的下一步

当前最合理的下一步，不是继续盲调 reward，而是按下面顺序推进：

1. 完善 README 与本中文文档
2. 增加环境检查脚本与 preset 配置
3. 固化 Stage 1 训练 recipe
4. 固化 Stage 2 训练 recipe
5. 补 `PPO baseline`
6. 建立 `TD3 / PPO` 统一 benchmark 记录格式
7. 动作空间改造方案先保留在设计层，不立即动实现
8. 最后再考虑 Gazebo 对齐与更复杂任务扩展

### 12.1 当前 stern_rate 实验结论

截至 `experiment/stern-rate-action`：

- `stern_rate` 动作空间已经落地，实际舵角应统一看 `info["stern"]` / `stern_deg`。
- 单阶段从 `0m` 直接训到 `3m` 仍会过冲；TD3 更猛，PPO 更温和但也会晚过冲。
- near-target 第二阶段已经出现成功信号：`compare_stage2_near_target_reset_v1` 中 PPO 达到 `terminal_code=1`、`tail_hold_pass=true`、`peak_overshoot=0`。
- 这说明项目不是“完全训不出来”，而是需要两阶段 curriculum：先学接近，再学进场刹车和 hold。
- 下一步最重要的基建不是继续堆步数，而是给 PPO/TD3 都加按真实控制指标选 checkpoint 的机制，避免 reward-best 选出会过冲的模型。

如果后面继续推进，本文件应该作为主项目说明文档持续更新，而不是重新开一堆新的说明文件。
