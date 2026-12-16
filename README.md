# Dreamer-IBVS-IWM

基于 PyTorch 的 Dreamer 在线强化学习项目，面向**图像视觉伺服（IBVS, Image-Based Visual Servoing）**任务。项目在 RSSM 世界模型中引入了**增量世界模型（Incremental World Model, IWM）**，并通过可微增量动力学计算**解析梯度（analytical / pathwise gradient）**来优化策略。

代码框架改编自 R2-Dreamer 的 PyTorch 实现（MIT License，见文末引用），当前仓库已针对 IWM、IBVS 任务和解析梯度方法进行了修改；当前世界模型包含重建解码器与 KL 正则。

## 方法概要

### 1. 增量世界模型（IWM）

RSSM 的隐状态由确定性状态 `h_t` 和随机状态 `z_t` 组成。IWM 不直接预测下一时刻的隐状态，而是预测隐状态的**增量**：

```
Δz_t = A_φ(h_t, z_{t-2}, a_{t-2}) Δz_{t-1}
     + B_φ(h_t, z_{t-2}, a_{t-2}) Δa_{t-1}
z_t  = z_{t-1} + Δz_t
```

其中 `Δa_{t-1} = a_{t-1} - a_{t-2}`。相关实现位于 `rssm.py`：

- `IWMPredictor`：由条件变量 `(h_t, z_{t-2}, a_{t-2})` 生成矩阵 `A ∈ R^{S×S}`、`B ∈ R^{S×A}`；
- `RSSM.observe`：在真实轨迹上做后验推断，并计算一步 IWM 预测（`z_hats`）；
- `RSSM.img_step` / `RSSM.imagine_with_action`：在潜在空间中做想象 rollout。

### 2. 解析梯度（pathwise）策略优化

将 IWM 改写为增广状态转移：

```
ξ_t     = [z_t, h_t, Δz_t, a_{t-1}]
ξ_{t+1} = F_φ(ξ_t, a_t)
```

Actor 不依赖 score-function（REINFORCE），而是在短时域想象轨迹上直接反传 continuation 加权的预测回报：

```
J_H(θ) = E[ Σ_{t=0}^{H-1} γ^t C_t r̂_{t+1} + γ^H C_H V_ψ(ξ_H) ]
C_0 = 1,  C_{t+1} = C_t ĉ_{t+1}
```

- 反传经过冻结参数的世界模型、reward、continuation 和 critic（`_frozen_*` 与在线参数共享存储，但 `requires_grad=False`）。因此参数不更新，而梯度仍能流到动作，并精确包含 GRU 路径以及 `A`、`B` 对上下文的依赖；
- 末端 critic 自举长期回报，continuation 预测 `ĉ` 作为软权重；
- 额外使用 K 步 teacher-forced IWM 损失（`dyn_multistep`）提高多步预测与梯度的准确性；
- 梯度对动作的解析 Jacobian：

```
∂z_{t+1}/∂a_t = B_{t+1}
              + [∂A_{t+1}/∂h_{t+1} Δz_t + ∂B_{t+1}/∂h_{t+1} (a_t - a_{t-1})] G_a
∂h_{t+1}/∂a_t = G_a
```

详细推导、公式与代码映射见 [`docs/analytical_gradient_method.md`](docs/analytical_gradient_method.md)。

## 环境与任务

| 配置 | 任务 | 说明 |
|---|---|---|
| `env=panda_vision` | `panda_dense_v3` | Panda 机械臂图像视觉伺服（本地 `panda_gym` + PyBullet；64×64 图像 + 20 维 IBVS 观测；7 维关节动作；dense reward） |
| `env=peg_vision` | `maniskill_peg` | ManiSkill `PegInsertionSide-v1`（图像 + 状态输入；需要 ManiSkill 3） |

仓库同时保留了上游环境配置（`configs/env/`）：`dmc_vision`、`dmc_proprio`、`atari100k`、`crafter`、`memorymaze`、`metaworld`。

> 默认配置 `configs/configs.yaml` 为 `env=dmc_vision`；训练 IBVS 主任务时请显式指定 `env=panda_vision`。

## 安装

测试环境：Ubuntu，Python 3.11，PyTorch 2.8.0（CUDA），NVIDIA RTX 4090；本项目使用 conda 环境 `r2dreamer`。

```bash
conda create -n r2dreamer python=3.11 -y
conda activate r2dreamer
pip install -r requirements.txt
```

`requirements.txt` 包含 `torch==2.8.0`、`torchrl==0.9.2`、`tensordict==0.9.1`、`hydra-core`、`pybullet`、`transforms3d`、`opencv-python`、`swanlab`、`dm_control`、`metaworld`、`mujoco`、`memory_maze`、`crafter`、`ale_py` 等依赖。`peg_vision` 任务另需安装 ManiSkill 3（测试版本 3.0.1）。

## 训练

### Panda IBVS 主任务

```bash
CUDA_VISIBLE_DEVICES=0 \
python train.py \
    env=panda_vision \
    env.task=panda_dense_v3 \
    model=size12M \
    model.compile=False \
    device=cuda:0 \
    buffer.storage_device=cpu \
    seed=0 \
    logdir=logdir/panda_v3_seed0
```

也可以直接运行 `bash runs/panda_ibvs.sh`。

### Peg 插入任务（ManiSkill）

```bash
CUDA_VISIBLE_DEVICES=0 MUJOCO_GL=egl \
python train.py \
    env=peg_vision \
    env.task=maniskill_peg \
    model=size12M \
    model.compile=False \
    device=cuda:0 \
    buffer.storage_device=cpu \
    seed=0 \
    logdir=logdir/iwm_peg_seed0
```

也可以直接运行 `bash runs/maniskill_peg.sh`。

> `model.compile=True` 支持 `torch.compile`；首次编译耗时较长。上面的示例脚本使用 `False`。

### 常用模型配置

`configs/model/` 提供多种规模：`size12M`、`size25M`、`size50M`、`size100M`、`size200M`、`size400M`，公共默认值位于 `configs/model/_base_.yaml`。解析梯度相关配置：

```yaml
actor_grad: pathwise        # pathwise（默认，解析梯度） | reinforce（原 REINFORCE）
use_aug_feat: True          # actor/critic 输入 [z, h, Δz, a_{t-1}]；False 时退回 [z, h]
pathwise_batch_size: 256    # 可微 BPTT 使用的起始状态子采样数（0 = 全部）
pathwise_horizon: null      # 可微想象长度；null -> imag_horizon
pathwise_fp32: True         # pathwise 段关闭 autocast，使用 fp32
dyn_multistep: 2            # K 步 teacher-forced IWM 损失（0 = 关闭）
loss_scales:
  dyn_multi: 1.0
```

消融 / 回退到原有 REINFORCE 基线：

```bash
python train.py env=panda_vision model.actor_grad=reinforce \
    model.use_aug_feat=False model.dyn_multistep=0
```

## 验证解析 Jacobian

```bash
conda activate r2dreamer
python scripts/check_iwm_action_jacobian.py --device cpu
```

脚本使用中心有限差分和显式结构公式验证 `RSSM.img_step_aug` 对动作的解析 Jacobian，预期输出类似：

```
[autograd vs finite differences] max abs err = 9.4e-09  ...
[autograd vs explicit formula]   max abs err = 1.1e-15
JACOBIAN CHECK PASSED
```

## 日志、评估与检查点

- 运行目录：`logdir/<时间戳>_<task>/`（由 `train.py` 自动生成），包含 `console.log`、TensorBoard 事件文件、SwanLab 日志，以及 `latest.pt`、`best.pt`、`checkpoints/step_<step>.pt`。
- TensorBoard：

  ```bash
  tensorboard --logdir logdir
  ```

- SwanLab：由 `swanlab_project`、`swanlab_name`、`swanlab_mode`（`cloud` / `local` / `disabled`）控制；离线或不需要时使用 `swanlab_mode=disabled`。
- 评估每 `trainer.eval_every` 个环境步执行一次（默认 `1e4`），评估回合数为 `env.eval_episode_num`（`panda_vision` 默认 5）；`best.pt` 在评估分数提升时保存。检查点每 `trainer.checkpoint_every`（默认 `5e4`）环境步保存一次。
- 常用日志指标：`episode/eval_score`、`episode/score`、`train/pathwise_ret`、`train/loss/policy`、`train/loss/dyn`、`train/loss/dyn_multi` 等。

## 代码结构

```
train.py                 # Hydra 训练入口
dreamer.py               # Dreamer 智能体：世界模型、critic、pathwise actor 与更新逻辑
rssm.py                  # RSSM（Deter GRU、IWMPredictor、增量动力学、增广 transition）
networks.py              # CNN/MLP 编码器、解码器、策略/价值/奖励/继续预测头
iwm_dynamics.py          # 早期独立的观测空间 IWM 实现（当前主流程未使用，仅供参考）
buffer.py                # 基于 torchrl 的序列 replay buffer
trainer.py               # 在线训练循环、评估与检查点
distributions.py         # 分布与 symlog/symexp 工具
tools.py                 # 通用工具与 Logger（TensorBoard / SwanLab）
envs/                    # 环境封装与工厂（panda / maniskill / dmc / atari / ...）
panda_gym/               # 本地定制的 Panda IBVS PyBullet 环境与资产
materials/               # Panda 机械臂 URDF 与网格模型
configs/                 # Hydra 配置（env / model）
scripts/                 # 环境可视化、IBVS 控制、评估渲染、Jacobian 校验等脚本
docs/                    # 方法说明、tensor shape 提示、Docker 说明
runs/                    # 各任务的启动脚本示例
```

### 辅助脚本（`scripts/`）

- `scripts/check_iwm_action_jacobian.py`：解析 Jacobian 验证（见上）
- `scripts/display_env.py`、`scripts/display_env0.py`、`scripts/render_eval_episode.py`：环境与评估回合的可视化 / 渲染
- `scripts/IBVS_control.py`、`scripts/display_link_frame.py`：IBVS 控制与坐标系调试
- `scripts/make_cpu_rgb_peg_env.py`：ManiSkill peg 环境的 CPU RGB 封装参考

## 注意事项

- 当 `use_aug_feat=True`（默认）时，actor/critic 输入维度为 `2*stoch + deter + act_dim`；旧版代码保存的 checkpoint 不能直接加载。
- episode 边界（`is_first`）在 `act`、replay 增广特征和多步 IWM 损失中均按 `RSSM.observe()` 的 reset 规则处理（`z_{t-1} = a_{t-1} = 0`）；跨边界多步会被 mask。
- reward / continuation 预测头仍以 `[z, h]` 为输入，动作对奖励的影响通过下一状态传播。
- 想象动力学使用预测均值（确定性）；随机性来自 reparameterized actor。

## 引用与致谢

本项目代码框架基于 R2-Dreamer 的 PyTorch 实现（MIT License，Copyright (c) 2026 Naoki Morihira）；方法上参考了 DreamerV3、MAAC、SuperMimic 等模型基强化学习工作。如果使用本代码，请同时引用 R2-Dreamer：

```bibtex
@inproceedings{
morihira2026rdreamer,
title={R2-Dreamer: Redundancy-Reduced World Models without Decoders or Augmentation},
author={Naoki Morihira and Amal Nahar and Kartik Bharadwaj and Yasuhiro Kato and Akinobu Hayashi and Tatsuya Harada},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=Je2QqXrcQq}
}
```

[r2dreamer]: https://openreview.net/forum?id=Je2QqXrcQq
