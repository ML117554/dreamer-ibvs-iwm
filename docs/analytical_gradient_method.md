# 增量 RSSM 的解析梯度策略优化（Analytical Gradient / Pathwise Actor）

本仓库在原有 R2-Dreamer 在线训练框架上，集成了 `Analytical Gradient Suggestions`
中提出的方法：**通过可微的增量 RSSM 想象轨迹，对策略做 pathwise（解析）梯度优化，
并用末端 critic 自举长期回报**。默认开启；可用配置切回原有 REINFORCE。

## 1. 方法概述

增量世界模型的动力学为

```
Δz_t = A_φ(c_t) Δz_{t-1} + B_φ(c_t) Δa_{t-1}
z_t  = z_{t-1} + Δz_t
```

其中 `c_t = (h_t, z_{t-2}, a_{t-2})`。为了得到良定义的 transition Jacobian，
把历史信息并入**增广隐状态**：

```
ξ_t = [h_t, z_t, Δz_t, a_{t-1}]
ξ_{t+1} = F_φ(ξ_t, a_t)
```

单步解析 Jacobian（对话中的式 (1)/(3)）：

```
∂h_{t+1}/∂a_t = G_a
∂z_{t+1}/∂a_t = B_{t+1}
              + [∂A_{t+1}/∂h_{t+1} Δz_t + ∂B_{t+1}/∂h_{t+1} (a_t - a_{t-1})] G_a
∂Δz_{t+1}/∂a_t = ∂z_{t+1}/∂a_t
```

前向传播由 `rssm.RSSM.img_step_aug` 实现；对其 `action` 做 reverse-mode autograd
就精确得到上述 Jacobian（包括 GRU 路径和 A/B 对上下文的依赖），因此不需要显式
写 Jacobian-vector product。`scripts/check_iwm_action_jacobian.py` 用有限差分和
显式结构公式双重验证了这一点。

## 2. 策略目标（短时域 + 末端 critic + continuation 加权）

```
J_H(θ) = E[ Σ_{t=0}^{H-1} γ^t C_t r̂_{t+1} + γ^H C_H V_ψ(ξ_H) ]
C_0 = 1,  C_{t+1} = C_t ĉ_{t+1}
```

- 前 H 步奖励由 reward head 预测；
- `ĉ` 为 continuation head 的预测概率（软权重，不采样硬终止）；
- `V_ψ(ξ_H)` 为末端 critic 自举，限制模型偏差沿 BPTT 的累积；
- actor 通过 `∇_θ J_H` 更新，梯度穿过冻结的世界模型（参数冻结、计算图保留）。

这与 MAAC / SuperMimic 的 model-augmented pathwise 优化一致；区别在于
transition 使用了增量 RSSM 的结构化 Jacobian。

## 3. 代码映射

| 方法组件 | 代码位置 |
|---|---|
| 增广状态 `ξ_t` | `rssm.RSSM.get_aug_feat`，`RSSM.aug_feat_size` |
| 增广 transition `F_φ` | `rssm.RSSM.img_step_aug` |
| pathwise actor 目标 | `dreamer.Dreamer._pathwise_actor_loss` |
| 增广特征下的无梯度想象 | `dreamer.Dreamer._imagine` |
| 世界模型 + critic + actor 联合更新 | `dreamer.Dreamer._cal_grad` |
| 推理时的增广状态 | `dreamer.Dreamer.act`（`Δz_t = z_t - z_{t-1}`，回合边界置 0） |
| 多步 IWM 损失 | `_cal_grad` 中 `dyn_multistep` 分支 |
| Jacobian 验证 | `scripts/check_iwm_action_jacobian.py` |

### 冻结机制说明

`clone_and_freeze()` 创建的 `_frozen_*` 模块与在线模块**共享参数存储**，但参数
`requires_grad=False`。因此：

- 对 pathwise 想象做反向传播时，梯度只流向输入（动作），不会写入世界模型 /
  reward / continuation / critic 的参数；
- 优化器更新在线参数时，共享存储让 `_frozen_*` 自动看到最新权重，无需每步同步。

这正是对话中强调的 “freeze parameters, not the computational graph”。

实现上，世界模型 / critic 的损失与 pathwise actor 损失在**同一次 backward** 中计算，
但 actor 损失只经过 `_frozen_*`，因此 actor 梯度使用的是本步更新前的世界模型，
等价于对话伪代码中的交替优化（先更新世界模型/critic，再用旧模型做 actor 更新）。
Continuation 加权由 `Dreamer._pathwise_return` 实现（式 (16)）：

```
J_H = Σ_t γ^t C_t r_{t+1} + γ^H C_H V(ξ_H),   C_0=1, C_{t+1}=C_t c_{t+1}
```

注意 `r_{t+1}` 的权重是 `C_t`（不是 `C_{t+1}`）；终端值权重是 `C_H`。

### 本实现暂未包含的扩展（对话中的后续建议）

- bootstrap ensemble / 不确定性惩罚（Eq. 6.2）；
- sensitivity-aware world-model loss（同时拟合动作导数）；
- 自适应想象时域；
- 显式 Jacobian-vector product 的 adjoint 实现（当前用 autograd，数学上等价）。

这些都是可以在此结构上继续叠加的模块，不影响当前方法的主干。

## 4. 配置项

位于 `configs/model/_base_.yaml`：

```yaml
actor_grad: pathwise        # pathwise | reinforce
use_aug_feat: True          # actor/critic 输入 [z,h,Δz,a_{t-1}] 或 [z,h]
pathwise_batch_size: 256    # 可微 BPTT 使用的起始状态子采样数（0=全部）
pathwise_horizon: null      # 可微想象长度；null -> imag_horizon
pathwise_fp32: True         # pathwise 段关闭 autocast，用 fp32 提升稳定性
dyn_multistep: 2            # K 步 teacher-forced IWM 损失（0 关闭）
loss_scales:
  dyn_multi: 1.0
```

常用组合：

```bash
# 默认：解析梯度 + 增广状态
python train.py env=panda_vision

# 消融：原 REINFORCE / 原特征 / 关闭多步动力学损失
python train.py env=panda_vision model.actor_grad=reinforce \
    model.use_aug_feat=False model.dyn_multistep=0

# 消融：pathwise 但不使用增广特征
python train.py env=panda_vision model.actor_grad=pathwise model.use_aug_feat=False

# 短时域（推荐先试 H=5 或 10）
python train.py env=panda_vision model.pathwise_horizon=5
```

## 5. 验证

```bash
conda activate r2dreamer
python scripts/check_iwm_action_jacobian.py --device cpu
```

预期输出：

```
[autograd vs finite differences] max abs err = ~1e-8
[autograd vs explicit formula]   max abs err = ~1e-15
JACOBIAN CHECK PASSED
```

## 6. 与旧版的差异 / 注意事项

- **actor / critic 输入维度变化**：`use_aug_feat=True` 时输入为
  `2*stoch + deter + act_dim`，旧 checkpoint 不能直接加载，需要重新训练。
- 旧版 REINFORCE 基线可用
  `model.actor_grad=reinforce model.use_aug_feat=False model.dyn_multistep=0` 复现。
- episode 边界（`is_first`）在 `act`、replay 增广特征和多步动力学损失中均按
  `RSSM.observe()` 的 reset 规则处理（`z_{t-1}=a_{t-1}=0`）；跨边界的多步
  训练步会被 mask 掉。
- reward / continuation head 仍使用 `[z, h]`（与原实现一致）；动作对奖励的影响
  通过下一状态间接传播。
- 想象动力学是确定性的（预测均值），随机性只来自 reparameterized actor；
  若要随机 latent rollout，可在 `img_step_aug` 中引入 transition prior。
- 默认 `pathwise_horizon=imag_horizon=15`、`pathwise_batch_size=256`。若显存紧张，
  优先降低 `pathwise_batch_size` 或 `pathwise_horizon`。
