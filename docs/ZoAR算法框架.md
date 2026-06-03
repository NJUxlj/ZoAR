# ZoAR 算法框架（实现规格书）

> **论文来源：** Qiu et al., *Zeroth-Order Optimization is Secretly Single-Step Policy Optimization*, arXiv:2506.14460, 2025.  
> **采集日期：** 2026-06-02  
> **用途：** 本文档为 **PyTorch + Transformers + Accelerate** 复现 ZoAR 的单一事实来源（SSOT）。实现时以 **Algorithm 1** 与公式 **(12)(13)** 为准；优化器细节与 **R-AdaZO**（Shu et al., ICML 2025, arXiv:2502.01014）对齐。

---

## 1. 问题定义与符号表

### 1.1 优化目标

最小化随机目标（与论文式 (1) 一致）：

$$
\min_{\theta \in \mathbb{R}^d} \; F(\theta) \triangleq \mathbb{E}_{\xi}\big[f(\theta; \xi)\big]
$$

| 符号 | 含义 | 实现备注 |
|------|------|----------|
| $\theta$ | 待优化参数（全量或 LoRA 子集） | `nn.Parameter` 或 LoRA 可训练权重 |
| $\xi$ | 随机性来源（minibatch、dropout 等） | 每个 iteration 采样一个 batch |
| $f(\theta;\xi)$ | **标量** loss（一次前向即可） | `loss.backward()` **不可用** |
| $d$ | $\theta$ 的维度 | LoRA 时 $d$ = 可训练参数总数 |
| $\mu$ | 平滑半径（perturbation scale） | 论文记为 $\mu$，MeZO 文献常记 `eps` |
| $K$ | 每步 **新** 随机方向的查询数 | 每 iteration 新增 $K$ 条 $(u,y)$ |
| $N$ | 历史深度（保留最近 $N$ 个 iteration 的查询块） | buffer 容量 = $N \times K$ |
| $T$ | 总迭代次数 | 外循环 `for t in range(T)` |
| $\eta$ | 学习率 | 与 R-AdaZO 一致 |
| $\beta_1,\beta_2$ | 一阶 / 二阶矩衰减 | 同 Adam 含义 |
| $\zeta$ | 分母稳定项 | 加在 **$v_t$** 上再开方，见 §5 |

### 1.2 与 Vanilla ZOO（MeZO 风格）的关键差异

| 项目 | Vanilla ZOO 式 (2) | ZoAR 式 (12)(13) |
|------|-------------------|------------------|
| 中心点查询 $f(\theta;\xi)$ | **每步需要**（作 baseline） | **不需要**单独中心查询 |
| Baseline | 隐式 $b = f(\theta;\xi)$ | 显式 $b_t = \mathrm{mean}(y \in H_t)$ |
| 梯度求和样本 | 仅当前步 $K$ 个 | 历史中 **全部** $N \times K$ 个（query reuse） |
| 分母 | $K$ | $\|H_t\| - 1$（论文式 (13)，**勿擅自改为 $\|H_t\|$**） |

---

## 2. 理论背景（实现者必读）

实现 **不必** 重写证明，但下列等价关系决定「为什么公式长这样」。

### 2.1 平滑目标 $F_\mu$

$$
F_\mu(\theta) \triangleq \mathbb{E}_{u}\big[F(\theta + \mu u)\big] = \mathbb{E}_{u,\xi}\big[f(\theta + \mu u; \xi)\big] \tag{3}
$$

默认 $u \sim \mathcal{N}(0, I_d)$（论文 §2、Algorithm 1 实验默认）。

### 2.2 与单步 REINFORCE 的等价（Theorem 3.2）

Gaussian ZOO 估计量 (2) 等价于 REINFORCE（baseline $b(\xi)=f(\theta;\xi)$）。ZoAR **故意偏离** 该 baseline，改用历史平均 (12) 以降低方差（§4.1、Theorem B.4）。

### 2.3 Query Reuse 的偏差（Theorem B.3–B.5）

梯度估计 (13) 在 $N \ge 2$ 时 **有偏**：它估计的是 $\frac{1}{N}\sum_{n=1}^{N}\nabla F_\mu(\theta_{t-n})$，而非当前 $\nabla F_\mu(\theta_{t-1})$。

- $N=1$：无跨步 reuse，对当前 $\theta_{t-1}$ **无偏**（仍用 averaged baseline）。
- 大 $N$：方差↓、偏差↑；论文建议小 $\eta$ 或动态缩小 $N$（Appendix F）。

---

## 3. 核心数据结构

### 3.1 历史缓冲区 $H_t$

$$
H_t = \big\{(u_i, y_i)\big\}_{i=1}^{|H_t|}, \quad |H_t| \le N \cdot K
$$

- 每个 **iteration** 产生一块 $B_t = \{(u_{t,k}, y_{t,k})\}_{k=1}^{K}$，其中  
  $y_{t,k} = f(\theta_{t-1} + \mu u_{t,k}; \xi_t)$（注意：查询点在 **更新前** 参数 $\theta_{t-1}$）。
- 更新规则（Algorithm 1 line 5，等价实现）：

$$
H_t \leftarrow (H_{t-1} \setminus B_{t-N}) \cup B_t
$$

当 $t < N$ 时，$B_{t-N}$ 不存在，**不删除**任何块（buffer 逐渐填满至 $N$ 块）。

**推荐实现：** 用 `collections.deque`，`maxlen=N`，每步 `append` 一个 `Block = List[Tuple[u, y, meta]]`。

```python
@dataclass
class QueryRecord:
    u: torch.Tensor          # 与 θ 同 shape 的扰动（或 seed，见 §3.2）
    y: float                 # 标量 loss
    theta_snapshot_id: int   # 可选：记录查询时参数版本，用于调试 bias
    xi_seed: int             # 可选：复现 f(·; ξ) 的 batch seed
```

### 3.2 内存优化：仅存随机种子（论文 §4.1、Appendix F）

与 MeZO 相同，可用种子 $s_{t,k}$ 再生 $u_{t,k} \sim \mathcal{N}(0,I)$，无需存完整 $u$：

```python
def sample_u(rng, shape, device, dtype):
    return torch.randn(shape, generator=rng, device=device, dtype=dtype)
```

**注意：** Query reuse 时 **不能** 用当前 $\theta$ 重算 $y$；必须存 **查询时** 的标量 $y$（或存 $(s, y, \theta_{t-1})$ 若要做 off-policy 诊断）。

---

## 4. 单步算法（Algorithm 1 完整规格）

以下伪代码与论文 Algorithm 1 **逐行对应**，并补充实现细节。

### 4.1 初始化

**输入：** $f,\ \eta,\ \beta_1,\ \beta_2,\ K,\ N,\ \mu,\ \zeta$

**初始化：** $\theta_0,\ m_0 = 0,\ v_0 = 0$（与 $\theta$ 同 shape），$H_0 = \emptyset$

### 4.2 迭代 $t = 1, \ldots, T$

#### Step A — 采样方向

$$
u_{t,k} \stackrel{\text{i.i.d.}}{\sim} \mathcal{N}(0, I_d), \quad k=1,\ldots,K
$$

实现：对每个 $k$ 生成与 **可训练参数展平后** 同维的 $u$，或按 MeZO 对 **每个 LoRA 层** 独立采样后 `torch._utils.flatten` 再还原。

#### Step B — 前向查询（仅正向，无 backward）

$$
y_{t,k} = f(\theta_{t-1} + \mu u_{t,k}; \xi_t)
$$

**LLM：** $\theta_{t-1} + \mu u$ 表示在 LoRA 权重上加扰动后做一次 forward loss（与 Malladi et al. MeZO 相同，仅 forward）。

**并行：** $K$ 次前向可分配到 $K$ 个 GPU / 同一 GPU 顺序执行；各 rank 汇总标量 $y_{t,k}$ 与 $u_{t,k}$（或 seed）。

#### Step C — 更新历史

$$
B_t \leftarrow \{(u_{t,k}, y_{t,k})\}_{k=1}^{K}
$$

$$
H_t \leftarrow (H_{t-1} \setminus B_{t-N}) \cup B_t \quad \text{（若 } t \ge N \text{，删除最旧一块 } B_{t-N}\text{）}
$$

#### Step D — Averaged Baseline（式 12）

$$
b_t = \frac{1}{|H_t|} \sum_{(u,y)\in H_t} y \tag{12}
$$

实现：`bt = mean([rec.y for rec in flatten(H_t)])`，`dtype=float64` 累加更稳。

#### Step E — ZoAR 梯度估计（式 13）

$$
\hat{\nabla} F(\theta_{t-1}) \triangleq g_t = \frac{1}{|H_t| - 1} \sum_{(u,y)\in H_t} \frac{y - b_t}{\mu} \, u \tag{13}
$$

**逐元素实现（推荐）：**

```python
def zoar_gradient(H_t, bt, mu):
    records = flatten(H_t)
    assert len(records) >= 2, "ZoAR 需要 |H_t| >= 2"
    gt = torch.zeros_like(theta_flat)
    denom = len(records) - 1  # 论文为 |H_t| - 1
    for u, y in records:
        coeff = (y - bt) / mu
        gt += coeff * u_flat  # u 与 θ 同结构，先对齐 flatten
    gt /= denom
    return unflatten(gt)
```

**与 Vanilla 式 (2) 对照：** 若 $|H_t|=K$ 且 $N=1$，且 $b_t = \frac{1}{K}\sum y_k$，则 (13) **不等价** 于 (2)（baseline 与分母均不同）。复现 ZoAR 时必须用 (12)(13)。

#### Step F — R-AdaZO 参数更新（Algorithm 1 + Shu et al. 2025b）

一阶矩（对 **梯度估计** $g_t$）：

$$
m_t = \beta_1 m_{t-1} + (1-\beta_1)\, g_t \tag{4-R1}
$$

二阶矩（R-AdaZO 关键：用 **$m_t^2$**，不是 $g_t^2$）：

$$
v_t = \beta_2 v_{t-1} + (1-\beta_2)\, m_t^2 \tag{6-R}
$$

参数更新（元素级）：

$$
\theta_t = \theta_{t-1} - \eta \cdot \frac{m_t}{\sqrt{v_t + \zeta}} \tag{7-R}
$$

**实现检查清单：**

- [ ] `vt` 更新使用 `mt * mt`，**不是** `gt * gt`
- [ ] 分母为 `sqrt(vt + zeta)`，$\zeta$ 在 $v$ **内部** 相加
- [ ] 论文 Algorithm 1 **未写** Adam bias correction；R-AdaZO 原文 Algorithm 2 亦未使用 $\hat{m},\hat{v}$ 偏差修正 → 复现论文实验时 **默认关闭** bias correction
- [ ] 若切换 ZO-AdaMM baseline，将 $v_t$ 改回 $(1-\beta_2)g_t^2$ 即可（§8）

---

## 5. 完整训练循环（Python 结构）

```python
# 依赖: torch, transformers, accelerate
# θ: 仅 LoRA 可训练参数（LLM 实验，见 §7）

optimizer_state = {name: {"m": 0, "v": 0} for name, p in trainable_params()}
history = deque(maxlen=N)  # 每项为 List[QueryRecord] 长度 K

for t in range(1, T + 1):
    xi = next(train_dataloader)  # 当前 batch

    block = []
    for k in range(K):
        u = sample_perturbation(trainable_params, seed=...)
        y = forward_loss(theta, mu, u, xi)  # f(theta_{t-1} + mu*u; xi)
        block.append(QueryRecord(u=u, y=y, ...))
    history.append(block)

    bt = averaged_baseline(history)
    gt = zoar_gradient(history, bt, mu)
    update_theta_r_adazo(gt, eta, beta1, beta2, zeta)
```

---

## 6. 多 GPU 并行（Accelerate）

ZoAR 的并行与 MeZO / 数据并行正交，建议分层：

### 6.1 维度 A — 数据并行（多 batch）

- 使用 `accelerate.Accelerator` 包装模型与 dataloader。
- **每个 rank** 使用 **不同** $\xi$ 计算 $f(\theta;\xi)$ 时，必须在 all-reduce 前约定：
  - **方案 1（推荐）：** 仅 rank 0 采样 $\xi$，broadcast batch 到各 rank，保证所有 rank 对同一 $f$ 一致。
  - **方案 2：** 各 rank 各算各的 $y$，对 $g_t$ 做 `accelerator.reduce(gt, reduction="mean")`。

### 6.2 维度 B — 查询并行（单步 $K$ 次前向）

在同一 iteration、同一 $\theta_{t-1}$、同一 $\xi$ 下，rank $r$ 负责子集 $k \in \{r,\, r+K_{\mathrm{world}},\, \ldots\}$：

$$
g_t^{(r)} = \sum_{\text{local } (u,y)} \frac{y - b_t}{\mu}\, u
$$

$$
g_t = \sum_r g_t^{(r)} \quad \text{（或按样本数加权平均）}
$$

$b_t$ 依赖 **全局** 所有 $(u,y)$：先 `all_gather` 全部 $y$，再算 **同一个** $b_t$，再算 $g_t$。

### 6.3 维度 C — 历史 buffer 一致性

- **所有 rank 共享相同** 的 $H_t$（相同种子序列 + 相同 $\xi$ + 相同 $\theta$）。
- 在 `query` 阶段对 $(u,y)$ 做 `all_gather` 写入 buffer，避免各 rank 历史不一致。

### 6.4 参数更新

- $m_t,\, v_t,\, \theta_t$ 在 all-reduce $g_t$ 后 **各 rank 同步执行相同更新**（或用 DDP 仅包数据、ZO 梯度手动同步）。
- LoRA 参数 `requires_grad=False`，手动写 `param.data -= update`（MeZO 标准做法）。

### 6.5 推荐进程拓扑

| 规模 | 建议 |
|------|------|
| 1 GPU | 顺序 $K$ 次 forward |
| 多 GPU，小 $K$ | DP + 单卡顺序 $K$ |
| 多 GPU，大 $K$ 或 LLM | $K$ 路 forward 并行 + ZeRO/Accelerate 模型分片（若显存紧） |

---

## 7. LLM 微调特化（论文 Appendix D.4、E.3）

### 7.1 实验配置（论文复现）

| 项 | OPT-1.3B / OPT-13B |
|----|---------------------|
| 可训练参数 | **LoRA adapters** |
| 数据集 | SST-2、COPA（GLUE） |
| $\eta$ | `5e-5` |
| $K$ | `2` |
| $\mu$ | `0.01` |
| $N$ | `{15, 50}` |
| batch size | `16` |
| 更新规则 | **R-AdaZO** |
| 基线对比 | Vanilla ZOO（式 (2) + 同更新规则） |

### 7.2 前向与扰动

1. 冻结 backbone，仅 LoRA 可训。
2. 采样 $u$：与 LoRA 权重同 shape 的高斯噪声（或逐层采样再拼接）。
3. **应用扰动：** `param.data.add_(mu * u)` → forward → 记录 `loss.item()` → `param.data.sub_(mu * u)` 恢复。
4. **不要** 对 ZoAR 再额外算 $f(\theta;\xi)$ 除非做 ablation。

### 7.3 Transformers + Accelerate 模块边界

| 模块 | 职责 |
|------|------|
| `peft` / LoRA | 构造可训 $\theta$ |
| `Trainer` 或自定义 loop | **禁用** autograd 更新，手写 ZO 循环 |
| `accelerate` | DDP、梯度/查询 all-reduce、混合精度（可选 fp16 forward） |
| `torch.cuda.amp.autocast` | 仅 forward，注意 loss 标量一致性 |

---

## 8. 可插拔更新规则（论文 §4）

ZoAR 的 **(12)(13)** 与优化器解耦。对比实验使用：

| 更新器 | $m_t$ | $v_t$ |
|--------|---------|---------|
| **R-AdaZO**（默认） | $\beta_1 m_{t-1}+(1-\beta_1)g_t$ | $\beta_2 v_{t-1}+(1-\beta_2)m_t^2$ |
| ZO-AdaMM | 同 Adam | $\beta_2 v_{t-1}+(1-\beta_2)g_t^2$ |
| ZO-SGD | — | $\theta_t \leftarrow \theta_{t-1} - \eta g_t$ |

切换时 **仅改 Step F**，不改 $H_t,\, b_t,\, g_t$。

---

## 9. 非 Gaussian 方向（可选，Theorem 3.3）

若 $u \sim \mathrm{Unif}(S^{d-1})$ 或坐标基向量，估计量 (2) 仍成立但等价于带缩放 $\gamma$ 的 IS-REINFORCE：

$$
\eta_{\mathrm{REINFORCE}} = \eta_{\mathrm{ZOO}} / \gamma
$$

| 分布 | $\gamma$ |
|------|------------|
| $u \sim \mathcal{N}(0,I_d)$ | $1$ |
| $u \sim \mathrm{Unif}(S^{d-1})$ | $\dfrac{2^{1-d/2} e^{-1/2}}{\mu \Gamma(d/2)}$ |
| $u \sim \mathrm{Unif}(\{e_1,\ldots,e_d\})$ | $\dfrac{d e^{-1/2}}{(2\pi\mu^2)^{d/2}}$ |

**默认实现：** Gaussian，$\gamma=1$。

---

## 10. 论文实验超参速查

| 任务 | $d$ / 模型 | $T$ | $\eta$ | $K$ | $\mu$ | $N$ |
|------|-------------|-------|----------|-------|---------|-------|
| 合成函数 | $10^4$ | 20000 | 0.001 | 10 | 0.05 | 6 |
| 对抗攻击 MNIST | CNN | — | 0.01 | 2 | 0.5 | 6 |
| LLM LoRA | OPT-1.3B/13B | 5000 量级 | 5e-5 | 2 | 0.01 | 15 / 50 |

合成函数：Ackley、Levy、Quadratic、Rosenbrock（式 (91)–(94)），最优值均为 0。

---

## 11. 实现陷阱与单元测试建议

1. **$|H_t|-1$ 分母：** $|H_t|=1$ 时未定义；实现中保证 $N \cdot K \ge 2$ 或前几步仅用累积 buffer。
2. **查询点固定为 $\theta_{t-1}$：** 更新后不得用 $\theta_t$ 重算旧 $y$。
3. **$\xi$ 一致性：** 同一 iteration 内 $K$ 次查询应使用 **同一 batch**（除非刻意研究额外方差）。
4. **R-AdaZO 的 $v_t$：** 必须用 $m_t^2$，这是与 Vanilla Adam 最常被写错之处。
5. **偏差监控：** 记录 $\|\theta_t - \theta_{t-N}\|$；若过大可减小 $N$ 或 $\eta$（Theorem B.5）。
6. **数值类型：** $b_t,\, y$ 用 float64 累加；$u$ 与 $\theta$ 同 dtype（bf16/fp32）。
7. **ZoAR w/o history：** 设 $N=1$ 且仍用 (12)(13)，即仅 averaged baseline、无跨步 reuse（论文 Fig.3 对比项）。

### 11.1 最小正确性测试（合成二次函数）

$$
f(\theta) = \frac{1}{2}\|\theta\|^2
$$

取 $d=100$，$\mu=0.01$，$K=4$，$N=2$，ZO-SGD 更新：

- 检查 $b_t$ 等于 buffer 内 $y$ 的均值；
- 检查 $N=1$ 时与手推 (13) 一致；
- 检查关闭 history（$N=1$）时 loss 应单调下降（小 $\eta$）。

---

## 12. 模块划分建议（仓库结构）

```text
ZoAR/
├── zoar/
│   ├── buffer.py      # H_t, QueryRecord, seed 再生
│   ├── estimator.py   # bt (12), gt (13)
│   ├── optimizer.py   # R-AdaZO / ZO-AdaMM / SGD
│   ├── perturb.py     # LoRA / 全参数 加 μu
│   └── trainer.py     # Accelerate 训练循环
├── configs/
│   └── llm_opt_lora.yaml
└── docs/
    └── ZoAR算法框架.md   # 本文档
```

---

## 13. 参考文献

1. Qiu, J. et al. (2025). *Zeroth-Order Optimization is Secretly Single-Step Policy Optimization.* arXiv:2506.14460.
2. Shu, Y. et al. (2025). *Refining Adaptive Zeroth-Order Optimization at Ease (R-AdaZO).* ICML 2025 / arXiv:2502.01014.
3. Malladi, S. et al. (2023). *Fine-Tuning Language Models with Just Forward Passes (MeZO).* NeurIPS 2023.
4. Chen, X. et al. (2019). *ZO-AdaMM.* NeurIPS 2019.

---

## 附录 A：Algorithm 1 与论文原文对照

**Algorithm 1** ZOO with Averaged Baseline and Query Reuse

**Input:** $f,\ \eta,\ \beta_1,\ \beta_2,\ K,\ N$

**Initialize:** $\theta_0,\ m_0,\ v_0,\ H_0 = \emptyset$

**for** $t = 1,\ldots,T$ **do**

1. Sample $\{u_k\}_{k=1}^{K}$
2. Query $y_k = f(\theta_{t-1} + \mu u_k;\ \xi)$
3. $H_t \leftarrow H_{t-1} \setminus H_{t-N} \cup \{(u_k, y_k)\}_{k=1}^{K}$
4. $b_t \leftarrow \dfrac{1}{|H_t|} \sum_{(u,y)\in H_t} y$
5. $g_t \leftarrow \dfrac{1}{|H_t|-1} \sum_{(u,y)\in H_t} \dfrac{(y - b_t)}{\mu}\, u$
6. $m_t \leftarrow \beta_1 m_{t-1} + (1-\beta_1)\, g_t$
7. $v_t \leftarrow \beta_2 v_{t-1} + (1-\beta_2)\, m_t^2$ （R-AdaZO）
8. $\theta_t \leftarrow \theta_{t-1} - \eta \cdot \dfrac{m_t}{\sqrt{v_t + \zeta}}$

**Output:** $\theta_T$

---

## 附录 B：与 Vanilla ZOO 梯度 (2) 的公式对照

**Vanilla（Gaussian，式 2）：**

$$
\hat{\nabla} F(\theta) = \frac{1}{K}\sum_{k=1}^{K} \frac{f(\theta+\mu u_k;\xi) - f(\theta;\xi)}{\mu} u_k
$$

**ZoAR（式 12–13）：**

$$
b_t = \frac{1}{|H_t|}\sum_{(u,y)\in H_t} y
$$

$$
g_t = \frac{1}{|H_t|-1}\sum_{(u,y)\in H_t} \frac{y - b_t}{\mu} u
$$

复现时 **不要** 将 ZoAR 实现为「Vanilla + 历史 $f(\theta)$ 缓存」；二者 baseline 与求和集合不同。
