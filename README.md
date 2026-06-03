# ZoAR

**Zeroth-Order Optimization with Averaged Baseline and Query Reuse**

PyTorch 复现 [Qiu et al., 2025](https://arxiv.org/abs/2506.14460) 的 ZoAR 算法，优化器默认对齐 [R-AdaZO](https://arxiv.org/abs/2502.01014)（Shu et al., ICML 2025）。

## 算法要点

- **无需** 每步单独查询中心点 `f(θ; ξ)`（与 MeZO 式 Vanilla ZOO 不同）
- 历史平均 baseline：`b_t = mean(y ∈ H_t)`（式 12）
- Query reuse 梯度：`g_t = (1/(|H_t|-1)) Σ ((y - b_t)/μ) u`（式 13）
- 默认 **R-AdaZO** 更新：`v_t` 使用 `m_t²` 而非 `g_t²`

## 目录结构

```
ZoAR/
├── zoar/
│   ├── buffer.py      # H_t, QueryRecord
│   ├── estimator.py   # b_t (12), g_t (13)
│   ├── optimizer.py   # R-AdaZO / ZO-AdaMM / ZO-SGD
│   ├── perturb.py     # μu 扰动与前向查询
│   ├── trainer.py     # 训练循环（支持 Accelerate）
│   ├── synthetic.py   # 合成 benchmark
│   └── llm_utils.py   # LoRA + GLUE 工具
├── scripts/
│   ├── run_from_config.py   # 从 YAML 一键启动
│   ├── train_synthetic.py
│   ├── train_llm.py
│   └── evaluate.py
├── run.sh                   # Shell 一键入口
├── configs/
├── tests/
└── docs/ZoAR算法框架.md
```

## 安装

```bash
cd ZoAR
pip install -e ".[llm,dev]"
```

## 快速开始

### 0. 从 YAML 一键启动（推荐）

```bash
# 合成函数
python scripts/run_from_config.py --config configs/synthetic_quadratic.yaml

# 或使用 shell 入口
chmod +x run.sh
./run.sh --config synthetic_quadratic.yaml

# 覆盖部分超参
./run.sh --config llm_opt_lora.yaml --set T=100 --set lr=1e-4

# 训练后自动评估
./run.sh --config synthetic_quadratic.yaml --eval

# 仅查看合并后的配置（不训练）
python scripts/run_from_config.py --config synthetic_quadratic.yaml --dry-run
```

`--config` 支持三种写法：绝对路径、`configs/xxx.yaml`、或仅文件名（自动在 `configs/` 下查找）。

### 1. 合成函数（验证 Algorithm 1）

```bash
python scripts/train_synthetic.py \
  --func quadratic --dim 100 --T 500 --K 4 --N 2 \
  --mu 0.01 --lr 0.001 --update-rule zo_sgd \
  --output outputs/synthetic_quadratic.json
```

评估：

```bash
python scripts/evaluate.py --mode synthetic \
  --func quadratic --checkpoint outputs/synthetic_quadratic.json
```

### 2. LLM LoRA 微调

```bash
python scripts/train_llm.py \
  --model-name facebook/opt-125m \
  --task sst2 --batch-size 16 \
  --T 500 --K 2 --N 15 --mu 0.01 --lr 5e-5 \
  --output-dir outputs/sst2_zoar
```

评估：

```bash
python scripts/evaluate.py --mode llm \
  --model-path outputs/sst2_zoar/final \
  --task sst2 --split validation
```

### 3. 单元测试

```bash
pytest tests/ -v
```

## 超参参考（论文）

| 任务 | η | K | μ | N |
|------|---|---|---|---|
| LLM LoRA (OPT) | 5e-5 | 2 | 0.01 | 15 / 50 |
| 合成 Quadratic | 0.001 | 10 | 0.05 | 6 |

详见 `docs/ZoAR算法框架.md` 与 `configs/`。

## 切换更新规则

```python
from zoar.optimizer import UpdateRule

# R-AdaZO（默认）
config.update_rule = UpdateRule.R_ADAZO

# Vanilla ZOO 梯度 + 同更新器（对比实验）
config.use_vanilla_zoo = True
```

## 引用

```bibtex
@article{qiu2025zoar,
  title={Zeroth-Order Optimization is Secretly Single-Step Policy Optimization},
  author={Qiu, J. and others},
  journal={arXiv:2506.14460},
  year={2025}
}
```
