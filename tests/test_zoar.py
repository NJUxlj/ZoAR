"""Unit tests for ZoAR estimator and optimizer."""

import pytest
import torch

from zoar.buffer import HistoryBuffer, QueryRecord
from zoar.estimator import averaged_baseline, zoar_gradient
from zoar.optimizer import UpdateRule, ZoAROptimizer
from zoar.perturb import ParamManager


def _make_records(param_manager, ys, seed_base=0):
    records = []
    for i, y in enumerate(ys):
        gen = torch.Generator()
        gen.manual_seed(seed_base + i)
        u = param_manager.sample_perturbation(generator=gen)
        records.append(QueryRecord(u=u, y=y))
    return records


def test_averaged_baseline():
    theta = torch.nn.Parameter(torch.randn(10))
    pm = ParamManager([theta])
    records = _make_records(pm, [1.0, 2.0, 3.0, 4.0])
    bt = averaged_baseline(records)
    assert abs(bt - 2.5) < 1e-9


def test_zoar_gradient_denominator_and_shape():
    """Check |H|-1 denominator and gradient shape."""
    d = 5
    theta = torch.nn.Parameter(torch.ones(d) * 2.0)
    pm = ParamManager([theta])

    gen = torch.Generator()
    records = []
    for k in range(4):
        gen.manual_seed(k + 1)
        u = pm.sample_perturbation(generator=gen)
        perturbed = theta.data + 0.01 * pm.unflatten_gradient(pm.flatten_perturbation(u))[0]
        y = float(0.5 * (perturbed ** 2).sum().item())
        records.append(QueryRecord(u=u, y=y))

    bt = averaged_baseline(records)
    mu = 0.01
    grad = zoar_gradient(records, bt, mu, pm)
    g = grad["param_0"]

    assert g.shape == theta.shape
    assert g.norm().item() > 0

    with pytest.raises(ValueError):
        zoar_gradient(records[:1], bt, mu, pm)


def test_history_buffer_max_blocks():
    theta = torch.nn.Parameter(torch.randn(3))
    pm = ParamManager([theta])
    buf = HistoryBuffer(max_blocks=2)

    for block_id in range(3):
        block = _make_records(pm, [float(block_id)], seed_base=block_id * 10)
        buf.append_block(block)

    assert buf.num_blocks() == 2
    records = buf.flatten()
    assert len(records) == 2
    assert records[0].y == 1.0
    assert records[1].y == 2.0


def test_r_adazo_uses_mt_squared():
    theta = torch.nn.Parameter(torch.ones(3))
    pm = ParamManager([theta])
    opt = ZoAROptimizer(pm, lr=0.1, update_rule=UpdateRule.R_ADAZO)

    grad = {"param_0": torch.ones_like(theta)}
    opt.step(grad)

    assert opt._v[0].min() >= 0
    # After one step with g=1, m=(1-beta1), v=(1-beta2)*m^2
    expected_m = 0.1
    expected_v = 0.001 * (0.1 ** 2)
    assert abs(opt._m[0][0].item() - expected_m) < 1e-5
    assert abs(opt._v[0][0].item() - expected_v) < 1e-5


def test_quadratic_loss_decreases_n1():
    """N=1 ZoAR with zo_sgd should decrease quadratic loss."""
    from zoar.synthetic import make_synthetic_theta, quadratic_loss
    from zoar.trainer import ZoARConfig, ZoARTrainer

    theta = make_synthetic_theta(50, init_scale=0.5)
    pm = ParamManager([theta])
    loss_fn = quadratic_loss(theta)

    config = ZoARConfig(lr=0.001, mu=0.01, K=4, N=1, T=30, update_rule=UpdateRule.ZO_SGD, log_every=100)
    trainer = ZoARTrainer(pm, lambda: loss_fn, config)

    initial = float(loss_fn().item())
    results = trainer.train()
    final = results[-1].loss_at_theta or initial
    assert final < initial
