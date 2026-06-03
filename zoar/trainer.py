"""ZoAR training loop with optional Accelerate multi-GPU support."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import torch
import torch.nn as nn

from zoar.buffer import HistoryBuffer, QueryRecord
from zoar.estimator import averaged_baseline, vanilla_zoo_gradient, zoar_gradient
from zoar.optimizer import UpdateRule, ZoAROptimizer
from zoar.perturb import ParamManager, forward_loss

logger = logging.getLogger(__name__)


@dataclass
class ZoARConfig:
    """Hyperparameters for ZoAR (Algorithm 1)."""

    lr: float = 1e-3
    mu: float = 0.01
    K: int = 2
    N: int = 15
    T: int = 1000
    beta1: float = 0.9
    beta2: float = 0.999
    zeta: float = 1e-8
    update_rule: UpdateRule = UpdateRule.R_ADAZO
    seed: int = 42
    use_vanilla_zoo: bool = False
    log_every: int = 10


@dataclass
class TrainStepResult:
    step: int
    loss_at_theta: Optional[float]
    baseline: float
    grad_norm: float
    history_size: int
    block_losses: List[float] = field(default_factory=list)


class ZoARTrainer:
    """
    Core ZoAR training loop implementing Algorithm 1.

    Each iteration:
      A. Sample K directions u_{t,k}
      B. Query y_{t,k} = f(theta_{t-1} + mu * u_{t,k}; xi_t)
      C. Update history H_t
      D. Compute b_t (Eq. 12)
      E. Compute g_t (Eq. 13)
      F. R-AdaZO update (Eq. 4-R, 6-R, 7-R)
    """

    def __init__(
        self,
        param_manager: ParamManager,
        loss_fn_factory: Callable[[], Callable[[], torch.Tensor]],
        config: ZoARConfig,
        accelerator=None,
    ) -> None:
        self.param_manager = param_manager
        self.loss_fn_factory = loss_fn_factory
        self.config = config
        self.accelerator = accelerator

        self.optimizer = ZoAROptimizer(
            param_manager=param_manager,
            lr=config.lr,
            beta1=config.beta1,
            beta2=config.beta2,
            zeta=config.zeta,
            update_rule=config.update_rule,
        )
        self.history = HistoryBuffer(max_blocks=config.N)
        self._rng = torch.Generator()
        self._rng.manual_seed(config.seed)
        self._step = 0
        self._theta_version = 0

    @property
    def step(self) -> int:
        return self._step

    def _sync_block(self, block: List[QueryRecord]) -> List[QueryRecord]:
        """All-gather query block across ranks for buffer consistency."""
        if self.accelerator is None or self.accelerator.num_processes == 1:
            return block

        gathered = self.accelerator.gather_for_metrics(
            [{"y": r.y, "seed": r.seed} for r in block]
        )
        if self.accelerator.is_main_process:
            synced: List[QueryRecord] = []
            for item in gathered:
                seed = item["seed"]
                gen = torch.Generator()
                gen.manual_seed(int(seed))
                u = self.param_manager.sample_perturbation(generator=gen)
                synced.append(
                    QueryRecord(
                        u=u,
                        y=float(item["y"]),
                        seed=int(seed),
                        theta_snapshot_id=self._theta_version,
                    )
                )
            return synced
        return block

    def _sync_gradient(self, grad: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        if self.accelerator is None or self.accelerator.num_processes == 1:
            return grad

        synced: Dict[str, torch.Tensor] = {}
        for key, g in grad.items():
            reduced = self.accelerator.reduce(g, reduction="mean")
            synced[key] = reduced
        return synced

    def _sync_baseline(self, bt: float, all_ys: List[float]) -> float:
        if self.accelerator is None or self.accelerator.num_processes == 1:
            return bt

        ys_tensor = torch.tensor(all_ys, device=self.param_manager.params[0].device)
        gathered = self.accelerator.gather(ys_tensor)
        return float(gathered.mean().item())

    def train_step(self, xi_seed: Optional[int] = None) -> TrainStepResult:
        """Execute one ZoAR iteration."""
        self._step += 1
        cfg = self.config

        loss_fn = self.loss_fn_factory()
        block: List[QueryRecord] = []

        for k in range(cfg.K):
            seed = (xi_seed if xi_seed is not None else self._rng.initial_seed()) + self._step * cfg.K + k
            gen = torch.Generator()
            gen.manual_seed(seed)
            u = self.param_manager.sample_perturbation(generator=gen)
            y = forward_loss(loss_fn, self.param_manager, u, cfg.mu)
            block.append(
                QueryRecord(
                    u=u,
                    y=y,
                    seed=seed,
                    theta_snapshot_id=self._theta_version,
                    xi_seed=xi_seed,
                )
            )

        if self.accelerator is not None and self.accelerator.num_processes > 1:
            block = self._sync_block(block)

        self.history.append_block(block)

        records = self.history.flatten()
        bt = averaged_baseline(records)

        if len(records) < 2:
            grad_norm = 0.0
            grad = {f"param_{i}": torch.zeros_like(p) for i, p in enumerate(self.param_manager.params)}
        elif cfg.use_vanilla_zoo:
            with torch.no_grad():
                center_loss = float(loss_fn().item())
            grad = vanilla_zoo_gradient(block, center_loss, cfg.mu, self.param_manager)
        else:
            grad = zoar_gradient(records, bt, cfg.mu, self.param_manager)

        grad = self._sync_gradient(grad)
        grad_norm = float(
            torch.sqrt(
                sum((g ** 2).sum() for g in grad.values())
            ).item()
        )

        self.optimizer.step(grad)
        self._theta_version += 1

        loss_at_theta: Optional[float] = None
        with torch.no_grad():
            loss_at_theta = float(loss_fn().item())

        return TrainStepResult(
            step=self._step,
            loss_at_theta=loss_at_theta,
            baseline=bt,
            grad_norm=grad_norm,
            history_size=len(records),
            block_losses=[r.y for r in block],
        )

    def train(
        self,
        num_steps: Optional[int] = None,
        callback: Optional[Callable[[TrainStepResult], None]] = None,
    ) -> List[TrainStepResult]:
        """Run training for T steps."""
        steps = num_steps or self.config.T
        results: List[TrainStepResult] = []

        for t in range(steps):
            result = self.train_step()
            results.append(result)

            if callback is not None:
                callback(result)
            elif (t + 1) % self.config.log_every == 0:
                logger.info(
                    "step=%d loss=%.6f baseline=%.6f grad_norm=%.4f |H|=%d",
                    result.step,
                    result.loss_at_theta or 0.0,
                    result.baseline,
                    result.grad_norm,
                    result.history_size,
                )

        return results

    def get_trainable_module_params(self) -> List[nn.Parameter]:
        return self.param_manager.params
