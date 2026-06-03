"""ZoAR parameter update rules: R-AdaZO, ZO-AdaMM, ZO-SGD."""

from __future__ import annotations

from enum import Enum
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from zoar.perturb import ParamManager


class UpdateRule(str, Enum):
    R_ADAZO = "r_adazo"
    ZO_ADAMM = "zo_adamm"
    ZO_SGD = "zo_sgd"


class ZoAROptimizer:
    """
    Manual zeroth-order optimizer (no autograd).

    Default update rule is R-AdaZO (Shu et al., 2025):
      m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
      v_t = beta2 * v_{t-1} + (1 - beta2) * m_t^2   # NOT g_t^2
      theta_t = theta_{t-1} - eta * m_t / sqrt(v_t + zeta)
    """

    def __init__(
        self,
        param_manager: ParamManager,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        zeta: float = 1e-8,
        update_rule: UpdateRule = UpdateRule.R_ADAZO,
    ) -> None:
        self.param_manager = param_manager
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.zeta = zeta
        self.update_rule = update_rule

        self._m: List[torch.Tensor] = []
        self._v: List[torch.Tensor] = []
        self._init_state()

    def _init_state(self) -> None:
        self._m = [
            torch.zeros_like(p, memory_format=torch.preserve_format)
            for p in self.param_manager.params
        ]
        self._v = [
            torch.zeros_like(p, memory_format=torch.preserve_format)
            for p in self.param_manager.params
        ]

    def reset_state(self) -> None:
        self._init_state()

    def step(self, grad: Dict[str, torch.Tensor]) -> None:
        """Apply one parameter update from gradient dict keyed param_0, param_1, ..."""
        params = self.param_manager.params

        for i, param in enumerate(params):
            key = f"param_{i}"
            if key not in grad:
                raise KeyError(f"Gradient missing for {key}")

            g = grad[key]
            m = self._m[i]
            v = self._v[i]

            m.mul_(self.beta1).add_(g, alpha=1.0 - self.beta1)

            if self.update_rule == UpdateRule.R_ADAZO:
                v.mul_(self.beta2).addcmul_(m, m, value=1.0 - self.beta2)
            elif self.update_rule == UpdateRule.ZO_ADAMM:
                v.mul_(self.beta2).addcmul_(g, g, value=1.0 - self.beta2)
            elif self.update_rule == UpdateRule.ZO_SGD:
                param.data.sub_(self.lr * g)
                continue
            else:
                raise ValueError(f"Unknown update rule: {self.update_rule}")

            if self.update_rule != UpdateRule.ZO_SGD:
                update = self.lr * m / torch.sqrt(v + self.zeta)
                param.data.sub_(update)

    def get_state_dict(self) -> dict:
        return {
            "m": [t.clone() for t in self._m],
            "v": [t.clone() for t in self._v],
            "lr": self.lr,
            "beta1": self.beta1,
            "beta2": self.beta2,
            "zeta": self.zeta,
            "update_rule": self.update_rule.value,
        }

    def load_state_dict(self, state: dict) -> None:
        self._m = [t.clone() for t in state["m"]]
        self._v = [t.clone() for t in state["v"]]
        self.lr = state["lr"]
        self.beta1 = state["beta1"]
        self.beta2 = state["beta2"]
        self.zeta = state["zeta"]
        self.update_rule = UpdateRule(state["update_rule"])
