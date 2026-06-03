"""Synthetic benchmark functions for ZoAR validation."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn


def quadratic_loss(theta: nn.Parameter) -> Callable[[], torch.Tensor]:
    """f(theta) = 0.5 * ||theta||^2, optimum at 0."""

    def loss_fn() -> torch.Tensor:
        return 0.5 * (theta ** 2).sum()

    return loss_fn


def ackley_loss(theta: nn.Parameter, a: float = 20.0, b: float = 0.2, c: float = 2 * 3.141592653589793) -> Callable[[], torch.Tensor]:
    """Ackley function, global minimum f=0 at origin."""

    def loss_fn() -> torch.Tensor:
        d = theta.numel()
        x = theta
        sum1 = (x ** 2).sum()
        sum2 = (torch.cos(c * x)).sum()
        term1 = -a * torch.exp(-b * torch.sqrt(sum1 / d))
        term2 = -torch.exp(sum2 / d)
        return term1 + term2 + a + torch.exp(torch.tensor(1.0, device=x.device, dtype=x.dtype))

    return loss_fn


def levy_loss(theta: nn.Parameter) -> Callable[[], torch.Tensor]:
    """Levy function, global minimum f=0 at (1,...,1)."""

    def loss_fn() -> torch.Tensor:
        x = theta
        w = 1.0 + (x - 1.0) / 4.0
        d = x.numel()
        term1 = torch.sin(torch.pi * w[0]) ** 2
        term2 = ((w[-1] - 1) ** 2) * (1 + torch.sin(2 * torch.pi * w[-1]) ** 2)
        term3 = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        for i in range(d - 1):
            wi = w[i]
            term3 = term3 + (wi - 1) ** 2 * (1 + 10 * torch.sin(torch.pi * wi + 1) ** 2)
        return term1 + term3 + term2

    return loss_fn


def rosenbrock_loss(theta: nn.Parameter) -> Callable[[], torch.Tensor]:
    """Rosenbrock function, global minimum f=0 at (1,...,1)."""

    def loss_fn() -> torch.Tensor:
        x = theta
        d = x.numel()
        total = torch.tensor(0.0, device=x.device, dtype=x.dtype)
        for i in range(d - 1):
            total = total + 100 * (x[i + 1] - x[i] ** 2) ** 2 + (1 - x[i]) ** 2
        return total

    return loss_fn


SYNTHETIC_FUNCTIONS = {
    "quadratic": quadratic_loss,
    "ackley": ackley_loss,
    "levy": levy_loss,
    "rosenbrock": rosenbrock_loss,
}


def make_synthetic_theta(dim: int, init_scale: float = 1.0, device: str = "cpu", dtype: torch.dtype = torch.float32) -> nn.Parameter:
    """Create a trainable parameter vector for synthetic optimization."""
    theta = nn.Parameter(torch.randn(dim, device=device, dtype=dtype) * init_scale)
    return theta
