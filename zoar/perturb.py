"""Parameter perturbation utilities for zeroth-order forward queries."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn as nn


class ParamManager:
    """Manage trainable parameters for ZO perturbation and gradient unflatten."""

    def __init__(self, params: List[nn.Parameter]) -> None:
        self.params = list(params)
        if not self.params:
            raise ValueError("ParamManager requires at least one trainable parameter")
        self._shapes = [p.shape for p in self.params]
        self._numels = [p.numel() for p in self.params]
        self._offsets = [0]
        for n in self._numels[:-1]:
            self._offsets.append(self._offsets[-1] + n)
        self.total_numel = sum(self._numels)

    @classmethod
    def from_named_parameters(
        cls, named_params: Iterator[Tuple[str, nn.Parameter]]
    ) -> "ParamManager":
        params = [p for _, p in named_params if p.requires_grad]
        return cls(params)

    @classmethod
    def from_module(cls, module: nn.Module, trainable_only: bool = True) -> "ParamManager":
        if trainable_only:
            params = [p for p in module.parameters() if p.requires_grad]
        else:
            params = list(module.parameters())
        return cls(params)

    def sample_perturbation(
        self,
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Sample u ~ N(0, I) with same structure as trainable params."""
        perturbations: Dict[str, torch.Tensor] = {}
        for i, param in enumerate(self.params):
            dev = device or param.device
            dt = dtype or param.dtype
            u = torch.randn(
                param.shape,
                generator=generator,
                device=dev,
                dtype=dt,
            )
            perturbations[f"param_{i}"] = u
        return perturbations

    def sample_perturbation_named(
        self,
        names: List[str],
        generator: Optional[torch.Generator] = None,
        device: Optional[torch.device] = None,
        dtype: Optional[torch.dtype] = None,
    ) -> Dict[str, torch.Tensor]:
        """Sample perturbation keyed by parameter names."""
        name_to_param = {n: p for n, p in zip(names, self.params)}
        perturbations: Dict[str, torch.Tensor] = {}
        for name, param in name_to_param.items():
            dev = device or param.device
            dt = dtype or param.dtype
            perturbations[name] = torch.randn(
                param.shape,
                generator=generator,
                device=dev,
                dtype=dt,
            )
        return perturbations

    def flatten_perturbation(self, u: Dict[str, torch.Tensor]) -> torch.Tensor:
        """Flatten perturbation dict to 1D vector."""
        flat_parts = []
        for i in range(len(self.params)):
            key = f"param_{i}"
            if key in u:
                flat_parts.append(u[key].reshape(-1))
            else:
                # Support name-keyed dicts
                for k, v in u.items():
                    if v.shape == self.params[i].shape:
                        flat_parts.append(v.reshape(-1))
                        break
                else:
                    raise KeyError(f"Missing perturbation for param_{i}")
        return torch.cat(flat_parts)

    def unflatten_gradient(self, grad_flat: torch.Tensor) -> List[torch.Tensor]:
        """Unflatten 1D gradient to list aligned with params."""
        grads: List[torch.Tensor] = []
        offset = 0
        for shape, numel in zip(self._shapes, self._numels):
            grads.append(grad_flat[offset : offset + numel].view(shape))
            offset += numel
        return grads

    def apply_perturbation(self, u: Dict[str, torch.Tensor], mu: float) -> None:
        """theta <- theta + mu * u (in-place). No-op when u is empty."""
        if not u:
            return
        for i, param in enumerate(self.params):
            key = f"param_{i}"
            if key in u:
                param.data.add_(mu * u[key])
            else:
                for k, v in u.items():
                    if v.shape == param.shape:
                        param.data.add_(mu * v)
                        break

    def remove_perturbation(self, u: Dict[str, torch.Tensor], mu: float) -> None:
        """Restore theta after perturbation (in-place). No-op when u is empty."""
        if not u:
            return
        for i, param in enumerate(self.params):
            key = f"param_{i}"
            if key in u:
                param.data.sub_(mu * u[key])
            else:
                for k, v in u.items():
                    if v.shape == param.shape:
                        param.data.sub_(mu * v)
                        break

    @contextmanager
    def perturbed(
        self, u: Dict[str, torch.Tensor], mu: float
    ) -> Iterator[None]:
        """Context manager: apply mu*u, yield, then restore."""
        self.apply_perturbation(u, mu)
        try:
            yield
        finally:
            self.remove_perturbation(u, mu)


def forward_loss(
    loss_fn: Callable[[], torch.Tensor],
    param_manager: ParamManager,
    u: Dict[str, torch.Tensor],
    mu: float,
) -> float:
    """Compute f(theta + mu*u; xi) with a single forward pass, no backward."""
    with param_manager.perturbed(u, mu):
        with torch.no_grad():
            loss = loss_fn()
    return float(loss.item())
