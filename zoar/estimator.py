"""ZoAR gradient estimator: averaged baseline (12) and gradient (13)."""

from __future__ import annotations

from typing import Dict, List, Union

import torch

from zoar.buffer import HistoryBuffer, QueryRecord
from zoar.perturb import ParamManager


def averaged_baseline(
    history: Union[HistoryBuffer, List[QueryRecord]],
) -> float:
    """
    Compute averaged baseline b_t = mean(y) over all records in H_t.  (Eq. 12)
    Uses float64 accumulation for numerical stability.
    """
    if isinstance(history, HistoryBuffer):
        records = history.flatten()
    else:
        records = history

    if not records:
        raise ValueError("Cannot compute baseline on empty history")

    total = sum(float(r.y) for r in records)
    return total / len(records)


def zoar_gradient(
    history: Union[HistoryBuffer, List[QueryRecord]],
    bt: float,
    mu: float,
    param_manager: ParamManager,
    device: torch.device | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Compute ZoAR gradient estimate g_t.  (Eq. 13)

    g_t = (1 / (|H_t| - 1)) * sum_{(u,y) in H_t} ((y - b_t) / mu) * u

    Denominator is |H_t| - 1 per paper; do NOT change to |H_t|.
    """
    if isinstance(history, HistoryBuffer):
        records = history.flatten()
    else:
        records = history

    n = len(records)
    if n < 2:
        raise ValueError(f"ZoAR requires |H_t| >= 2, got {n}")

    ref_param = param_manager.params[0]
    dev = device or ref_param.device
    dt = ref_param.dtype

    grad_flat = torch.zeros(param_manager.total_numel, device=dev, dtype=dt)
    denom = n - 1

    for record in records:
        u_flat = param_manager.flatten_perturbation(record.u)
        coeff = (record.y - bt) / mu
        grad_flat.add_(coeff * u_flat)

    grad_flat.div_(denom)

    grad_list = param_manager.unflatten_gradient(grad_flat)
    return {f"param_{i}": g for i, g in enumerate(grad_list)}


def vanilla_zoo_gradient(
    records: List[QueryRecord],
    center_loss: float,
    mu: float,
    param_manager: ParamManager,
    device: torch.device | None = None,
) -> Dict[str, torch.Tensor]:
    """
    Vanilla ZOO gradient (Eq. 2) for baseline comparison.

    g = (1/K) * sum_k ((f(theta+mu*u_k) - f(theta)) / mu) * u_k
    """
    if not records:
        raise ValueError("Vanilla ZOO requires at least one query")

    ref_param = param_manager.params[0]
    dev = device or ref_param.device
    dt = ref_param.dtype

    grad_flat = torch.zeros(param_manager.total_numel, device=dev, dtype=dt)
    k = len(records)

    for record in records:
        u_flat = param_manager.flatten_perturbation(record.u)
        coeff = (record.y - center_loss) / mu
        grad_flat.add_(coeff * u_flat)

    grad_flat.div_(k)

    grad_list = param_manager.unflatten_gradient(grad_flat)
    return {f"param_{i}": g for i, g in enumerate(grad_list)}
