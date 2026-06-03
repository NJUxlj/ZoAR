"""ZoAR: Zeroth-Order Optimization with Averaged Baseline and Query Reuse."""

from zoar.buffer import HistoryBuffer, QueryRecord
from zoar.estimator import averaged_baseline, zoar_gradient
from zoar.optimizer import UpdateRule, ZoAROptimizer
from zoar.trainer import ZoARTrainer

__all__ = [
    "HistoryBuffer",
    "QueryRecord",
    "averaged_baseline",
    "zoar_gradient",
    "UpdateRule",
    "ZoAROptimizer",
    "ZoARTrainer",
]

__version__ = "0.1.0"
