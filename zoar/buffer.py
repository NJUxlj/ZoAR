"""History buffer H_t for ZoAR query reuse."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Deque, Iterator, List, Optional

import torch


@dataclass
class QueryRecord:
    """Single (u, y) query pair from f(theta_{t-1} + mu * u; xi)."""

    u: dict[str, torch.Tensor]
    y: float
    seed: Optional[int] = None
    theta_snapshot_id: Optional[int] = None
    xi_seed: Optional[int] = None  # x_i seed


Block = List[QueryRecord]


class HistoryBuffer:
    """Rolling buffer H_t with capacity N blocks, each block has K queries."""

    def __init__(self, max_blocks: int) -> None:
        self.max_blocks = max_blocks
        self._blocks: Deque[Block] = deque(maxlen=max_blocks)

    def append_block(self, block: Block) -> None:
        if not block:
            raise ValueError("Cannot append empty query block")
        self._blocks.append(block)

    def flatten(self) -> List[QueryRecord]:
        records: List[QueryRecord] = []
        for block in self._blocks:
            records.extend(block)
        return records

    def __len__(self) -> int:
        return len(self.flatten())

    def num_blocks(self) -> int:
        return len(self._blocks)

    def clear(self) -> None:
        self._blocks.clear()

    def iter_blocks(self) -> Iterator[Block]:
        return iter(self._blocks)
