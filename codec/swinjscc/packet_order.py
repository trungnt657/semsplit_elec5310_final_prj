"""Give canonical codec groups a shared, one-based priority-slot numbering."""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class PacketOrder:
    """groups[i] is the one-based canonical group in transmitted slot i+1."""
    groups: tuple[int, ...]

    def __post_init__(self):
        if tuple(sorted(self.groups)) != tuple(range(1, 9)):
            raise ValueError("expected a permutation of canonical groups 1 through 8")

    def transmit(self, canonical):
        if canonical.ndim != 3 or canonical.shape[1] != 8:
            raise ValueError("expected eight canonical packet payloads per frame")
        return canonical[:, [g - 1 for g in self.groups]]

    def restore(self, slots, received):
        """Drop erased bytes, then return payloads and flags in canonical order."""
        if slots.ndim != 3 or slots.shape[1] != 8 or received.shape != slots.shape[:2]:
            raise ValueError("expected eight slots and eight receipt flags per frame")
        inverse = [self.groups.index(g) for g in range(1, 9)]
        arrived = torch.where(received.bool()[:, :, None], slots, 0)
        return arrived[:, inverse], received[:, inverse]
