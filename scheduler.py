"""Target scheduling policies for active fovea scan."""
from __future__ import annotations


class RoundRobinScheduler:
    """Round-robin scheduler over tracked targets."""

    def __init__(self):
        self.idx = 0

    def select(self, rois):
        if not rois:
            return None, None
        i = self.idx % len(rois)
        self.idx += 1
        return i, rois[i]


class PriorityScheduler:
    """Area-priority scheduler; larger ROI gets higher priority."""

    def select(self, rois):
        if not rois:
            return None, None
        best_idx = max(range(len(rois)), key=lambda i: rois[i][2] * rois[i][3])
        return best_idx, rois[best_idx]
