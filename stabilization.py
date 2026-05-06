"""Motion stabilization and delay compensation module."""
from __future__ import annotations


class Stabilizer:
    """Estimate velocity with exponential smoothing and predict delayed position."""

    def __init__(self, smoothing_k=0.8, delay_ms=20):
        self.k = smoothing_k
        self.delay_s = delay_ms / 1000.0
        self.reset()

    def reset(self):
        self.prev = None
        self.prev_t = None
        self.vx = 0.0
        self.vy = 0.0

    def update(self, cx, cy, timestamp):
        if self.prev is None or self.prev_t is None:
            self.prev = (cx, cy)
            self.prev_t = timestamp
            return cx, cy
        dt = max(1e-6, timestamp - self.prev_t)
        obs_vx = (cx - self.prev[0]) / dt
        obs_vy = (cy - self.prev[1]) / dt
        self.vx = (1 - self.k) * obs_vx + self.k * self.vx
        self.vy = (1 - self.k) * obs_vy + self.k * self.vy
        pred_x = cx + self.vx * self.delay_s
        pred_y = cy + self.vy * self.delay_s
        self.prev = (cx, cy)
        self.prev_t = timestamp
        return pred_x, pred_y
