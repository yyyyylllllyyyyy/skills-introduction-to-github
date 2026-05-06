"""MEMS control mapping models."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from config import MEMS_RANGE_X, MEMS_RANGE_Y, MEMS_VX_RANGE, MEMS_VY_RANGE, WIDE_HEIGHT, WIDE_WIDTH


class MEMSModel:
    """Linear geometry-based MEMS mapping model."""

    def __init__(self, width: int = WIDE_WIDTH, height: int = WIDE_HEIGHT):
        self.width = width
        self.height = height

    def pixel_to_voltage(self, px: float, py: float):
        nx = np.clip(px / (self.width - 1), 0.0, 1.0)
        ny = np.clip(py / (self.height - 1), 0.0, 1.0)
        vx = MEMS_VX_RANGE[0] + nx * (MEMS_VX_RANGE[1] - MEMS_VX_RANGE[0])
        vy = MEMS_VY_RANGE[0] + ny * (MEMS_VY_RANGE[1] - MEMS_VY_RANGE[0])
        return float(vx), float(vy)

    def voltage_to_pixel(self, vx: float, vy: float):
        nx = (vx - MEMS_VX_RANGE[0]) / (MEMS_VX_RANGE[1] - MEMS_VX_RANGE[0])
        ny = (vy - MEMS_VY_RANGE[0]) / (MEMS_VY_RANGE[1] - MEMS_VY_RANGE[0])
        return float(nx * (self.width - 1)), float(ny * (self.height - 1))

    def pixel_to_angle(self, px: float, py: float):
        theta_x = (px / (self.width - 1) - 0.5) * MEMS_RANGE_X
        theta_y = (py / (self.height - 1) - 0.5) * MEMS_RANGE_Y
        return float(theta_x), float(theta_y)

    def angle_to_pixel(self, theta_x: float, theta_y: float):
        px = (theta_x / MEMS_RANGE_X + 0.5) * (self.width - 1)
        py = (theta_y / MEMS_RANGE_Y + 0.5) * (self.height - 1)
        return float(px), float(py)


class RegressionMEMSModel:
    """Polynomial regression mapping model for pixel<->voltage."""

    def __init__(self):
        self.k1 = None
        self.k2 = None
        self.k3 = None
        self.k4 = None

    def _feat_p(self, p):
        px, py = p[:, 0], p[:, 1]
        return np.column_stack([px, py, px * py, np.ones_like(px)])

    def _feat_v(self, v):
        vx, vy = v[:, 0], v[:, 1]
        return np.column_stack([vx, vy, vx * vy, np.ones_like(vx)])

    def fit_pixel_to_voltage(self, pixels, voltages):
        x = self._feat_p(np.asarray(pixels, dtype=np.float64))
        y = np.asarray(voltages, dtype=np.float64)
        self.k1, *_ = np.linalg.lstsq(x, y[:, 0], rcond=None)
        self.k2, *_ = np.linalg.lstsq(x, y[:, 1], rcond=None)

    def fit_voltage_to_pixel(self, voltages, pixels):
        x = self._feat_v(np.asarray(voltages, dtype=np.float64))
        y = np.asarray(pixels, dtype=np.float64)
        self.k3, *_ = np.linalg.lstsq(x, y[:, 0], rcond=None)
        self.k4, *_ = np.linalg.lstsq(x, y[:, 1], rcond=None)

    def predict_voltage(self, px, py):
        f = np.array([px, py, px * py, 1.0], dtype=np.float64)
        return float(f @ self.k1), float(f @ self.k2)

    def predict_pixel(self, vx, vy):
        f = np.array([vx, vy, vx * vy, 1.0], dtype=np.float64)
        return float(f @ self.k3), float(f @ self.k4)

    def save(self, path):
        path = Path(path)
        np.savez(path, k1=self.k1, k2=self.k2, k3=self.k3, k4=self.k4)

    def load(self, path):
        data = np.load(Path(path), allow_pickle=False)
        self.k1 = data["k1"]
        self.k2 = data["k2"]
        self.k3 = data["k3"]
        self.k4 = data["k4"]
