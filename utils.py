"""Utility helpers for filesystem, geometry, and logging."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Tuple
import logging

import cv2
import numpy as np


def setup_logger(name: str = "FoveaCamSim") -> logging.Logger:
    """Create and return a console logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        fmt = logging.Formatter("[%(asctime)s] [%(levelname)s] %(message)s", "%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def ensure_dirs(paths: Iterable[Path]) -> None:
    """Create directories if they do not exist."""
    for p in paths:
        p.mkdir(parents=True, exist_ok=True)


def clamp_box(x: int, y: int, w: int, h: int, img_w: int, img_h: int) -> Tuple[int, int, int, int]:
    """Clamp a bounding box within image boundaries."""
    x = max(0, min(x, img_w - 1))
    y = max(0, min(y, img_h - 1))
    w = max(1, min(w, img_w - x))
    h = max(1, min(h, img_h - y))
    return x, y, w, h


def center_of_roi(roi: Tuple[float, float, float, float]) -> Tuple[float, float]:
    """Return ROI center from (x, y, w, h)."""
    x, y, w, h = roi
    return x + w / 2.0, y + h / 2.0


def safe_resize(img: np.ndarray, size: Tuple[int, int]) -> np.ndarray:
    """Resize image with fallback for invalid input arrays."""
    if img is None or img.size == 0:
        return np.zeros((size[1], size[0], 3), dtype=np.uint8)
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
