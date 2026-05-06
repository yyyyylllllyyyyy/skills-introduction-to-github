"""Camera simulation models for wide and fovea channels."""
from __future__ import annotations

from typing import Tuple
import cv2
import numpy as np

from config import (
    BLUR_KERNEL,
    FOVEA_CROP_HEIGHT,
    FOVEA_CROP_WIDTH,
    FOVEA_HEIGHT,
    FOVEA_WIDTH,
    NOISE_SIGMA,
    WIDE_HEIGHT,
    WIDE_WIDTH,
)


class WideCamera:
    """Wide-angle camera model using resize + optional degradation."""

    def __init__(self, width: int = WIDE_WIDTH, height: int = WIDE_HEIGHT, noise_sigma: float = NOISE_SIGMA, blur_kernel: int = BLUR_KERNEL):
        self.width = width
        self.height = height
        self.noise_sigma = noise_sigma
        self.blur_kernel = blur_kernel

    def capture(self, scene: np.ndarray) -> np.ndarray:
        """Capture wide image from high-resolution scene."""
        wide = cv2.resize(scene, (self.width, self.height), interpolation=cv2.INTER_AREA)
        if self.blur_kernel and self.blur_kernel > 1:
            k = self.blur_kernel if self.blur_kernel % 2 == 1 else self.blur_kernel + 1
            wide = cv2.GaussianBlur(wide, (k, k), 0)
        if self.noise_sigma > 0:
            noise = np.random.normal(0, self.noise_sigma, wide.shape).astype(np.float32)
            wide = np.clip(wide.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return wide

    @staticmethod
    def wide_to_scene(px: float, py: float, wide_shape: Tuple[int, int], scene_shape: Tuple[int, int]) -> Tuple[float, float]:
        """Map wide pixel to scene pixel coordinates."""
        ww, wh = wide_shape
        sw, sh = scene_shape
        return px * sw / ww, py * sh / wh

    @staticmethod
    def scene_to_wide(sx: float, sy: float, scene_shape: Tuple[int, int], wide_shape: Tuple[int, int]) -> Tuple[float, float]:
        """Map scene pixel to wide pixel coordinates."""
        sw, sh = scene_shape
        ww, wh = wide_shape
        return sx * ww / sw, sy * wh / sh


class FoveaCamera:
    """Fovea camera model by local scene crop and upsample."""

    def __init__(self, crop_w: int = FOVEA_CROP_WIDTH, crop_h: int = FOVEA_CROP_HEIGHT, out_w: int = FOVEA_WIDTH, out_h: int = FOVEA_HEIGHT):
        self.crop_w = crop_w
        self.crop_h = crop_h
        self.out_w = out_w
        self.out_h = out_h

    def capture(self, scene: np.ndarray, center_x: float, center_y: float):
        """Capture fovea image and return crop box as (x, y, w, h)."""
        h, w = scene.shape[:2]
        x1 = int(round(center_x - self.crop_w / 2))
        y1 = int(round(center_y - self.crop_h / 2))
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = min(w, x1 + self.crop_w)
        y2 = min(h, y1 + self.crop_h)
        crop = scene[y1:y2, x1:x2]
        if crop.size == 0:
            crop = np.zeros((self.crop_h, self.crop_w, 3), dtype=np.uint8)
        fovea = cv2.resize(crop, (self.out_w, self.out_h), interpolation=cv2.INTER_CUBIC)
        return fovea, (x1, y1, x2 - x1, y2 - y1)
