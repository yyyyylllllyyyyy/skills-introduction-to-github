"""Visualization rendering and output composition."""
from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np


class Renderer:
    """Render ROI overlays and composited output panes."""

    def draw_rois(self, frame, rois, active_roi=None, vx=None, vy=None, stabilized=False):
        vis = frame.copy()
        for i, roi in enumerate(rois):
            x, y, w, h = [int(v) for v in roi]
            color = (0, 0, 255) if (active_roi is not None and roi == active_roi) else (0, 255, 0)
            cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)
            cv2.putText(vis, f"T{i+1}", (x, max(20, y - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        if vx is not None and vy is not None:
            cv2.putText(vis, f"Vx={vx:.3f}, Vy={vy:.3f}", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
        cv2.putText(vis, f"Stabilization: {'ON' if stabilized else 'OFF'}", (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        return vis

    def make_matched_crop(self, wide_img, roi):
        if roi is None:
            return np.zeros((240, 320, 3), dtype=np.uint8)
        x, y, w, h = [int(v) for v in roi]
        h0, w0 = wide_img.shape[:2]
        x = max(0, min(x, w0 - 1)); y = max(0, min(y, h0 - 1))
        w = max(1, min(w, w0 - x)); h = max(1, min(h, h0 - y))
        crop = wide_img[y:y+h, x:x+w]
        return cv2.resize(crop, (320, 240), interpolation=cv2.INTER_LINEAR)

    def compose_display(self, wide_vis, fovea_img, matched_crop):
        wide_panel = cv2.resize(wide_vis, (960, 540))
        right_top = cv2.resize(fovea_img, (320, 270))
        right_bottom = cv2.resize(matched_crop, (320, 270))
        right = np.vstack([right_top, right_bottom])
        return np.hstack([wide_panel, right])

    def create_video_writer(self, path, fps, frame_size):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        return cv2.VideoWriter(str(path), fourcc, fps, frame_size)

    def save_frame(self, path, frame):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), frame)
