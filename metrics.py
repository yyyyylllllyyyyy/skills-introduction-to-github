"""Metrics recorder and analysis plots."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import csv

import matplotlib.pyplot as plt
import numpy as np


class MetricsRecorder:
    """Collect simulation frame-level and summary metrics."""

    def __init__(self):
        self.records = []
        self.scan_counts = Counter()
        self.fail_count = 0

    def update(self, frame_idx, target_id, roi_center, pred_center, crop_box):
        if target_id is None:
            self.fail_count += 1
            return
        cx, cy = roi_center
        px, py = pred_center
        x, y, w, h = crop_box
        crop_cx, crop_cy = x + w / 2.0, y + h / 2.0
        err = float(np.hypot(px - cx, py - cy))
        self.scan_counts[target_id] += 1
        self.records.append({
            "frame_idx": frame_idx,
            "target_id": target_id,
            "roi_cx": cx,
            "roi_cy": cy,
            "pred_cx": px,
            "pred_cy": py,
            "crop_cx": crop_cx,
            "crop_cy": crop_cy,
            "error": err,
        })

    def compute_summary(self):
        n = len(self.records)
        errs = [r["error"] for r in self.records]
        return {
            "valid_frames": n,
            "tracking_failures": self.fail_count,
            "mean_error": float(np.mean(errs)) if errs else 0.0,
            "max_error": float(np.max(errs)) if errs else 0.0,
            "scan_counts": dict(self.scan_counts),
        }

    def save_csv(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = ["frame_idx", "target_id", "roi_cx", "roi_cy", "pred_cx", "pred_cy", "crop_cx", "crop_cy", "error"]
        with path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(self.records)

    def plot_errors(self, save_path):
        errs = [r["error"] for r in self.records]
        plt.figure(figsize=(8, 4))
        plt.plot(errs)
        plt.title("Prediction Offset Error")
        plt.xlabel("Valid frame index")
        plt.ylabel("Pixels")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()

    def plot_scan_counts(self, save_path):
        if not self.scan_counts:
            return
        ids = sorted(self.scan_counts.keys())
        vals = [self.scan_counts[i] for i in ids]
        plt.figure(figsize=(6, 4))
        plt.bar([f"T{i+1}" for i in ids], vals)
        plt.title("Target Scan Counts")
        plt.ylabel("Frames")
        plt.tight_layout()
        plt.savefig(save_path, dpi=150)
        plt.close()
