"""Tracking modules including OpenCV multi-object tracker and PyTorch detector stub."""
from __future__ import annotations

from typing import List, Tuple
import cv2


def _create_tracker(tracker_type: str):
    t = tracker_type.upper()
    if hasattr(cv2, "legacy"):
        if t == "CSRT" and hasattr(cv2.legacy, "TrackerCSRT_create"):
            return cv2.legacy.TrackerCSRT_create()
        if t == "KCF" and hasattr(cv2.legacy, "TrackerKCF_create"):
            return cv2.legacy.TrackerKCF_create()
        if t == "MOSSE" and hasattr(cv2.legacy, "TrackerMOSSE_create"):
            return cv2.legacy.TrackerMOSSE_create()
    if t == "CSRT":
        return cv2.TrackerCSRT_create()
    if t == "KCF":
        return cv2.TrackerKCF_create()
    if t == "MOSSE":
        return cv2.TrackerMOSSE_create()
    raise ValueError(f"Unsupported tracker: {tracker_type}")


class MultiObjectTracker:
    """OpenCV-based multi-object tracker manager."""

    def __init__(self, tracker_type: str = "CSRT"):
        self.tracker_type = tracker_type
        self.trackers = []

    def init(self, frame, rois: List[Tuple[int, int, int, int]]):
        self.trackers = []
        for roi in rois:
            trk = _create_tracker(self.tracker_type)
            trk.init(frame, tuple(roi))
            self.trackers.append(trk)

    def update(self, frame):
        alive = []
        rois = []
        for trk in self.trackers:
            ok, box = trk.update(frame)
            if ok:
                roi = tuple(int(v) for v in box)
                rois.append(roi)
                alive.append(trk)
        self.trackers = alive
        return rois

    def select_rois(self, frame):
        rois = cv2.selectROIs("Select ROIs (ENTER to confirm, ESC to finish)", frame, fromCenter=False, showCrosshair=True)
        cv2.destroyWindow("Select ROIs (ENTER to confirm, ESC to finish)")
        return [tuple(map(int, r)) for r in rois]


class TorchDetector:
    """Placeholder for deep-learning detector.

    Future extension: integrate YOLO / Faster R-CNN / custom torch model.
    """

    def __init__(self, model=None):
        self.model = model

    def detect(self, frame):
        return []
