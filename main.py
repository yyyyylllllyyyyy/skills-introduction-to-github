"""Main entry for FoveaCam++-style dual-camera active gaze simulation."""
from __future__ import annotations

import time
from pathlib import Path

import cv2
from tqdm import tqdm

import config
from camera_model import FoveaCamera, WideCamera
from calibration import run_calibration
from mems_model import MEMSModel
from metrics import MetricsRecorder
from renderer import Renderer
from scheduler import RoundRobinScheduler
from stabilization import Stabilizer
from tracker import MultiObjectTracker
from utils import center_of_roi, ensure_dirs, setup_logger


def main():
    logger = setup_logger()
    ensure_dirs([config.DATA_DIR, config.RESULTS_DIR, config.WIDE_DIR, config.FOVEA_DIR, config.MATCHED_DIR, config.PLOTS_DIR])

    if not config.INPUT_VIDEO_PATH.exists():
        logger.error(f"Missing video: {config.INPUT_VIDEO_PATH}. Please place your video at data/input.mp4")
        return

    logger.info("Running calibration simulation...")
    _, cal_errors = run_calibration()
    logger.info(f"Calibration done. Mean error={cal_errors.mean():.6f}")

    cap = cv2.VideoCapture(str(config.INPUT_VIDEO_PATH))
    if not cap.isOpened():
        logger.error(f"Cannot open input video: {config.INPUT_VIDEO_PATH}")
        return

    ret, first_scene = cap.read()
    if not ret:
        logger.error("Cannot read first frame from input video.")
        return

    wide_cam = WideCamera()
    fovea_cam = FoveaCamera()
    mems = MEMSModel(config.WIDE_WIDTH, config.WIDE_HEIGHT)
    scheduler = RoundRobinScheduler()
    stabilizer = Stabilizer(config.SMOOTHING_K, config.DELAY_MS)
    recorder = MetricsRecorder()
    renderer = Renderer()

    first_wide = wide_cam.capture(first_scene)
    tracker = MultiObjectTracker(config.TRACKER_TYPE)
    init_rois = tracker.select_rois(first_wide)
    if not init_rois:
        logger.error("No ROIs selected. Exit.")
        return
    tracker.init(first_wide, init_rois)

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = None

    pbar = tqdm(total=max(0, total_frames - 1), desc="Simulating")
    frame_idx = 0
    while True:
        ret, scene = cap.read()
        if not ret:
            break
        frame_idx += 1
        wide = wide_cam.capture(scene)
        rois = tracker.update(wide)
        target_id, active_roi = scheduler.select(rois)

        vx, vy = 0.0, 0.0
        pred = (0.0, 0.0)
        fovea, crop_box = fovea_cam.capture(scene, scene.shape[1] / 2, scene.shape[0] / 2)
        matched = renderer.make_matched_crop(wide, None)

        if active_roi is not None:
            cx, cy = center_of_roi(active_roi)
            if config.ENABLE_STABILIZATION:
                pred = stabilizer.update(cx, cy, time.perf_counter())
            else:
                pred = (cx, cy)
            vx, vy = mems.pixel_to_voltage(*pred)
            scene_cx, scene_cy = wide_cam.wide_to_scene(pred[0], pred[1], (wide.shape[1], wide.shape[0]), (scene.shape[1], scene.shape[0]))
            fovea, crop_box = fovea_cam.capture(scene, scene_cx, scene_cy)
            matched = renderer.make_matched_crop(wide, active_roi)
            recorder.update(frame_idx, target_id, (cx, cy), pred, crop_box)
        else:
            recorder.update(frame_idx, None, (0, 0), (0, 0), (0, 0, 1, 1))

        vis = renderer.draw_rois(wide, rois, active_roi=active_roi, vx=vx, vy=vy, stabilized=config.ENABLE_STABILIZATION)
        composed = renderer.compose_display(vis, fovea, matched)
        if writer is None:
            h, w = composed.shape[:2]
            writer = renderer.create_video_writer(config.OUTPUT_VIDEO_PATH, config.OUTPUT_FPS, (w, h))

        writer.write(composed)
        if frame_idx % 10 == 0:
            renderer.save_frame(config.WIDE_DIR / f"wide_{frame_idx:06d}.jpg", vis)
            renderer.save_frame(config.FOVEA_DIR / f"fovea_{frame_idx:06d}.jpg", fovea)
            renderer.save_frame(config.MATCHED_DIR / f"matched_{frame_idx:06d}.jpg", matched)

        cv2.imshow("FoveaCamSim", composed)
        key = cv2.waitKey(1) & 0xFF
        if key == 27:
            logger.info("ESC pressed, stopping.")
            break
        pbar.update(1)

    pbar.close()
    cap.release()
    if writer is not None:
        writer.release()
    cv2.destroyAllWindows()

    recorder.save_csv(config.RESULTS_DIR / "metrics.csv")
    recorder.plot_errors(config.PLOTS_DIR / "tracking_error.png")
    recorder.plot_scan_counts(config.PLOTS_DIR / "scan_counts.png")
    summary = recorder.compute_summary()
    logger.info(f"Summary: {summary}")


if __name__ == "__main__":
    main()
