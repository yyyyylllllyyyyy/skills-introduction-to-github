"""Global configuration for FoveaCamSim."""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
WIDE_DIR = RESULTS_DIR / "wide"
FOVEA_DIR = RESULTS_DIR / "fovea"
MATCHED_DIR = RESULTS_DIR / "matched_crop"
PLOTS_DIR = RESULTS_DIR / "plots"
OUTPUT_VIDEO_PATH = RESULTS_DIR / "output_video.mp4"
INPUT_VIDEO_PATH = DATA_DIR / "input.mp4"

# Wide camera parameters
WIDE_WIDTH = 1280
WIDE_HEIGHT = 720
WIDE_FOV_X = 14.26
WIDE_FOV_Y = 10.69

# Fovea camera parameters
FOVEA_WIDTH = 640
FOVEA_HEIGHT = 480
FOVEA_FOV_X = 1.06
FOVEA_FOV_Y = 0.79
FOVEA_CROP_WIDTH = 320
FOVEA_CROP_HEIGHT = 240

# MEMS scan parameters
MEMS_RANGE_X = 10.63
MEMS_RANGE_Y = 7.92
MEMS_VX_RANGE = (-1.0, 1.0)
MEMS_VY_RANGE = (-1.0, 1.0)

# Simulation parameters
NOISE_SIGMA = 2.0
BLUR_KERNEL = 3
TRACKER_TYPE = "CSRT"
OUTPUT_FPS = 30
ENABLE_STABILIZATION = True
DELAY_MS = 20
SMOOTHING_K = 0.8
