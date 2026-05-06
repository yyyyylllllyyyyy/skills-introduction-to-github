"""Calibration simulation for regression MEMS mapping."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt

from config import PLOTS_DIR, WIDE_HEIGHT, WIDE_WIDTH
from mems_model import MEMSModel, RegressionMEMSModel


def generate_calibration_points(width, height, nx=9, ny=7):
    xs = np.linspace(0, width - 1, nx)
    ys = np.linspace(0, height - 1, ny)
    grid = np.array([(x, y) for y in ys for x in xs], dtype=np.float64)
    return grid


def simulate_voltage_from_pixels(pixels, noise_sigma=0.01, drift=(0, 0)):
    base = MEMSModel(width=WIDE_WIDTH, height=WIDE_HEIGHT)
    volts = np.array([base.pixel_to_voltage(p[0], p[1]) for p in pixels], dtype=np.float64)
    volts += np.array(drift, dtype=np.float64)
    volts += np.random.normal(0, noise_sigma, size=volts.shape)
    return volts


def evaluate_calibration(model, test_pixels, true_voltages):
    preds = np.array([model.predict_voltage(p[0], p[1]) for p in test_pixels], dtype=np.float64)
    errors = np.linalg.norm(preds - true_voltages, axis=1)
    return errors


def plot_calibration_error(errors, save_path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(errors, marker="o", linewidth=1)
    ax[0].set_title("Calibration Error per Point")
    ax[0].set_xlabel("Point index")
    ax[0].set_ylabel("Voltage error")
    ax[1].hist(errors, bins=20)
    ax[1].set_title("Calibration Error Histogram")
    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)


def run_calibration():
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    train_pixels = generate_calibration_points(WIDE_WIDTH, WIDE_HEIGHT)
    train_voltages = simulate_voltage_from_pixels(train_pixels, noise_sigma=0.01, drift=(0.001, -0.001))
    model = RegressionMEMSModel()
    model.fit_pixel_to_voltage(train_pixels, train_voltages)
    model.fit_voltage_to_pixel(train_voltages, train_pixels)
    model.save(PLOTS_DIR / "regression_mems_model.npz")

    test_pixels = generate_calibration_points(WIDE_WIDTH, WIDE_HEIGHT, nx=11, ny=9)
    true_voltages = simulate_voltage_from_pixels(test_pixels, noise_sigma=0.0, drift=(0.001, -0.001))
    errors = evaluate_calibration(model, test_pixels, true_voltages)
    plot_calibration_error(errors, PLOTS_DIR / "calibration_error.png")
    return model, errors
