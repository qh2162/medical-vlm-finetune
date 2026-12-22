"""Smoke tests: metrics and calibration logic on synthetic data."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from finetune.calibrate_vlm import fit_predict
from finetune.train_heads import c_index, volume_metrics


def test_volume_metrics_perfect():
    gt = np.array([1.0, 10.0, 100.0, 400.0])
    m = volume_metrics(gt, gt)
    assert m["mae_log10"] == 0 and m["frac_within_2x"] == 1
    assert abs(m["median_ratio_pred_over_gt"] - 1) < 1e-9


def test_c_index_direction():
    times = np.array([100.0, 200.0, 300.0, 400.0])
    events = np.ones(4)
    assert c_index(times, events, np.array([4.0, 3.0, 2.0, 1.0])) == 1.0
    assert c_index(times, events, np.array([1.0, 2.0, 3.0, 4.0])) == 0.0


def test_calibration_recovers_scale():
    rng = np.random.default_rng(0)
    y = rng.uniform(0, 2.5, 60)          # log10 true volume
    x = y - 0.3 + rng.normal(0, 0.05, 60)  # VLM underestimates by ~2x
    pred = fit_predict("multiplicative", x[:40], y[:40], x[40:])
    assert np.mean(np.abs(pred - y[40:])) < 0.1
    pred2 = fit_predict("log_linear", x[:40], y[:40], x[40:])
    assert np.mean(np.abs(pred2 - y[40:])) < 0.1


if __name__ == "__main__":
    test_volume_metrics_perfect()
    test_c_index_direction()
    test_calibration_recovers_scale()
    print("smoke tests passed")
