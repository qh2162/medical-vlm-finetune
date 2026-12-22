"""Consistency checks on the committed result files.

These guard the README numbers: the per-patient out-of-fold
predictions must reproduce the summary metrics, and the calibration /
same-40 summaries must be internally coherent. No downloads, no DICOM.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from finetune.train_heads import volume_metrics

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"

pytestmark = pytest.mark.skipif(
    not (RESULTS / "summary.json").exists(),
    reason="committed results not present")


def _load(name):
    with open(RESULTS / name, encoding="utf-8") as f:
        return json.load(f)


def test_summary_matches_oof_predictions():
    summary = _load("summary.json")
    preds = pd.read_csv(RESULTS / "oof_predictions.csv")
    assert summary["n"] == len(preds) == 422
    assert summary["seed"] == 42
    assert preds["PatientID"].is_unique
    for method, metrics in summary["volume"].items():
        col = f"pred_log10vol_{method}"
        assert col in preds, col
        recomputed = volume_metrics(preds["gt_volume_cm3"].to_numpy(float),
                                    10 ** preds[col].to_numpy(float))
        for key, value in recomputed.items():
            assert metrics[key] == pytest.approx(value, abs=1e-9), (
                method, key)


def test_headline_ordering():
    """The README's headline ordering holds in the committed summary."""
    vol = _load("summary.json")["volume"]
    # Contour geometry beats the frozen-encoder head and partial FT.
    assert (vol["contour_geometry_ridge"]["spearman_rho"]
            > vol["contour_ridge"]["spearman_rho"]
            > vol["contour_last_block_finetune"]["spearman_rho"])
    # Contour input beats raw input for the same head.
    assert (vol["contour_ridge"]["spearman_rho"]
            > vol["raw_ridge"]["spearman_rho"])


def test_calibration_summary_coherent():
    cal = _load("calibration.json")
    assert cal["n"] == 40
    raw = cal["volume"]["raw"]["loo"]
    mult = cal["volume"]["multiplicative"]["loo"]
    # Calibration removes the bias and improves MAE (README table).
    assert raw["median_ratio_pred_over_gt"] < 0.6
    assert mult["median_ratio_pred_over_gt"] == pytest.approx(1.0, abs=0.01)
    assert mult["mae_log10"] < raw["mae_log10"] - 0.08
    assert cal["risk"]["affine"]["mae_percentile_points"] < \
        cal["risk"]["raw"]["mae_percentile_points"]


def test_same40_summary_coherent():
    same40 = _load("same40_comparison.json")
    assert same40["n"] == 40
    vlm = same40["vlm_zero_shot"]
    geo = same40["contour_geometry_ridge"]
    assert geo["spearman_rho"] > vlm["spearman_rho"]
    assert geo["mae_log10"] < vlm["mae_log10"]
    # Same VLM numbers as the calibration file's raw row.
    raw = _load("calibration.json")["volume"]["raw"]["loo"]
    assert vlm["mae_log10"] == pytest.approx(raw["mae_log10"], abs=1e-12)
    assert np.isfinite(vlm["spearman_rho"])
