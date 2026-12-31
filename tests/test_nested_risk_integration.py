"""Integration tests for the nested risk target in train_heads.

Synthetic data only; no cohort, no embeddings file.
"""
import sys

import numpy as np
import pandas as pd
import pytest

from finetune import calibrate_vlm
from finetune.train_heads import (
    oof_predict_per_fold_targets,
    risk_metrics,
    teacher_design,
)


def _feats(n=20):
    rng = np.random.default_rng(0)
    df = pd.DataFrame({
        "age": rng.normal(65, 10, n),
        "clinical.T.Stage": rng.integers(1, 5, n).astype(float),
        "Clinical.N.Stage": rng.integers(0, 4, n).astype(float),
        "Clinical.M.Stage": rng.integers(0, 2, n).astype(float),
        "gender": ["male", "female"] * (n // 2),
    })
    for j in range(46):
        df[f"shape_f{j}"] = rng.normal(size=n)
    return df


def test_teacher_design_is_51_covariates_binarized():
    X, names = teacher_design(_feats())
    assert X.shape == (20, 51)
    assert len(names) == 51
    assert set(np.unique(X[:, names.index("Clinical.M.Stage")])) <= {0.0, 1.0}
    assert set(np.unique(X[:, names.index("gender")])) <= {0.0, 1.0}


def test_per_fold_targets_cover_and_record_alphas():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(50, 6))
    folds = []
    for k in range(5):
        te = np.arange(k, 50, 5)
        tr = np.setdiff1d(np.arange(50), te)
        folds.append((tr, te))
    # Each fold's target is its own affine relabeling; predictions
    # must still cover every patient exactly once.
    y_by_fold = [X[tr, 0] * 10 + 50 + k for k, (tr, _te) in enumerate(folds)]
    pred, alphas = oof_predict_per_fold_targets(X, y_by_fold, folds)
    assert pred.shape == (50,)
    assert np.all(np.isfinite(pred))
    assert len(alphas) == 5 and all(a is not None and a > 0 for a in alphas)


def test_per_fold_targets_reject_misalignment():
    X = np.zeros((10, 3))
    folds = [(np.arange(8), np.arange(8, 10))]
    with pytest.raises(ValueError):
        oof_predict_per_fold_targets(X, [np.zeros(7)], folds)
    with pytest.raises(ValueError):
        oof_predict_per_fold_targets(X, [], folds)


def test_risk_metrics_perfect_prediction():
    eta = np.array([3.0, 2.0, 1.0, 0.0])
    pct = np.array([90.0, 70.0, 30.0, 10.0])
    m = risk_metrics(pct.copy(), eta, pct,
                     np.array([100.0, 200.0, 300.0, 400.0]),
                     np.array([1.0, 1.0, 1.0, 0.0]))
    assert m["spearman_vs_reference_eta"] == pytest.approx(1.0)
    assert m["mae_percentile_points"] == pytest.approx(0.0)
    assert m["survival_c_index"] == pytest.approx(1.0)


def test_calibrate_legacy_fallback_disabled_by_default(monkeypatch):
    # Without --risk-scores and without the explicit opt-in, the CLI
    # must refuse (exit 2) before reading any eval rows, rather than
    # silently using full-cohort apparent percentiles.
    monkeypatch.setattr(sys, "argv",
                        ["calibrate_vlm", "--eval-rows", "missing.csv"])
    with pytest.raises(SystemExit) as exc:
        calibrate_vlm.main()
    assert exc.value.code == 2
