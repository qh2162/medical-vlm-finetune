"""Unit tests for the core functions (no DICOM, no PyTorch, no downloads)."""
import numpy as np
import pytest

from finetune.calibrate_vlm import fit_predict
from finetune.extract_embeddings import to_tensor
from finetune.render import largest_slice_rgb
from finetune.train_heads import (
    c_index,
    contour_geometry,
    make_head,
    oof_predict,
    volume_metrics,
)

# ---------------------------------------------------------------- metrics


def test_volume_metrics_known_values():
    gt = np.array([10.0, 100.0])
    pred = np.array([20.0, 50.0])  # 2x over, 2x under
    m = volume_metrics(gt, pred)
    assert m["mae_log10"] == pytest.approx(np.log10(2))
    assert m["bias_log10"] == pytest.approx(0.0)
    assert m["median_ratio_pred_over_gt"] == pytest.approx(1.25)
    # Just inside 2x counts; just outside does not.
    m2 = volume_metrics(gt, np.array([19.0, 210.0]))
    assert m2["frac_within_2x"] == 0.5


def test_volume_metrics_systematic_underestimate():
    gt = np.array([10.0, 40.0, 160.0])
    m = volume_metrics(gt, gt / 2)
    assert m["median_ratio_pred_over_gt"] == pytest.approx(0.5)
    assert m["bias_log10"] == pytest.approx(-np.log10(2))
    assert m["spearman_rho"] == pytest.approx(1.0)  # ranking intact


def test_c_index_censoring_and_ties():
    times = np.array([100.0, 200.0, 300.0])
    events = np.array([1.0, 0.0, 1.0])  # middle patient censored
    # Comparable pairs: (100 vs later) and none for the censored patient
    # as the earlier member; risk order correct -> C = 1.
    assert c_index(times, events, np.array([3.0, 2.0, 1.0])) == 1.0
    # All risks tied -> every comparable pair counts one half.
    assert c_index(times, events, np.array([1.0, 1.0, 1.0])) == 0.5


def test_c_index_no_comparable_pairs_is_nan():
    assert np.isnan(c_index(np.array([100.0]), np.array([0.0]),
                            np.array([1.0])))


# ------------------------------------------------------------- calibration


def test_fit_predict_raw_is_identity():
    x = np.array([0.5, 1.0, 1.5])
    assert np.array_equal(fit_predict("raw", x, x + 1, x), x)


def test_fit_predict_multiplicative_exact_offset():
    x_tr = np.array([0.0, 1.0, 2.0])
    y_tr = x_tr + 0.3
    pred = fit_predict("multiplicative", x_tr, y_tr, np.array([1.0]))
    assert pred[0] == pytest.approx(1.3)


def test_fit_predict_isotonic_is_monotone():
    rng = np.random.default_rng(7)
    x_tr = np.sort(rng.uniform(0, 2.5, 50))
    y_tr = x_tr + 0.25 + rng.normal(0, 0.03, 50)
    x_te = np.linspace(-0.5, 3.0, 20)  # includes out-of-range points
    pred = fit_predict("isotonic", x_tr, y_tr, x_te)
    assert np.all(np.diff(pred) >= 0)
    assert np.all(np.isfinite(pred))  # clipped, not extrapolated


def test_fit_predict_unknown_method_raises():
    with pytest.raises(ValueError):
        fit_predict("nope", np.zeros(3), np.zeros(3), np.zeros(3))


# --------------------------------------------------------- contour geometry


def _tensor_with_red_box(n=2):
    """Normalized tensors: gray background, red rectangle for patient 0."""
    x = np.zeros((n, 3, 224, 224), np.float32)
    x[0, 0, 50:100, 60:120] = 2.0   # R >> G: contour pixels
    x[0, 1, 50:100, 60:120] = -2.0
    return x


def test_contour_geometry_shape_and_counts():
    feats = contour_geometry(_tensor_with_red_box())
    assert feats.shape == (2, 12)
    # Patient 0: 50x60 red box at every threshold.
    assert feats[0, 0] == pytest.approx(np.log1p(50 * 60))
    assert feats[0, 1] == pytest.approx(49 / 224)  # bbox height fraction
    assert feats[0, 2] == pytest.approx(59 / 224)  # bbox width fraction
    # Patient 1: no contour -> all zeros.
    assert np.all(feats[1] == 0)


# ------------------------------------------------------------------- heads


def test_make_head_unknown_raises():
    with pytest.raises(ValueError):
        make_head("svm")


def test_oof_predict_covers_every_patient_once():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 5))
    y = X[:, 0] * 2 + rng.normal(0, 0.1, 40)
    folds = [(np.arange(40) % 4 != k, np.arange(40) % 4 == k)
             for k in range(4)]
    folds = [(np.where(tr)[0], np.where(te)[0]) for tr, te in folds]
    pred = oof_predict(X, y, folds, "ridge")
    assert pred.shape == (40,)
    assert np.all(np.isfinite(pred))
    assert np.corrcoef(pred, y)[0, 1] > 0.9


# ---------------------------------------------------------------- rendering


def _synthetic_volume():
    vol = np.full((64, 64, 5), 40.0, np.float32)  # soft-tissue HU
    mask = np.zeros((64, 64, 5), bool)
    mask[20:40, 20:40, 2] = True  # largest tumor on slice 2
    mask[30:35, 30:35, 0] = True
    return vol, mask, [1.0, 1.0]


def test_largest_slice_rgb_contour_vs_raw():
    vol, mask, ps = _synthetic_volume()
    contour = largest_slice_rgb(vol, mask, ps, "contour", size=128)
    raw = largest_slice_rgb(vol, mask, ps, "raw", size=128)
    assert contour.shape == (128, 128, 3) and contour.dtype == np.uint8
    # Red contour pixels exist only in the contour condition.
    red = (contour[:, :, 0] > 200) & (contour[:, :, 1] < 80)
    assert red.sum() > 0
    assert not ((raw[:, :, 0] > 200) & (raw[:, :, 1] < 80)).any()


def test_largest_slice_rgb_bad_condition_raises():
    vol, mask, ps = _synthetic_volume()
    with pytest.raises(ValueError):
        largest_slice_rgb(vol, mask, ps, "annotated")


def test_largest_slice_rgb_empty_mask_raises():
    # Both conditions render the GTV-selected slice; an empty mask has
    # no largest-tumor slice and must not silently render slice 0.
    vol, _mask, ps = _synthetic_volume()
    empty = np.zeros(vol.shape, bool)
    for condition in ("contour", "raw"):
        with pytest.raises(ValueError, match="empty GTV mask"):
            largest_slice_rgb(vol, empty, ps, condition, size=128)


def test_to_tensor_shape_and_normalization():
    rgb = np.full((512, 512, 3), 255, np.uint8)  # white
    x = to_tensor(rgb)
    assert x.shape == (3, 224, 224) and x.dtype == np.float32
    # (1 - mean) / std per channel for a white image.
    assert x[0, 0, 0] == pytest.approx((1 - 0.485) / 0.229, abs=1e-5)
    assert x[2, 0, 0] == pytest.approx((1 - 0.406) / 0.225, abs=1e-5)
