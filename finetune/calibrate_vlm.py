"""Calibration layer on zero-shot VLM outputs (companion eval, n=40).

The VLM ranks volume well (rho 0.85) but underestimates it by ~half.
Can a learned correction, fitted on part of the patients and tested
held-out, fix the calibration without touching the VLM weights?
Methods: global multiplicative factor, log-log linear regression,
isotonic regression on log volume. Evaluation: 5-fold CV repeated
with 20 seeds (n=40 is small; report mean +/- sd across repeats),
plus leave-one-out. Same for the risk percentile impression
(affine correction toward the Cox percentile).
"""
from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, LeaveOneOut

from .train_heads import load_oof_risk_percentile, volume_metrics


def fit_predict(
    method: str,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_te: np.ndarray,
) -> np.ndarray:
    """Fit a calibration correction on train pairs, apply it to test.

    Args:
        method: ``"raw"`` (identity), ``"multiplicative"`` (one
            parameter: median log10 offset), ``"log_linear"`` (linear
            regression in log10 space), or ``"isotonic"`` (isotonic
            regression in log10 space, clipped outside the train range).
        x_tr: VLM-estimated log10 volumes (cm3) for training patients.
        y_tr: Measured log10 volumes (cm3) for training patients.
        x_te: VLM-estimated log10 volumes to correct.

    Returns:
        Corrected log10 volumes, same shape as ``x_te``.

    Raises:
        ValueError: If ``method`` is not one of the four above.
    """
    if method == "raw":
        return x_te.copy()
    if method == "multiplicative":
        return x_te + np.median(y_tr - x_tr)
    if method == "log_linear":
        m = LinearRegression().fit(x_tr.reshape(-1, 1), y_tr)
        return m.predict(x_te.reshape(-1, 1))
    if method == "isotonic":
        m = IsotonicRegression(out_of_bounds="clip").fit(x_tr, y_tr)
        return m.predict(x_te)
    raise ValueError(method)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-rows", required=True,
                    help="medical-vlm-eval results/eval_rows.csv")
    ap.add_argument("--out", default="results/calibration.json",
                    help="output JSON path (default: %(default)s)")
    ap.add_argument("--risk-scores", default=None,
                    help="cross-fitted OOF scores CSV (procova-simulation "
                         "results/oof_scores.csv); when given, the risk "
                         "reference percentile is recomputed from "
                         "score_combined instead of the eval-rows "
                         "cox_percentile column")
    ap.add_argument("--allow-legacy-apparent-fallback",
                    action="store_true",
                    help="explicitly opt in to the legacy fallback that "
                         "uses the eval-rows cox_percentile column "
                         "(full-cohort apparent Cox scores) when "
                         "--risk-scores is omitted. Disabled by default: "
                         "apparent scores leak held-out outcomes into "
                         "the risk reference.")
    args = ap.parse_args()
    if not args.risk_scores and not args.allow_legacy_apparent_fallback:
        ap.error("--risk-scores is required: the legacy fallback to "
                 "the eval-rows cox_percentile column uses full-cohort "
                 "apparent Cox scores and leaks held-out outcomes. "
                 "Pass --risk-scores, or explicitly opt in with "
                 "--allow-legacy-apparent-fallback.")
    df = pd.read_csv(args.eval_rows)
    gt = df["shape_volume_cm3"].to_numpy(float)
    vlm = df["vlm_estimated_volume_cm3"].to_numpy(float)
    x, y = np.log10(vlm), np.log10(gt)
    methods = ("raw", "multiplicative", "log_linear", "isotonic")
    out: dict = {"n": len(df), "volume": {}, "risk": {}}
    for method in methods:
        # leave-one-out
        pred = np.full(len(df), np.nan)
        for tr, te in LeaveOneOut().split(x):
            pred[te] = fit_predict(method, x[tr], y[tr], x[te])
        loo = volume_metrics(gt, 10 ** pred)
        # repeated 5-fold
        maes, ratios, within = [], [], []
        for seed in range(20):
            p = np.full(len(df), np.nan)
            for tr, te in KFold(5, shuffle=True, random_state=seed).split(x):
                p[te] = fit_predict(method, x[tr], y[tr], x[te])
            m = volume_metrics(gt, 10 ** p)
            maes.append(m["mae_log10"])
            ratios.append(m["median_ratio_pred_over_gt"])
            within.append(m["frac_within_2x"])
        out["volume"][method] = {
            "loo": loo,
            "repeated_5fold_mae_log10_mean": float(np.mean(maes)),
            "repeated_5fold_mae_log10_sd": float(np.std(maes)),
            "repeated_5fold_median_ratio_mean": float(np.mean(ratios)),
            "repeated_5fold_frac_within_2x_mean": float(np.mean(within)),
        }
        print(method, out["volume"][method], flush=True)

    # risk percentile: affine correction, LOO. Reference is the
    # cross-fitted OOF Cox percentile when --risk-scores is given.
    # The eval-rows cox_percentile column derives from full-cohort
    # apparent scores; it is reachable only via the explicit
    # --allow-legacy-apparent-fallback opt-in (enforced above).
    if args.risk_scores:
        cox = load_oof_risk_percentile(
            Path(args.risk_scores),
            [str(x) for x in df["PatientID"]])
        out["risk_target"] = {
            "source": "procova-simulation results/oof_scores.csv",
            "column": "score_combined",
            "definition": "percentile of cross-fitted out-of-fold "
                          "clinical+imaging Cox score within the "
                          "422-patient cohort",
        }
    else:
        warnings.warn(
            "using LEGACY full-cohort apparent Cox percentiles via "
            "--allow-legacy-apparent-fallback; held-out outcomes leak "
            "into this reference and the risk numbers are NOT "
            "leakage-safe", UserWarning, stacklevel=2)
        cox = df["cox_percentile"].to_numpy(float)
        out["risk_target"] = {
            "source": "eval-rows cox_percentile column",
            "definition": "LEGACY full-cohort apparent Cox percentile "
                          "(explicit opt-in)",
            "legacy_apparent_fallback": True,
            "leakage_safe": False,
        }
    impression = df["vlm_risk_percentile_0to100"].to_numpy(float)
    for name, fn in (("raw", lambda a, b, c: c),
                     ("affine", None)):
        pred = np.full(len(df), np.nan)
        for tr, te in LeaveOneOut().split(impression):
            if fn is not None:
                pred[te] = impression[te]
            else:
                m = LinearRegression().fit(
                    impression[tr].reshape(-1, 1), cox[tr])
                pred[te] = np.clip(m.predict(impression[te].reshape(-1, 1)),
                                   0, 100)
        out["risk"][name] = {
            "mae_percentile_points": float(np.mean(np.abs(pred - cox))),
            "spearman": float(stats.spearmanr(cox, pred).statistic),
            "pred_range": [float(pred.min()), float(pred.max())],
        }
        print("risk", name, out["risk"][name], flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
