#!/usr/bin/env python3
"""Nested-teacher risk-head rerun (CPU only, risk heads only).

Regenerates the contour/raw ridge risk-head metrics with the Cox
teacher nested inside each student outer fold, holding the student
protocol fixed (volume-quintile folds seed 42, StandardScaler +
RidgeCV generalized-cross-validation alpha rule). See
``results/nested_teacher/PROTOCOL.md`` for the frozen protocol and
interpretation limits. Historical result files are never written.

Aggregate outputs (summary, aggregate per-fit provenance without
training-ID-set hashes) go to ``--out-dir``.
Patient-keyed artifacts (predictions, per-fold training targets,
fold assignments, full provenance including training-ID-set hashes)
go to the required ``--patient-out-dir``, which
should be outside the repository unless publishing patient-level
rows keyed by public TCIA IDs has been explicitly decided.

Example::

    python scripts/rerun_nested_risk.py \
        --data-root /path/to/nsclc-radiomics \
        --embeddings results/embeddings.npz \
        --risk-scores /path/to/procova-simulation/results/oof_scores.csv \
        --historical-predictions results/oof_predictions.csv \
        --patient-out-dir /path/outside/repo/nested_risk_patient_level
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from finetune.train_heads import (  # noqa: E402
    SEED,
    c_index,
    load_oof_risk_percentile,
    nested_risk_targets,
    nested_target_vectors,
    oof_predict,
    oof_predict_per_fold_targets,
    risk_metrics,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-root", required=True,
                    help="nsclc-radiomics dir with output/ feature tables")
    ap.add_argument("--embeddings", default="results/embeddings.npz",
                    help="cached embeddings .npz (default: %(default)s)")
    ap.add_argument("--risk-scores", default=None,
                    help="historical procova oof_scores.csv, used only "
                         "for the labelled historical-workflow control "
                         "and bridge metrics")
    ap.add_argument("--historical-predictions", default=None,
                    help="committed results/oof_predictions.csv, used "
                         "only to verify the historical control")
    ap.add_argument("--out-dir", default="results/nested_teacher",
                    help="aggregate output dir (default: %(default)s)")
    ap.add_argument("--patient-out-dir", required=True,
                    help="patient-keyed artifact dir (keep outside "
                         "the repository; see module docstring)")
    args = ap.parse_args()

    t_start = time.time()
    root = Path(args.data_root)
    feats_path = root / "output" / "features_merged_clinical.csv"
    z = np.load(args.embeddings, allow_pickle=False)
    ids = [str(x) for x in z["patient_id"]]
    feats = pd.read_csv(feats_path).set_index("PatientID").loc[ids]
    volume = feats["shape_volume_cm3"].to_numpy(float)
    times = feats["Survival.time"].to_numpy(float)
    events = feats["deadstatus.event"].to_numpy(float)
    quintile = pd.qcut(volume, 5, labels=False)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED)
                 .split(np.zeros(len(ids)), quintile))

    # --- nested teacher targets + held-out reference ---
    t0 = time.time()
    result = nested_risk_targets(ids, feats, folds)
    teacher_seconds = time.time() - t0
    y_by_fold, ref_eta, ref_pct = nested_target_vectors(result, ids, folds)
    print(f"nested teacher: {len(result.provenance)} fits "
          f"in {teacher_seconds:.1f}s", flush=True)
    for rec in result.provenance:
        print(f"  {rec.teacher_fold_id}: n_train={rec.n_teacher_train} "
              f"lambda={rec.lam}", flush=True)

    summary: dict = {
        "n": len(ids),
        "seed": SEED,
        "protocol": "results/nested_teacher/PROTOCOL.md",
        "risk_target": {
            "mode": "nested",
            "definition": "per-outer-fold inner-cross-fitted Cox "
                          "teacher percentile within the outer-"
                          "training partition (rank/(n_train+1)*100); "
                          "held-out reference from a teacher fit on "
                          "the outer-training partition only, "
                          "train-referenced percentile",
            "leakage_safe": True,
        },
        "inputs_sha256": {
            "features_merged_clinical.csv": _sha256(feats_path),
            "embeddings.npz": _sha256(Path(args.embeddings)),
        },
        "teacher": {
            "n_fits": len(result.provenance),
            "lambdas_by_fit": {r.teacher_fold_id: r.lam
                               for r in result.provenance},
            "reference_eta_survival_c_index":
                c_index(times, events, ref_eta),
            "seconds": round(teacher_seconds, 1),
        },
        "risk": {},
    }

    patient = pd.DataFrame({
        "PatientID": ids,
        "outer_fold": [next(k for k, (_tr, te) in enumerate(folds)
                            if i in set(te.tolist()))
                       for i in range(len(ids))],
        "reference_eta": ref_eta,
        "reference_percentile_train_referenced": ref_pct,
        "survival_days": times,
        "event": events,
    })

    # --- nested student heads (historical student protocol) ---
    for cond in ("contour", "raw"):
        X = z[f"emb_{cond}"]
        pred, alphas = oof_predict_per_fold_targets(X, y_by_fold, folds)
        metrics = risk_metrics(pred, ref_eta, ref_pct, times, events)
        metrics["alphas_by_fold"] = alphas
        summary["risk"][f"{cond}_ridge"] = metrics
        patient[f"pred_cox_pct_{cond}_ridge_nested"] = pred
        print(f"nested risk {cond}_ridge", metrics, flush=True)

    # --- historical-workflow control + bridge (labelled) ---
    if args.risk_scores:
        summary["inputs_sha256"]["oof_scores.csv"] = _sha256(
            Path(args.risk_scores))
        cox_pct = load_oof_risk_percentile(Path(args.risk_scores), ids)
        patient["historical_cox_percentile"] = cox_pct
        hist: dict = {
            "note": "Historical flat mismatched-fold target rerun in "
                    "this environment; methodologically compromised, "
                    "control/bridge only, not a leakage-safe claim.",
            "reference_spearman_nested_eta_vs_historical_score":
                float(stats.spearmanr(
                    ref_eta,
                    pd.read_csv(args.risk_scores).set_index("PatientID")
                    .loc[ids, "score_combined"].to_numpy(float)
                ).statistic),
        }
        committed = (pd.read_csv(args.historical_predictions)
                     .set_index("PatientID").loc[ids]
                     if args.historical_predictions else None)
        for cond in ("contour", "raw"):
            X = z[f"emb_{cond}"]
            pred, alphas = oof_predict(X, cox_pct, folds, "ridge",
                                       return_alphas=True)
            entry = {
                "spearman_vs_cox_percentile":
                    float(stats.spearmanr(cox_pct, pred).statistic),
                "mae_percentile_points":
                    float(np.mean(np.abs(pred - cox_pct))),
                "survival_c_index": c_index(times, events, pred),
                "alphas_by_fold": alphas,
                "nested_pred_spearman_vs_historical_percentile":
                    float(stats.spearmanr(
                        cox_pct,
                        patient[f"pred_cox_pct_{cond}_ridge_nested"]
                    ).statistic),
            }
            if committed is not None:
                old = committed[f"pred_cox_pct_{cond}_ridge"].to_numpy(float)
                entry["max_abs_diff_vs_committed_predictions"] = \
                    float(np.max(np.abs(pred - old)))
                entry["committed_spearman_vs_cox_percentile"] = float(
                    stats.spearmanr(cox_pct, old).statistic)
            hist[f"{cond}_ridge"] = entry
            patient[f"pred_cox_pct_{cond}_ridge_historical_rerun"] = pred
            print(f"historical control {cond}_ridge", entry, flush=True)
        summary["historical_control"] = hist

    summary["wall_seconds"] = round(time.time() - t_start, 1)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "provenance.json", "w", encoding="utf-8") as f:
        json.dump([r.to_public_dict() for r in result.provenance],
                  f, indent=2)

    patient_dir = Path(args.patient_out_dir)
    patient_dir.mkdir(parents=True, exist_ok=True)
    patient.to_csv(patient_dir / "nested_predictions.csv", index=False)
    pd.DataFrame(result.training_targets).to_csv(
        patient_dir / "training_targets_by_outer_fold.csv", index=False)
    pd.DataFrame(result.held_out_reference).to_csv(
        patient_dir / "held_out_reference.csv", index=False)
    fold_rows = [{"PatientID": ids[i], "outer_fold": k,
                  "role": "test" if i in set(te.tolist()) else "train"}
                 for k, (_tr, te) in enumerate(folds)
                 for i in range(len(ids))]
    pd.DataFrame(fold_rows).to_csv(
        patient_dir / "fold_assignments.csv", index=False)
    with open(patient_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(patient_dir / "provenance.json", "w",
              encoding="utf-8") as f:
        json.dump([r.to_dict() for r in result.provenance], f, indent=2)

    print(f"wrote aggregate to {out_dir}, patient-keyed artifacts to "
          f"{patient_dir} (wall {summary['wall_seconds']}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
