#!/usr/bin/env python3
"""One-command reproduction.

Smoke mode (default, no downloads, no DICOM, no PyTorch)::

    python scripts/reproduce.py

Verifies that the committed per-patient out-of-fold predictions
reproduce every metric in ``results/summary.json``, checks the
calibration and same-40 summaries, prints the headline table, and
regenerates both figures from the committed results into
``build/figures/`` (the committed ``figures/`` are left untouched).

Full mode (needs the NSCLC-Radiomics DICOM data, the companion
medical-vlm-eval rows, the procova-simulation cross-fitted OOF scores
(for the calibration risk reference; the risk head itself now
generates nested teacher targets and needs no score file), and the
full requirements including PyTorch)::

    python scripts/reproduce.py --full \
        --data-root /path/to/nsclc-radiomics \
        --eval-rows /path/to/medical-vlm-eval/results/eval_rows.csv \
        --risk-scores /path/to/procova-simulation/results/oof_scores.csv

runs embedding extraction (writes ``results/embeddings.npz``, ~44 MB,
gitignored and therefore not committed), head/adapter/partial-FT
training (risk target nested by default; see
``finetune.train_heads --help``), VLM calibration, and figure
generation, in that order. Without ``--risk-scores`` the calibration
step now fails loudly instead of falling back to full-cohort
apparent Cox percentiles (that legacy fallback is disabled by
default; see ``finetune.calibrate_vlm --help``).
Expect roughly 20 min for extraction plus ~30 min for training on
4 CPU cores; the adapter and last-block fine-tune dominate.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TOL = 1e-9


def _load_json(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def smoke(figures_dir: Path) -> int:
    """Verify committed results and regenerate figures. Returns exit code."""
    import pandas as pd

    from finetune.figures import make_figures
    from finetune.train_heads import volume_metrics

    results = ROOT / "results"
    summary = _load_json(results / "summary.json")
    calibration = _load_json(results / "calibration.json")
    same40 = _load_json(results / "same40_comparison.json")
    preds = pd.read_csv(results / "oof_predictions.csv")

    failures = []

    def check(label: str, condition: bool) -> None:
        print(f"  [{'ok' if condition else 'FAIL'}] {label}")
        if not condition:
            failures.append(label)

    print(f"Committed results: n={summary['n']} patients, "
          f"seed={summary['seed']}, {len(preds)} OOF prediction rows")
    check("summary n matches prediction rows",
          summary["n"] == len(preds) == 422)
    check("patient IDs are unique", bool(preds["PatientID"].is_unique))

    print("Recomputing every volume metric from oof_predictions.csv ...")
    for method, metrics in summary["volume"].items():
        col = f"pred_log10vol_{method}"
        if col not in preds:
            check(f"{method}: prediction column present", False)
            continue
        recomputed = volume_metrics(
            preds["gt_volume_cm3"].to_numpy(float),
            10 ** preds[col].to_numpy(float))
        worst = max(abs(metrics[k] - v) for k, v in recomputed.items())
        check(f"{method}: metrics match summary (max diff {worst:.2g})",
              worst <= TOL)

    print("Checking calibration and same-40 summaries ...")
    raw = calibration["volume"]["raw"]["loo"]
    mult = calibration["volume"]["multiplicative"]["loo"]
    check("calibration n = 40", calibration["n"] == 40)
    check("multiplicative calibration centers median ratio at 1.00",
          abs(mult["median_ratio_pred_over_gt"] - 1.0) < 0.01)
    check("multiplicative calibration improves MAE log10",
          mult["mae_log10"] < raw["mae_log10"])
    check("same-40 VLM row matches calibration raw row",
          abs(same40["vlm_zero_shot"]["mae_log10"]
              - raw["mae_log10"]) <= TOL)

    print("\nHeadline table (out-of-fold, n=422):")
    print(f"  {'method':<38} {'rho':>5} {'MAE':>5} {'med':>5} {'<=2x':>5}")
    for method, m in summary["volume"].items():
        print(f"  {method:<38} {m['spearman_rho']:5.2f} "
              f"{m['mae_log10']:5.2f} {m['median_ratio_pred_over_gt']:5.2f} "
              f"{m['frac_within_2x']:5.0%}")
    print(f"  VLM zero-shot (same 40): rho "
          f"{same40['vlm_zero_shot']['spearman_rho']:.2f}, MAE "
          f"{same40['vlm_zero_shot']['mae_log10']:.2f}, median ratio "
          f"{same40['vlm_zero_shot']['median_ratio_pred_over_gt']:.2f} "
          f"-> {mult['median_ratio_pred_over_gt']:.2f} after "
          f"1-parameter calibration (MAE {mult['mae_log10']:.2f})")

    written = make_figures(preds, summary, figures_dir)
    for path in written:
        print(f"Regenerated {path.relative_to(ROOT)}")

    if failures:
        print(f"\nSMOKE REPRODUCTION FAILED: {len(failures)} check(s)")
        return 1
    print("\nSmoke reproduction passed: committed predictions reproduce "
          "the reported metrics.")
    return 0


def full(data_root: str, eval_rows: str, risk_scores: str | None) -> int:
    """Run the full pipeline from DICOM. Returns exit code."""
    steps = [
        [sys.executable, "-m", "finetune.extract_embeddings",
         "--data-root", data_root],
        [sys.executable, "-m", "finetune.train_heads",
         "--data-root", data_root],
        [sys.executable, "-m", "finetune.calibrate_vlm",
         "--eval-rows", eval_rows]
        + (["--risk-scores", risk_scores] if risk_scores else []),
        [sys.executable, "-m", "finetune.figures"],
    ]
    for cmd in steps:
        print("+", " ".join(cmd), flush=True)
        proc = subprocess.run(cmd, cwd=ROOT, check=False)
        if proc.returncode != 0:
            print(f"Step failed with exit code {proc.returncode}: {cmd[2]}")
            return proc.returncode
    print("Full reproduction finished; see results/ and figures/.")
    return 0


def main() -> int:
    """CLI entry point; see module docstring."""
    ap = argparse.ArgumentParser(
        description="Reproduce the results (smoke by default).")
    ap.add_argument("--full", action="store_true",
                    help="run the full DICOM-to-results pipeline")
    ap.add_argument("--data-root",
                    help="nsclc-radiomics dir (required with --full)")
    ap.add_argument("--eval-rows",
                    help="medical-vlm-eval results/eval_rows.csv "
                         "(required with --full)")
    ap.add_argument("--risk-scores",
                    help="procova-simulation results/oof_scores.csv "
                         "(cross-fitted OOF scores; required by the "
                         "calibration step in full mode, not by the "
                         "nested risk head)")
    ap.add_argument("--figures-dir", default=str(ROOT / "build" / "figures"),
                    help="where smoke mode writes regenerated figures "
                         "(default: build/figures)")
    args = ap.parse_args()
    if args.full:
        if not args.data_root or not args.eval_rows:
            ap.error("--full requires --data-root and --eval-rows")
        return full(args.data_root, args.eval_rows, args.risk_scores)
    return smoke(Path(args.figures_dir))


if __name__ == "__main__":
    raise SystemExit(main())
