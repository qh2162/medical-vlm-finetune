"""Regenerate the README figures from the committed result files.

Reads ``results/oof_predictions.csv`` and ``results/summary.json``
(no DICOM data, embeddings, or downloads needed) and writes:

- ``pred_vs_measured_volume.png``: out-of-fold predicted vs measured
  tumor volume for the frozen-encoder ridge head, contour vs raw
  input, with identity and 2x band lines (log-log).
- ``method_comparison.png``: MAE (log10 volume) and fraction within
  2x for every volume method in the summary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def make_figures(preds: pd.DataFrame, summary: dict, out_dir: Path) -> list[Path]:
    """Write both figures to ``out_dir``; return the paths written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, col, title in (
            (axes[0], "pred_log10vol_contour_ridge",
             "Frozen DINOv2 + ridge head (contour input)"),
            (axes[1], "pred_log10vol_raw_ridge",
             "Frozen DINOv2 + ridge head (raw input)")):
        if col not in preds:
            continue
        ax.scatter(preds["gt_volume_cm3"], 10 ** preds[col], s=10, alpha=0.6)
        lims = [1, 1000]
        ax.plot(lims, lims, "k--", lw=1)
        ax.plot(lims, [2 * v for v in lims], ":", color="gray", lw=1)
        ax.plot(lims, [0.5 * v for v in lims], ":", color="gray", lw=1)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lims)
        ax.set_ylim(lims)
        ax.set_xlabel("Measured tumor volume (cm3)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Predicted volume (cm3), out-of-fold")
    fig.tight_layout()
    path = out_dir / "pred_vs_measured_volume.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)

    vol = summary["volume"]
    labels = list(vol)
    mae = [vol[k]["mae_log10"] for k in labels]
    within = [vol[k]["frac_within_2x"] for k in labels]
    fig, ax1 = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(labels))
    ax1.bar(x - 0.2, mae, 0.4, label="MAE log10 volume")
    ax1.set_xticks(x)
    ax1.set_xticklabels([k.replace("_", "\n") for k in labels], fontsize=8)
    ax1.set_ylabel("MAE (log10 cm3)")
    ax2 = ax1.twinx()
    ax2.bar(x + 0.2, within, 0.4, color="darkorange",
            label="Fraction within 2x")
    ax2.set_ylabel("Fraction within 2x of measured")
    ax2.set_ylim(0, 1)
    ax1.set_title(f"Out-of-fold volume prediction by method (n={summary['n']})")
    fig.tight_layout()
    path = out_dir / "method_comparison.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    written.append(path)
    return written


def main() -> None:
    """CLI entry point: ``python -m finetune.figures [--out-dir DIR]``."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--preds", default="results/oof_predictions.csv",
                    help="per-patient OOF predictions CSV")
    ap.add_argument("--summary", default="results/summary.json",
                    help="summary JSON with per-method metrics")
    ap.add_argument("--out-dir", default="figures",
                    help="output directory (default: %(default)s)")
    args = ap.parse_args()
    preds = pd.read_csv(args.preds)
    with open(args.summary, encoding="utf-8") as f:
        summary = json.load(f)
    for path in make_figures(preds, summary, Path(args.out_dir)):
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
