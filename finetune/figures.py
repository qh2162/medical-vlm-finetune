"""Figures: predicted vs measured volume, method comparison."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def main() -> None:
    preds = pd.read_csv("results/oof_predictions.csv")
    summary = json.load(open("results/summary.json"))
    Path("figures").mkdir(exist_ok=True)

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
        ax.set_xscale("log"); ax.set_yscale("log")
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Measured tumor volume (cm3)")
        ax.set_title(title, fontsize=10)
    axes[0].set_ylabel("Predicted volume (cm3), out-of-fold")
    fig.tight_layout()
    fig.savefig("figures/pred_vs_measured_volume.png", dpi=200)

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
    ax1.set_title("Out-of-fold volume prediction by method (n=422)")
    fig.tight_layout()
    fig.savefig("figures/method_comparison.png", dpi=200)
    print("wrote figures/")


if __name__ == "__main__":
    main()
