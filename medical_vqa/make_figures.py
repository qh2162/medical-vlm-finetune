#!/usr/bin/env python3
"""Figures for the medical VQA LoRA report.

Author: Qiao Huang

Every value plotted here is a measured run output (2026-12-26 to
2026-12-28, Kaggle T4, fp16); provenance caveats are printed on the
figures themselves. Regenerate with: python make_figures.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).parent / "figures"
OUT.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})

BLUE, ORANGE, GREEN, GREY, RED = "#3b6ea5", "#d98c3a", "#4c956c", "#9a9a9a", "#c0504d"


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote figures/{name}.pdf/.png")


def fig1_color():
    labels = ["Format prompt\nzero-shot", "Plain prompt\nzero-shot",
              "Plain prompt\nzero-shot", "Plain + LoRA\n(B1, frozen vision)"]
    values = [0.029, 0.324, 0.588, 0.912]
    notes = ["Session A\nprocessor-default res.", "Session A\nprocessor-default res.",
             "B0 probe\n589824 px", "589824 px"]
    colors = [RED, GREY, BLUE, GREEN]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    bars = ax.bar(labels, values, color=colors, width=0.62)
    for bar, v, note in zip(bars, values, notes, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.3f}",
                ha="center", fontweight="bold")
        ax.text(bar.get_x() + bar.get_width() / 2, 0.02, note,
                ha="center", va="bottom", fontsize=7.5, color="white")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Color category primary score (n=34)")
    ax.set_title("SLAKE Color: format prompting collapses it,\n"
                 "LoRA training recovers it — a prompt artifact, "
                 "not perception")
    fig.tight_layout()
    save(fig, "fig1_slake_color")


def fig2_overfit():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.4, 3.9))
    epochs = [1, 2, 3]
    ax1.plot(epochs, [0.176, 0.138, 0.145], "o-", color=GREEN,
             label="B1 SLAKE frozen LoRA (4,918 QA)")
    ax1.plot(epochs, [0.815, 0.892, 1.031], "s-", color=RED,
             label="B4 VQA-RAD projector unfrozen (1,608 QA)")
    ax1.set_xticks(epochs)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Validation eval_loss")
    ax1.set_title("Validation loss by epoch")
    ax1.legend(fontsize=8, frameon=False)
    ax1.text(0.02, 0.14,
             "Different datasets/validation sets:\n"
             "compare curve shape, not level.",
             transform=ax1.transAxes, fontsize=7.5, color="#555555")

    labels = ["VQA-RAD\nzero-shot\n(B0)",
              "VQA-RAD\nprojector\nunfrozen (B4)",
              "SLAKE\nfrozen LoRA\n(B1)"]
    gaps = [0.052, 0.087, -0.002]
    bars = ax2.bar(labels, gaps, color=[GREY, RED, GREEN], width=0.6)
    ax2.axhline(0, color="black", linewidth=0.8)
    for bar, v in zip(bars, gaps, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 v + (0.004 if v >= 0 else -0.012), f"{v:+.3f}",
                 ha="center", fontweight="bold")
    ax2.set_ylim(-0.02, 0.105)
    ax2.set_ylabel("Yes-gap (predicted-yes rate - gold yes rate)")
    ax2.set_title("Unfreezing widened the Yes prior")
    fig.tight_layout()
    save(fig, "fig2_overfit_yesgap")


def fig3_taxonomy():
    classes = ["Finding\nprior", "Left/right\nconfusion",
               "Small-lesion\nmiss", "Lexical false\nnegative",
               "Noisy\ngold"]
    before = [50, 43, 35, 12, 4]
    after = [49, 36, 31, 9, 4]
    x = range(len(classes))
    fig, ax = plt.subplots(figsize=(7.4, 4.2))
    b1 = ax.bar([i - 0.19 for i in x], before, width=0.38, color=GREY,
                label="Zero-shot errors")
    b2 = ax.bar([i + 0.19 for i in x], after, width=0.38, color=BLUE,
                label="Still errors after LoRA")
    for bars in (b1, b2):
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.8,
                    f"{int(bar.get_height())}", ha="center", fontsize=9)
    ax.annotate("the unmoved class:\n50 -> 49", xy=(0.19, 49), xytext=(0.9, 52),
                arrowprops=dict(arrowstyle="->", color=RED), color=RED,
                fontweight="bold", fontsize=9)
    ax.set_xticks(list(x))
    ax.set_xticklabels(classes)
    ax.set_ylabel("Errors in the locked 144-case open-error slice")
    ax.set_title("VQA-RAD error taxonomy before/after LoRA (heuristic classes)")
    ax.legend(frameon=False)
    fig.tight_layout()
    save(fig, "fig3_error_taxonomy")


if __name__ == "__main__":
    fig1_color()
    fig2_overfit()
    fig3_taxonomy()
