"""
Figures for Chapter 4 (Results) of the report.

Every number in the figures is read from the CSV files in results/scores/;
nothing is typed in by hand. If the CSV files change, re-run this script.

    Figure 1  loss_curve.png
        Training loss (logged every 50 steps) and validation loss (once per
        epoch) of mT5-small, with the best epoch marked.
    Figure 2  rouge_test.png
        Test-set ROUGE F1 for Lead-3, TextRank and mT5-small, one panel per
        language.

Printing in black and white: methods and curves differ by hatch pattern,
line style and marker shape, not only by colour (all colours are greys).

How to run (from the project folder):
    python -m src.make_figures
Writes results/figures/loss_curve.png and results/figures/rouge_test.png
"""

import os

import matplotlib
matplotlib.use("Agg")  # draw straight to files; no window needed
import matplotlib.pyplot as plt
import pandas as pd

SCORES_DIR = os.path.join("results", "scores")
TRAINING_LOG = os.path.join(SCORES_DIR, "mt5small_training_log.csv")
ROUGE_SCORES = os.path.join(SCORES_DIR, "rouge_scores.csv")
FIGURES_DIR = os.path.join("results", "figures")
DPI = 300

# Loss curve settings
LOSS_Y_MAX = 5.0  # cut the y-axis here; the first steps (loss up to ~17) would squash the rest
# Used only as a check: NOTES.md and the final model say epoch 4 was best.
EXPECTED_BEST_EPOCH = 4

# ROUGE chart settings: which methods, in which order, and how each one looks.
METHODS = ["lead3", "textrank", "mt5small"]
METHOD_LABELS = {"lead3": "Lead-3", "textrank": "TextRank", "mt5small": "mT5-small"}
METHOD_STYLE = {  # light-to-dark greys + a different hatch pattern for each method
    "lead3": {"color": "white", "hatch": "///"},
    "textrank": {"color": "lightgrey", "hatch": "..."},
    "mt5small": {"color": "dimgrey", "hatch": ""},
}
ROUGE_TYPES = ["rouge1", "rouge2", "rougeL", "rougeLsum"]
ROUGE_LABELS = ["R-1", "R-2", "R-L", "R-Lsum"]  # short names, as in the results table
LANGUAGES = ["english", "bengali"]


# ---------------------------------------------------------------------------
# Figure 1: loss curve
# ---------------------------------------------------------------------------

def load_losses():
    """
    Split the training log into two tables.

    The Hugging Face Trainer writes different kinds of rows into one log:
      - rows with "loss":      training loss (average of the last 50 steps)
      - rows with "eval_loss": validation loss (at the end of each epoch)
      - one final summary row with neither (skipped).
    """
    log = pd.read_csv(TRAINING_LOG)
    train = log.dropna(subset=["loss"])[["step", "epoch", "loss"]]
    val = log.dropna(subset=["eval_loss"])[["step", "epoch", "eval_loss"]]
    return train, val


def best_epoch(val):
    """
    The best epoch, chosen with the SAME rule as in training: the lowest
    validation loss (metric_for_best_model="eval_loss", greater_is_better=False
    in src/train_mt5.py). Stops if it is not the epoch the report talks about.
    """
    best = val.loc[val["eval_loss"].idxmin()]
    if int(best["epoch"]) != EXPECTED_BEST_EPOCH:
        raise ValueError(f"Best epoch in the log is {best['epoch']}, "
                         f"but NOTES.md says {EXPECTED_BEST_EPOCH}. Check before making figures.")
    return best


def plot_loss_curve():
    train, val = load_losses()
    best = best_epoch(val)

    fig, ax = plt.subplots(figsize=(6.3, 3.8))
    ax.plot(train["epoch"], train["loss"], color="grey", linestyle="-", linewidth=1.2,
            label="Training loss (every 50 steps)")
    ax.plot(val["epoch"], val["eval_loss"], color="black", linestyle="--", linewidth=1.2,
            marker="s", markersize=5, label="Validation loss (end of each epoch)")
    ax.plot(best["epoch"], best["eval_loss"], marker="*", markersize=16, color="black",
            markerfacecolor="white", linestyle="none",
            label=f"Best epoch ({int(best['epoch'])}): lowest validation loss")
    ax.axvline(best["epoch"], color="black", linestyle=":", linewidth=1)
    ax.annotate(f"{best['eval_loss']:.3f}", (best["epoch"], best["eval_loss"]),
                xytext=(10, 10), textcoords="offset points", ha="left", fontsize=8)

    # The y-axis is cut at LOSS_Y_MAX. Points above it are not hidden silently:
    # one arrow points at the top edge where the curve leaves the chart, and the
    # label lists the real values of all points above the cut.
    off_scale = train[train["loss"] > LOSS_Y_MAX]
    if not off_scale.empty:
        # One line per point ("\n" = new line), e.g. "step 50: 16.9".
        values = "\n".join(f"step {int(p['step'])}: {p['loss']:.1f}" for _, p in off_scale.iterrows())
        ax.annotate(f"Above the chart:\n{values}",
                    xy=(off_scale["epoch"].iloc[0], LOSS_Y_MAX), xytext=(0.75, LOSS_Y_MAX - 0.1),
                    fontsize=7.5, ha="left", va="top",
                    arrowprops={"arrowstyle": "->", "linewidth": 0.8})

    ax.set_ylim(top=LOSS_Y_MAX)
    ax.set_xlim(0, train["epoch"].max() + 0.2)
    ax.set_xticks(range(0, int(train["epoch"].max()) + 1))
    ax.set_xlabel("Epoch (1 epoch = 400 training steps)")
    ax.set_ylabel("Loss (cross-entropy)")
    ax.set_title("mT5-small fine-tuning: training and validation loss")
    ax.grid(axis="y", color="lightgrey", linewidth=0.5)
    ax.legend(fontsize=8, loc="upper right")
    fig.text(0.01, 0.01,
             f"Best epoch chosen by the lowest validation loss (the rule used in training). "
             f"Y-axis cut at {LOSS_Y_MAX:g}; the arrow marks the values above it.",
             fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save(fig, "loss_curve.png")


# ---------------------------------------------------------------------------
# Figure 2: ROUGE bar chart
# ---------------------------------------------------------------------------

def load_rouge():
    """Test-set ROUGE rows for the chosen methods. Stops if any row is missing."""
    scores = pd.read_csv(ROUGE_SCORES)
    scores = scores[(scores["split"] == "test") & (scores["method"].isin(METHODS))]
    for language in LANGUAGES:
        for method in METHODS:
            found = ((scores["language"] == language) & (scores["method"] == method)).sum()
            if found != 1:
                raise ValueError(f"{ROUGE_SCORES}: expected 1 test row for {method}/{language}, found {found}")
    return scores


def plot_rouge_bars():
    scores = load_rouge()
    bar_width = 0.26

    # sharey: both panels use the same scale, so bar heights look comparable.
    fig, axes = plt.subplots(1, 2, figsize=(6.3, 3.8), sharey=True)
    for ax, language in zip(axes, LANGUAGES):
        for i, method in enumerate(METHODS):
            row = scores[(scores["language"] == language) & (scores["method"] == method)].iloc[0]
            values = [row[t] for t in ROUGE_TYPES]
            # Bars of one method sit side by side: shift each method a bit to the right.
            x = [group + (i - 1) * bar_width for group in range(len(ROUGE_TYPES))]
            bars = ax.bar(x, values, width=bar_width, edgecolor="black", linewidth=0.7,
                          label=METHOD_LABELS[method], **METHOD_STYLE[method])
            ax.bar_label(bars, fmt="%.1f", fontsize=6, padding=1)
        ax.set_title(language.capitalize())
        ax.set_xticks(range(len(ROUGE_TYPES)))
        ax.set_xticklabels(ROUGE_LABELS, fontsize=9)
        ax.set_xlabel("ROUGE measure")
        ax.grid(axis="y", color="lightgrey", linewidth=0.5)
        ax.set_axisbelow(True)  # grid lines behind the bars
    axes[0].set_ylabel("ROUGE F1 (x 100)")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] * 1.08)  # room for the value labels
    # One legend for both panels, below them, so it covers no bars.
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 0.06))
    n = int(scores["n"].iloc[0])
    fig.suptitle(f"Test-set ROUGE scores ({n} articles per language)")
    fig.text(0.01, 0.01, "Compare methods within a language: English and Bengali scores "
             "are not directly comparable (see Limitations).", fontsize=7, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    return save(fig, "rouge_test.png")


def save(fig, name):
    os.makedirs(FIGURES_DIR, exist_ok=True)
    path = os.path.join(FIGURES_DIR, name)
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"Saved {path}")
    return path


if __name__ == "__main__":
    plot_loss_curve()
    plot_rouge_bars()
