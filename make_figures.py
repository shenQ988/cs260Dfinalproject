"""Presentation figures, drawn from results already saved in outputs/.

Run after the earlier scripts (and evaluate_qmnist_test.py):

    python make_figures.py

Writes four PNGs to outputs/figures/:
  1_repaint_flips.png        which shortcut each model uses (validation split)
  2_difficulty_by_group.png  why hard-example pruning removes counterexamples
  3_randomization_groups.png group accuracy when one or both colors are randomized (test)
  4_erm_training_curve.png   ERM training accuracy vs. worst-group accuracy per epoch
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from data_selection import select_indices

OUT = Path("outputs/figures")
CONFIG = Path("data/multi_color_mnist/ColoredMNIST-SkewedA0.01-SkewedB0.05-Severity4")
GROUPS = ["AA", "AC", "CA", "CC"]

# Palette shared with the slide deck (validated for color-vision deficiency).
PAPER = "#F5F3EE"
INK = "#16213A"
BODY = "#46506A"
GRID = "#D9D4C8"
BLUE = "#2E5EAA"
ORANGE = "#C8641E"
GREEN = "#2F8F6B"
GRAY = "#8A93A8"

plt.rcParams.update({
    "figure.facecolor": PAPER,
    "axes.facecolor": PAPER,
    "savefig.facecolor": PAPER,
    "font.family": "DejaVu Sans",
    "font.size": 13,
    "text.color": INK,
    "axes.labelcolor": BODY,
    "axes.edgecolor": GRID,
    "xtick.color": BODY,
    "ytick.color": BODY,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titleweight": "bold",
    "axes.titlesize": 16,
    "axes.titlelocation": "left",
    "axes.titlepad": 14,
})


def style_axis(ax, grid_axis="y"):
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(length=0)


def save(fig, name):
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)


def repaint_flips():
    data = json.loads(Path("outputs/interventions/counterfactual_summary.json").read_text())
    models = [("erm", "ERM"), ("jtt", "JTT"), ("both", "Both colors\nrandomized")]
    left = [data[m]["left_flips"]["mean"] * 100 for m, _ in models]
    right = [data[m]["right_flips"]["mean"] * 100 for m, _ in models]
    x = np.arange(len(models))
    width = 0.36

    fig, ax = plt.subplots(figsize=(9, 5.2))
    bars_l = ax.bar(x - width / 2 - 0.01, left, width, color=BLUE, label="Repaint left side only")
    bars_r = ax.bar(x + width / 2 + 0.01, right, width, color=ORANGE, label="Repaint right side only")
    for bars in (bars_l, bars_r):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%",
                    ha="center", va="bottom", fontsize=13, color=INK, fontweight="bold")
    ax.set_xticks(x, [label for _, label in models], fontsize=13, color=INK)
    ax.set_ylim(0, 80)
    ax.set_ylabel("Predictions that change (%)")
    ax.set_title("JTT moves the model from the left shortcut to the right one")
    ax.legend(frameon=False, loc="upper right")
    style_axis(ax)
    fig.text(0.01, -0.03, "Same image, new random color on one side. Validation split, mean of 3 seeds.",
             fontsize=11, color=BODY)
    save(fig, "1_repaint_flips.png")


def difficulty_by_group():
    attrs = np.load(CONFIG / "train" / "attrs.npy")
    difficulty = np.load("outputs/selection/difficulty.npy")
    groups = 2 * (attrs[:, 0] != attrs[:, 1]) + (attrs[:, 0] != attrs[:, 2])
    _, removed = select_indices(attrs[:, 0], difficulty, 0.10, "hard", 2026)
    is_removed = np.zeros(len(attrs), dtype=bool)
    is_removed[removed] = True

    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    for row, g in enumerate(GROUPS):
        idx = np.flatnonzero(groups == row)
        total = len(idx)
        shown = rng.choice(idx, size=min(len(idx), 3000), replace=False)  # thin AA for legibility
        y = row + rng.uniform(-0.28, 0.28, size=len(shown))
        kept = ~is_removed[shown]
        # Removed points first, kept on top, so a group that keeps most images reads as gray.
        ax.scatter(difficulty[shown][~kept], y[~kept], s=12, color=ORANGE, alpha=0.85, linewidths=0)
        ax.scatter(difficulty[shown][kept], y[kept], s=9, color=GRAY, alpha=0.55, linewidths=0)
        share = is_removed[idx].mean() * 100
        ax.text(1.46, row, f"{share:.0f}% removed\n(n = {total:,})", va="center", fontsize=12, color=INK)
    ax.scatter([], [], s=40, color=ORANGE, label="Removed by 10% hard pruning")
    ax.scatter([], [], s=40, color=GRAY, label="Kept")
    ax.set_yticks(range(4), GROUPS, fontsize=14, color=INK)
    ax.invert_yaxis()
    ax.set_xlim(-0.02, 1.44)
    ax.set_xlabel("Difficulty: distance between the early model's prediction and the label")
    ax.set_title("The hardest training images are the shortcut-conflicting ones")
    ax.legend(frameon=False, loc="upper left", bbox_to_anchor=(0.0, -0.14), ncol=2)
    style_axis(ax, grid_axis="x")
    fig.text(0.01, -0.1, "Training set, 60,000 images (3,000 AA shown). Pruning removes the hardest 10% within each digit.",
             fontsize=11, color=BODY)
    save(fig, "2_difficulty_by_group.png")


def randomization_groups():
    summary = json.loads(Path("outputs/qmnist_test/summary.json").read_text())["qmnist_test"]
    series = [("left", "Left color randomized", BLUE),
              ("right", "Right color randomized", ORANGE),
              ("both", "Both randomized", GREEN)]
    x = np.arange(len(GROUPS))
    width = 0.26

    fig, ax = plt.subplots(figsize=(10, 5.4))
    for k, (key, label, color) in enumerate(series):
        values = [summary[key][f"group_{g}_accuracy"]["mean"] * 100 for g in GROUPS]
        bars = ax.bar(x + (k - 1) * (width + 0.015), values, width, color=color, label=label)
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1.2, f"{v:.0f}",
                    ha="center", va="bottom", fontsize=11, color=INK)
    names = ["AA\nboth match", "AC\nleft matches", "CA\nright matches", "CC\nneither matches"]
    ax.set_xticks(x, names, fontsize=12, color=INK)
    ax.set_ylim(0, 112)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Test accuracy (%)")
    ax.set_title("Remove one shortcut and the model uses the other", pad=44)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=3)
    style_axis(ax)
    fig.text(0.01, -0.03, "Held-out QMNIST test set, mean of 3 seeds.", fontsize=11, color=BODY)
    save(fig, "3_randomization_groups.png")


def erm_training_curve():
    histories = [json.loads(Path(f"outputs/erm/history_seed_{s}.json").read_text()) for s in (0, 1, 2)]
    epochs = [row["epoch"] for row in histories[0]]
    train = np.mean([[row["train_accuracy"] for row in h] for h in histories], axis=0) * 100
    worst = np.mean([[row["worst_group_accuracy"] for row in h] for h in histories], axis=0) * 100

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(epochs, train, color=BLUE, linewidth=2.5, marker="o", markersize=8)
    ax.plot(epochs, worst, color=ORANGE, linewidth=2.5, marker="o", markersize=8)
    ax.text(epochs[-1] + 0.12, train[-1], f"Training accuracy\n{train[-1]:.1f}%", va="center", fontsize=12, color=INK)
    ax.text(epochs[-1] + 0.12, worst[-1], f"Worst-group accuracy\n{worst[-1]:.1f}%", va="center", fontsize=12, color=INK)
    ax.set_xticks(epochs)
    ax.set_xlim(0.8, 6.6)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("ERM masters training data long before it reads the digit")
    style_axis(ax)
    fig.text(0.01, -0.03, "Worst group on the validation split (per-epoch history), mean of 3 seeds.",
             fontsize=11, color=BODY)
    save(fig, "4_erm_training_curve.png")


TEST_METHODS = [
    ("hard", "Hard pruning 50%"),
    ("random", "Random pruning 50%"),
    ("erm", "ERM (baseline)"),
    ("right", "Right color randomized"),
    ("jtt", "JTT weight 50"),
    ("left", "Left color randomized"),
    ("combined", "JTT + both randomized"),
    ("both", "Both colors randomized"),
]


def test_accuracy():
    summary = json.loads(Path("outputs/qmnist_test/summary.json").read_text())["qmnist_test"]
    names = [label for _, label in TEST_METHODS]
    y = np.arange(len(TEST_METHODS))
    height = 0.38

    fig, ax = plt.subplots(figsize=(10, 6.2))
    for offset, metric, label, color in (
        (-height / 2 - 0.01, "worst_group_accuracy", "Worst-group accuracy", BLUE),
        (height / 2 + 0.01, "overall_accuracy", "Overall accuracy", ORANGE),
    ):
        means = [summary[m][metric]["mean"] * 100 for m, _ in TEST_METHODS]
        stds = [summary[m][metric]["std"] * 100 for m, _ in TEST_METHODS]
        ax.barh(y + offset, means, height, xerr=stds, color=color, label=label,
                error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for yy, v, sd in zip(y + offset, means, stds):
            ax.text(v + sd + 1.2, yy, f"{v:.1f}%", va="center", fontsize=11, color=INK)
    ax.set_yticks(y, names, fontsize=12, color=INK)
    ax.set_xlim(0, 110)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Accuracy on the held-out QMNIST test set (%)")
    ax.set_title("Held-out test accuracy for every method", pad=40)
    ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.0), ncol=2)
    style_axis(ax, grid_axis="x")
    fig.text(0.01, -0.03, "50,000 QMNIST digits never used for tuning. Mean ± sample std over 3 seeds.",
             fontsize=11, color=BODY)
    save(fig, "5_test_accuracy.png")


def test_group_table():
    summary = json.loads(Path("outputs/qmnist_test/summary.json").read_text())["qmnist_test"]
    values = np.array([[summary[m][f"group_{g}_accuracy"]["mean"] * 100 for g in GROUPS]
                       for m, _ in TEST_METHODS])
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("blues", ["#EEF2F8", "#9DB4D9", BLUE, "#1B3A6E"])
    fig, ax = plt.subplots(figsize=(9, 6.2))
    ax.imshow(values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            v = values[i, j]
            ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=13,
                    color="#F5F3EE" if v > 60 else INK, fontweight="bold" if j == values[i].argmin() else "normal")
    ax.set_xticks(range(4), ["AA\nboth match", "AC\nleft matches", "CA\nright matches", "CC\nneither"],
                  fontsize=12, color=INK)
    ax.xaxis.tick_top()
    ax.set_yticks(range(len(TEST_METHODS)), [label for _, label in TEST_METHODS], fontsize=12, color=INK)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 4, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TEST_METHODS), 1), minor=True)
    ax.grid(which="minor", color=PAPER, linewidth=3)
    ax.tick_params(which="both", length=0)
    ax.set_title("Test accuracy (%) for each group", pad=16)
    fig.text(0.01, 0.0, "Held-out QMNIST test set, mean of 3 seeds. Darker = higher accuracy. Bold = each method's worst group.",
             fontsize=11, color=BODY)
    save(fig, "6_test_group_accuracy.png")


def summary_worst_group():
    """Slide 15: worst-group test accuracy, colored relative to the ERM baseline."""
    summary = json.loads(Path("outputs/qmnist_test/summary.json").read_text())["qmnist_test"]
    names = [label for _, label in TEST_METHODS]
    values = [summary[m]["worst_group_accuracy"]["mean"] * 100 for m, _ in TEST_METHODS]
    base = summary["erm"]["worst_group_accuracy"]["mean"] * 100
    colors = [GRAY if m in ("erm", "random") else (ORANGE if v < base else BLUE)
              for (m, _), v in zip(TEST_METHODS, values)]

    fig, ax = plt.subplots(figsize=(11, 5.6))
    y = np.arange(len(names))
    ax.barh(y, values, 0.62, color=colors)
    for yy, v in zip(y, values):
        ax.text(v + 1.2, yy, f"{v:.1f}%", va="center", fontsize=13, color=INK, fontweight="bold")
    ax.set_yticks(y, names, fontsize=13, color=INK)
    ax.set_xlim(0, 105)
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("Worst-group accuracy on the held-out QMNIST test set (%)")
    from matplotlib.patches import Patch

    handles = [Patch(color=c, label=l) for c, l in (
        (ORANGE, "below baseline"), (GRAY, "baseline and size control"), (BLUE, "above baseline"))]
    ax.legend(handles=handles, frameon=False, loc="lower right", fontsize=12)
    style_axis(ax, grid_axis="x")
    fig.text(0.01, -0.02, "50,000 held-out QMNIST digits, mean of 3 seeds.", fontsize=11, color=BODY)
    save(fig, "7_summary_worst_group.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    summary_worst_group()
    repaint_flips()
    difficulty_by_group()
    randomization_groups()
    erm_training_curve()
    test_accuracy()
    test_group_table()
    print(f"wrote {len(list(OUT.glob('*.png')))} figures to {OUT}")


if __name__ == "__main__":
    main()
