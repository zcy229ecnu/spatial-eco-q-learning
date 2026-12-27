"""Draw paired seed estimates from the archived Week 3 tables."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


RESULTS = Path(__file__).resolve().parent / "week3_results"
PANELS = (
    ("A   Cooperation gain from three rows vs one", {
        "local_gain": "Local bins",
        "shared_gain": "Identical initial rows",
        "branch_gain": "Trained start",
        "external_gain": "External states",
        "mean_gain": "Fixed multiplier",
    }),
    ("B   Interaction of return and state feedback", {
        "baseline_I": "Original",
        "shared_I": "Identical initial rows",
        "branch_I": "Trained start",
    }),
    ("C   Change from the original upper boundary (2/3)", {
        "boundary_055_minus_local": "Upper cut at 0.55",
        "boundary_080_minus_local": "Upper cut at 0.80",
    }),
)


def main():
    seeds = pd.read_csv(RESULTS / "week3_comparison_by_seed.csv")
    ci = pd.read_csv(RESULTS / "week3_bootstrap.csv").set_index(["theta", "contrast"])
    ink = "#152f43"
    fig, axes = plt.subplots(3, 3, figsize=(12, 8), height_ratios=[5, 3, 2], sharex="row")
    fig.subplots_adjust(left=.18, right=.98, top=.86, bottom=.105, wspace=.17, hspace=.78)
    for i, (title, labels) in enumerate(PANELS):
        for j, (theta, color) in enumerate(((.35, "#375f96"), (.60, "#007966"), (1., "#90551d"))):
            ax = axes[i, j]
            if i == 0:
                ax.set_title(f"θ = {theta:.2f}", color=color, fontsize=13, weight="bold", pad=12)
            ax.axvline(0, lw=1, color="#97a6af")
            frame = seeds[seeds.theta == theta].sort_values("seed")
            for k, label in enumerate(labels):
                row = ci.loc[theta, label]
                offsets = np.linspace(-.23, .23, len(frame))
                ax.scatter(100 * frame[label], k + offsets, s=12, color=color, alpha=.34, lw=0)
                ax.plot([100 * row.ci95_low, 100 * row.ci95_high], [k, k], color=ink, lw=2.4)
                ax.scatter(100 * row.mean_difference, k, color=ink, marker="D", s=21, zorder=4)
            ax.set_yticks(range(len(labels)), list(labels.values()) if j == 0 else [])
            ax.set_ylim(len(labels) - .45, -.55)
            ax.spines[:].set_visible(False)
            ax.tick_params(length=0, colors=ink, labelsize=10)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e8edf0")
            ax.margins(x=.08)
        fig.text(.025, axes[i, 0].get_position().y1 + (.065 if i == 0 else .022),
                 title, color=ink, weight="bold", fontsize=13)
    fig.text(.025, .027, "Percentage points     •     20 paired seeds per estimate     •     "
             "Diamonds show means and bars show 95% bootstrap intervals", fontsize=10, color=ink)
    fig.savefig(RESULTS / "week3_effects.png", dpi=200, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
