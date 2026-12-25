"""Draw the paired Q-gap and state-density comparison on a logarithmic time axis."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogFormatterMathtext, LogLocator, MaxNLocator, MultipleLocator, StrMethodFormatter
import numpy as np

from figures import load_seed, save


STATES = (
    (0, "#222222", "-"),
    (1, "#d7681b", (0, (4.2, 2.1))),
    (2, "#1674ab", (0, (5.4, 1.7, 1.2, 1.7))),
)
REGIMES = (
    r"Near-periodic oscillation    $\gamma=0.996$",
    r"Steady cooperation    $\gamma=0.1$",
)
FIGURE_NAME = "fig04_q_gap_state_density_2x2"


def compact_figure(seed, audit):
    cases = list(load_seed(seed))
    figure, axes = plt.subplots(2, 2, figsize=(10.7, 7.35), facecolor="white", sharex=True)
    figure.subplots_adjust(left=0.102, right=0.965, top=0.816, bottom=0.157, wspace=0.32, hspace=0.54)
    dark = "#23282e"
    subdued = "#4a5662"

    for row, (case, regime) in enumerate(zip(cases, REGIMES)):
        delta_ax, density_ax = axes[row]
        keep = case["round"] > 0
        time = case["round"][keep]
        deviations = []
        for state, color, style in STATES:
            gap = (case[f"qc_s{state}"] - case[f"qd_s{state}"])[keep]
            deviations.append(gap[np.isfinite(gap)])
            delta_ax.plot(time, gap, color=color, linestyle=style, linewidth=1.12)
            density_ax.plot(time, case[f"p{state}_block"][keep], color=color, linestyle=style, linewidth=1.15)
        delta_ax.axhline(0, color="#a3a9ae", linewidth=0.65, linestyle=":", zorder=0)
        if row == 0:
            # The last occupied samples of the rare states have much wider Q gaps.
            largest = np.max(np.abs(np.concatenate(deviations)))
            ticks = 10.0 ** np.arange(1, max(1, int(np.ceil(np.log10(largest)))) + 1)
            delta_ax.set_yscale("symlog", linthresh=10)
            delta_ax.set_ylim(-1.15 * ticks[-1], 1.15 * ticks[-1])
            delta_ax.set_yticks(np.r_[-ticks[::-1], 0, ticks])
            delta_ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        else:
            delta_ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
            delta_ax.margins(y=0.10)

        delta_ax.set_ylabel(r"Mean $Q_C-Q_D$ by state", labelpad=7, fontsize=10.4, color=dark)
        density_ax.set_ylabel("State density", labelpad=7, fontsize=10.4, color=dark)
        density_ax.set_ylim(-0.018, 1.024)
        density_ax.yaxis.set_major_locator(MultipleLocator(0.2))
        density_ax.yaxis.set_major_formatter(StrMethodFormatter("{x:.1f}"))

        for col, ax in enumerate((delta_ax, density_ax)):
            ax.set_xscale("log")
            ax.set_xlim(time[0], time[-1])
            ax.xaxis.set_major_locator(LogLocator(base=10))
            ax.xaxis.set_major_formatter(LogFormatterMathtext())
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10)))
            ax.tick_params(axis="both", which="major", direction="in", length=3.8, width=0.75,
                           labelsize=9.7, colors=dark)
            ax.tick_params(axis="x", which="major", labelbottom=True)
            ax.tick_params(axis="x", which="minor", direction="in", length=2.1, width=0.52, colors=dark)
            ax.set_xlabel(r"$t$ (rounds)", labelpad=3.0, fontsize=10.1, color=dark)
            for spine in ax.spines.values():
                spine.set_visible(True)
                spine.set_color(dark)
                spine.set_linewidth(0.80)
            ax.text(0.024, 0.946, f"({'abcd'[2 * row + col]})", transform=ax.transAxes, va="top",
                    fontsize=11.2, weight="bold", color=dark)

        bounds = delta_ax.get_position()
        figure.text(bounds.x0, bounds.y1 + 0.034, regime, fontsize=11.15, weight="bold", color=dark)

    figure.text(0.102, 0.974, "Q gaps and state densities", va="top", fontsize=16.1, weight="bold", color=dark)
    figure.text(
        0.102, 0.924, r"$\alpha=0.1,\ \theta=1,\ \delta=0.1,\ r_{\min}=4,\ r_{\max}=8,\ L=50$"
        + f"     Seed {seed}",
        va="top", fontsize=9.15, color=subdued,
    )
    handles = [Line2D([], [], color=color, linestyle=style, lw=1.35, label=rf"$S_{state}$")
               for state, color, style in STATES]
    figure.legend(handles=handles, ncols=3, loc="upper right", bbox_to_anchor=(0.969, 0.933),
                  frameon=False, fontsize=9.8, handlelength=2.6, columnspacing=1.3, borderaxespad=0)
    figure.text(
        0.102, 0.034,
        "Q gaps are averaged among agents occupying each state at the sampled round. State densities are 50-round means.\n"
        "Gaps in the Q curves indicate unoccupied states. Panel (a) uses a symmetric logarithmic Q-gap axis.",
        va="bottom", fontsize=8.0, linespacing=1.35, color=subdued,
    )
    save(figure, axes, FIGURE_NAME, audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--audit-tools", type=Path)
    args = parser.parse_args()
    audit = None
    if args.audit_tools:
        sys.path.insert(0, str(args.audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        audit = require_matplotlib_panel_alignment
    compact_figure(args.seed, audit)


if __name__ == "__main__":
    main()
