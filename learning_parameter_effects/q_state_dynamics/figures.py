"""Plot the Q values, Q gap and environmental state densities for a matched seed."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, MaxNLocator, NullLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from replay import ALPHA, BLOCK, GAMMAS, HERE, RESULT


INK, MUTED, GRID = "#1e3143", "#526274", "#e5ebef"
COOP, DEFECT, GAP = "#236a99", "#bc573b", "#5f588c"
STATE_COLORS = ("#b96c49", "#b89227", "#287d6d")
STATE_NAMES = ("Crisis S₀", "Warning S₁", "Healthy S₂")
LATE_START = 1_740_000
SETTINGS = (
    r"$\alpha=0.1,\ \theta=1,\ \delta=0.1,\ r_{\min}=4,\ r_{\max}=8,"
    r"\ L=50,\ N=2500,\ \varepsilon=0.01,\ D=0,\ c=1$"
)
LOG_ROUNDS = [0, 50, 100, 1_000, 10_000, 100_000, 1_000_000]
LOG_LABELS = ["0", "50", "100", "1,000", "10,000", "100,000", "1,000,000"]


mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.2,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.titlecolor": INK,
    "axes.edgecolor": "#a8b6c2",
    "axes.linewidth": 0.60,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.major.width": 0.55,
    "ytick.major.width": 0.55,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "legend.frameon": False,
})


def load_seed(seed):
    with np.load(RESULT, allow_pickle=False) as data:
        times = data["round"]
        metrics = data["metrics"]
        traces = data["values"]
        if float(data["alpha"]) != ALPHA or int(data["sample_interval"]) != BLOCK:
            raise ValueError("The archive does not match the expected alpha or sampling interval.")
        for gamma in GAMMAS:
            run, = np.flatnonzero((data["gamma"] == gamma) & (data["seed"] == seed))
            values = traces[run]
            result = dict(zip(metrics, values.T))
            result["round"] = times
            yield result


def heading(fig, axes, title, seed):
    fig.text(0.085, 0.978, title, va="top", fontsize=16.4, weight="bold")
    fig.text(0.085, 0.929, SETTINGS + f"     Seed {seed}", va="top", color=MUTED, fontsize=9.3)
    for col, text in enumerate(("Near-periodic oscillation    γ = 0.996", "Steady cooperation    γ = 0.1")):
        fig.text(axes[0, col].get_position().x0, 0.876, text, fontsize=11.25, weight="bold")


def panel(ax, label, ylabel):
    ax.set_title(label, loc="left", fontsize=9.6, weight="bold", pad=5)
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4))


def legends_notes(fig, labels, lines):
    handles = [Line2D([], [], color=color, linestyle=style, linewidth=1.6, label=label)
               for label, color, style in labels]
    fig.legend(handles=handles, ncols=len(handles), loc="upper left", borderaxespad=0,
               bbox_to_anchor=(0.085, 0.104), handlelength=1.7, columnspacing=1.6)
    fig.text(0.085, 0.026, "\n".join(lines), color=MUTED, va="bottom", fontsize=8.2, linespacing=1.35)


def save(fig, axes, filename, audit):
    if audit:
        qa = HERE / "figure_checks"
        qa.mkdir(exist_ok=True)
        report = audit(fig, axes=list(axes.flat), json_out=qa / f"{filename}.alignment.json", strict=True)
        print(filename, report["verdict"], flush=True)
    fig.savefig(HERE / f"{filename}.pdf")
    fig.savefig(HERE / f"{filename}.png", dpi=300)
    plt.close(fig)


def density(ax, x, traces, show_note=False):
    for key, color, style, order in zip(
        ("p2_block", "p1_block", "p0_block"), STATE_COLORS[::-1], ("-", "-", (0, (3, 2))), (2, 2, 3)
    ):
        ax.plot(x, 100 * traces[key], color=color, linewidth=1.25, linestyle=style, zorder=order)
    ax.set_ylim(-5, 105)
    ax.set_yticks([0, 50, 100])
    if show_note and np.all(traces["p2_block"] == 1):
        ax.text(0.035, 0.61, "Healthy S₂   100%", transform=ax.transAxes, color=STATE_COLORS[-1], fontsize=9.4)
        ax.text(0.035, 0.25, "Crisis S₀ and warning S₁   0%", transform=ax.transAxes, color=MUTED, fontsize=9.1)


def q_values(ax, x, qc, qd):
    ax.plot(x, qc, color=COOP, linewidth=1.4)
    ax.plot(x, qd, color=DEFECT, linewidth=1.15, linestyle=(0, (4, 2)))


def log_time(axes, end):
    axes[0, 0].set_xlim(0, np.log10(end + 1) + 0.04)
    for ax in axes[-1, :]:
        ax.set_xticks(np.log10(np.array(LOG_ROUNDS) + 1), LOG_LABELS)
        ax.set_xlabel("Round (log spacing)")


def overview(runs, seed, audit):
    fig, axes = plt.subplots(3, 2, figsize=(12.35, 8.25), facecolor="white", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.165, top=0.828, wspace=0.23, hspace=0.39)
    for col, run in enumerate(runs):
        x = np.log10(run["round"] + 1)
        top, q_ax, state_ax = axes[:, col]
        panel(top, f"{'ab'[col]}   Cooperation", "Cooperation (%)")
        top.plot(x, 100 * run["fc_block"], color=INK, linewidth=0.90)
        top.set(ylim=(0, 103), yticks=[0, 25, 50, 75, 100])
        panel(q_ax, f"{'cd'[col]}   Average Q in the current state", "Average Q")
        q_values(q_ax, x, run["qc"], run["qd"])
        panel(state_ax, f"{'ef'[col]}   Environmental state density", "Density (%)")
        density(state_ax, x, run)
    log_time(axes, int(runs[0]["round"][-1]))
    heading(fig, axes, "Q values and state densities from random initialization", seed)
    legends_notes(fig, [
        ("Cooperation Q", COOP, "-"), ("Defection Q", DEFECT, (0, (4, 2))),
        (STATE_NAMES[0], STATE_COLORS[0], (0, (3, 2))),
        (STATE_NAMES[1], STATE_COLORS[1], "-"), (STATE_NAMES[2], STATE_COLORS[2], "-"),
    ], [
        "Q values are sampled after the update every 50 rounds, averaging over all agents at their current states.",
        "Cooperation and state densities use 50-round means. Q axes show original values and use separate ranges.",
    ])
    save(fig, axes, "fig01_q_and_state_overview", audit)


def late_cycles(runs, seed, audit):
    late_runs = [{key: value[run["round"] >= LATE_START] for key, value in run.items()} for run in runs]
    end = int(late_runs[0]["round"][-1])
    peaks, _ = find_peaks(-late_runs[0]["fc_block"], prominence=0.30, distance=5_000 // BLOCK)
    troughs = late_runs[0]["round"][peaks] / 1_000_000
    both_gaps = np.concatenate([run["dq"] for run in late_runs])
    positive_gap = np.all(both_gaps > 0)

    fig, axes = plt.subplots(4, 2, figsize=(12.35, 10.25), facecolor="white", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.151, top=0.837, wspace=0.23, hspace=0.49)
    for col, run in enumerate(late_runs):
        x = run["round"] / 1_000_000
        top, q_ax, gap_ax, state_ax = axes[:, col]
        panel(top, f"{'ab'[col]}   Cooperation", "Cooperation (%)")
        top.plot(x, 100 * run["fc_block"], color=INK, linewidth=1.12, zorder=3)
        top.set(ylim=(48, 102), yticks=[50, 75, 100])
        panel(q_ax, f"{'cd'[col]}   Average Q in the current state", "Average Q")
        q_values(q_ax, x, run["qc"], run["qd"])
        panel(gap_ax, f"{'ef'[col]}   Average Q gap", r"$\overline{Q}_C-\overline{Q}_D$")
        gap_ax.plot(x, run["dq"], color=GAP, linewidth=1.13)
        if positive_gap:
            gap_ax.set_yscale("log")
            ticks = 10.0 ** np.arange(np.floor(np.log10(both_gaps.min())), np.ceil(np.log10(both_gaps.max())) + 1)
            gap_ax.set_ylim(ticks[0], ticks[-1] * 1.1)
            gap_ax.set_yticks(ticks, [f"{tick:g}" for tick in ticks])
            gap_ax.yaxis.set_minor_locator(NullLocator())
        else:
            lower, upper = both_gaps.min(), both_gaps.max()
            gap_ax.set_ylim(lower - 0.04 * (upper - lower), upper + 0.04 * (upper - lower))
            gap_ax.axhline(0, color=MUTED, linewidth=0.75, linestyle=":")
        panel(state_ax, f"{'gh'[col]}   Environmental state density", "Density (%)")
        density(state_ax, x, run, show_note=True)
        if col == 0:
            for ax in (top, q_ax, gap_ax):
                for t in troughs:
                    ax.axvline(t, color="#aab9c5", linestyle=(0, (2, 2)), linewidth=0.8, zorder=1)
            top.scatter(x[peaks], 100 * run["fc_block"][peaks], s=15, color=DEFECT, zorder=4)
        axes[-1, col].set_xlim(LATE_START / 1_000_000, end / 1_000_000)
        axes[-1, col].xaxis.set_major_locator(FixedLocator(np.arange(LATE_START, end + 1, 10_000) / 1_000_000))
        axes[-1, col].set_xlabel("Round (millions)")
    heading(fig, axes, "Late cooperation drops coincide with a narrowing Q gap", seed)
    axis_note = "Both positive Q-gap series are shown on a log scale." if positive_gap else "Both Q-gap panels share a linear scale."
    legends_notes(fig, [
        ("Cooperation Q", COOP, "-"), ("Defection Q", DEFECT, (0, (4, 2))),
        ("Q gap", GAP, "-"), ("State densities", STATE_COLORS[2], "-"),
    ], [
        f"Common time interval {LATE_START:,}–{end:,}. Vertical guides mark cooperation troughs in the oscillatory run.",
        axis_note + " Cooperation and state densities are 50-round means.",
    ])
    save(fig, axes, "fig02_q_and_state_late_cycles", audit)


def conditional_q(runs, seed, audit):
    fig, axes = plt.subplots(3, 2, figsize=(12.35, 8.25), facecolor="white", sharex=True)
    fig.subplots_adjust(left=0.085, right=0.97, bottom=0.165, top=0.828, wspace=0.23, hspace=0.39)
    for col, run in enumerate(runs):
        x = np.log10(run["round"] + 1)
        for row, name in enumerate(STATE_NAMES):
            ax = axes[row, col]
            panel(ax, f"{'abcdef'[row * 2 + col]}   {name}", "Conditional average Q")
            q_values(ax, x, run[f"qc_s{row}"], run[f"qd_s{row}"])
    log_time(axes, int(runs[0]["round"][-1]))
    heading(fig, axes, "Average Q among agents in each environmental state", seed)
    legends_notes(fig, [("Cooperation Q", COOP, "-"), ("Defection Q", DEFECT, (0, (4, 2)))], [
        "For each action, its Q values are averaged over agents occupying the specified state at the sampled round.",
        "Gaps indicate unoccupied states. Axes display original Q values with panel-specific ranges.",
    ])
    save(fig, axes, "fig03_q_by_occupied_state", audit)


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
    runs = list(load_seed(args.seed))
    overview(runs, args.seed, audit)
    late_cycles(runs, args.seed, audit)
    conditional_q(runs, args.seed, audit)
    tables = [pd.DataFrame(run).assign(alpha=ALPHA, gamma=gamma, seed=args.seed)
              for run, gamma in zip(runs, GAMMAS)]
    pd.concat(tables, ignore_index=True).to_csv(
        HERE / f"q_state_seed{args.seed}.csv", index=False, encoding="utf-8-sig", float_format="%.10g",
    )


if __name__ == "__main__":
    main()
