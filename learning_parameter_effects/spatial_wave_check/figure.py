"""Plot local cooperation through a drop and the corresponding spatial phase."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.colors import LinearSegmentedColormap
import matplotlib.pyplot as plt
import numpy as np

from diagnose import HERE, local_field, one_cycle_phase, phase_metrics, trough_indices


INK, MUTED = "#1f2e3b", "#526373"
STEM = "spatial_cooperation_phase"


def plot(audit):
    with np.load(HERE / "late_fields.npz", allow_pickle=False) as data:
        time = data["time"]
        block, side = int(data["block"]), int(data["side"])
        settings = data["alpha"]
        seeds, global_fc, counts = data["seed"], data["cooperation"], data["cooperation_counts"]

    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2, "text.color": INK,
        "axes.titlecolor": INK, "axes.labelcolor": INK, "axes.edgecolor": "#a5b3be",
        "axes.linewidth": 0.45, "pdf.fonttype": 42, "xtick.color": MUTED,
    })
    fig, axes = plt.subplots(2, 4, figsize=(12.1, 6.65), facecolor="white")
    fig.subplots_adjust(left=0.080, right=0.978, bottom=0.228, top=0.807, wspace=0.115, hspace=0.39)
    cooperation_cmap = LinearSegmentedColormap.from_list(
        "cooperation", ["#f8e9d5", "#dba461", "#98bfcd", "#1b567d"]
    )
    names = ("Decline", "Cooperation trough", "Recovery", "Cycle phase")
    for row, alpha in enumerate((0.1, 0.5)):
        i, = np.flatnonzero((settings == alpha) & (seeds == 2026))
        fc = global_fc[i]
        troughs = trough_indices(fc, block)
        trough = troughs[-2]
        left, right = (troughs[-3] + trough) // 2, (trough + troughs[-1]) // 2
        field = local_field(counts[i, left:right], side, block, sigma=1.0)
        center = trough - left
        fc_cycle = fc[left:right]
        fall = np.argmin(np.abs(fc_cycle[:center] - 0.8))
        recovery = center + 1 + np.argmin(np.abs(fc_cycle[center + 1:] - 0.8))
        for col, phase_index in enumerate((fall, center, recovery)):
            ax = axes[row, col]
            c_plot = ax.imshow(
                field[phase_index], origin="lower", interpolation="nearest",
                cmap=cooperation_cmap, vmin=0.0, vmax=1.0,
            )
            step = time[left + phase_index]
            ax.set_title(f"{step:,} rounds   ·   {fc_cycle[phase_index]:.1%}", fontsize=8.7, pad=6)

        complex_map = one_cycle_phase(field)
        phase, relative, _, _, reliable = phase_metrics(complex_map)
        coherence = np.abs(np.mean(np.exp(1j * phase[reliable])))
        p05, p95 = np.quantile(relative[reliable], (0.05, 0.95))
        span = np.rad2deg(p95 - p05)
        phase_map = np.ma.masked_where(~reliable, np.rad2deg(relative))
        phase_ax = axes[row, -1]
        phase_plot = phase_ax.imshow(
            phase_map, origin="lower", interpolation="nearest", cmap="twilight",
            vmin=-180, vmax=180,
        )
        phase_ax.set_title(f"R = {coherence:.3f}   ·   90% span {span:.0f}°", fontsize=8.7, pad=6)

        for col, ax in enumerate(axes[row]):
            ax.set(xticks=[], yticks=[])
            ax.text(-0.055, 1.022, "abcdefgh"[row * 4 + col], transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=10.5, weight="bold")

    for col, name in enumerate(names):
        bounds = axes[0, col].get_position()
        fig.text((bounds.x0 + bounds.x1) / 2, 0.865, name, ha="center", fontsize=10.8, weight="bold")
    for row, alpha in enumerate((0.1, 0.5)):
        bounds = axes[row, 0].get_position()
        fig.text(
            bounds.x0 - 0.040, (bounds.y0 + bounds.y1) / 2, rf"$\alpha={alpha:g}$",
            ha="center", va="center", rotation=90, fontsize=12, color=INK, weight="bold",
        )

    start = axes[0, 0].get_position().x0
    fig.text(start, 0.979, "Spatial structure of a cooperation collapse", va="top", fontsize=17, weight="bold")
    fig.text(start, 0.922, r"$\gamma=0.996,\ \theta=1,\ \delta=0.1,\ r_{\min}=4,\ r_{\max}=8,"
             r"\ L=50,\ \varepsilon=0.01,\ D=0$    Seed 2026", va="top", fontsize=9.3, color=MUTED)
    box = axes[-1, 2].get_position()
    cax = fig.add_axes([start, 0.168, box.x1 - start, 0.014])
    cbar = fig.colorbar(c_plot, cax=cax, orientation="horizontal", ticks=np.linspace(0, 1, 6))
    cbar.set_label("Local fraction of cooperators", fontsize=8.7, labelpad=2)
    bounds = axes[-1, -1].get_position()
    phase_cax = fig.add_axes([bounds.x0, 0.168, bounds.width, 0.014])
    phase_cbar = fig.colorbar(phase_plot, cax=phase_cax, orientation="horizontal",
                             ticks=[-180, -90, 0, 90, 180])
    phase_cbar.set_label("Relative phase (degrees)", fontsize=8.7, labelpad=2)
    for cb in (cbar, phase_cbar):
        cb.ax.tick_params(length=2.4, pad=2, labelsize=8.4)
        cb.outline.set_linewidth(0.55)

    fig.text(
        start, 0.028,
        "The maps use 50-round cooperation averages and periodic Gaussian smoothing with a width of one lattice site.\n"
        "Phase is taken from the first harmonic of each complete cycle relative to its spatial mean.",
        fontsize=8.3, color=MUTED, va="bottom", linespacing=1.35,
    )
    if audit:
        directory = HERE / "figure_checks"
        directory.mkdir(exist_ok=True)
        result = audit(fig, axes=list(axes.flat), strict=True,
                       json_out=directory / f"{STEM}.alignment.json")
        print(result["verdict"], flush=True)
    fig.savefig(HERE / f"{STEM}.pdf")
    fig.savefig(HERE / f"{STEM}.png", dpi=300)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-tools", type=Path)
    args = parser.parse_args()
    audit = None
    if args.audit_tools:
        sys.path.insert(0, str(args.audit_tools))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        audit = require_matplotlib_panel_alignment
    plot(audit)


if __name__ == "__main__":
    main()
