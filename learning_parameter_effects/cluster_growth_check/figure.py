"""Visualize the same connected cluster across successive stages of one cycle."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import matplotlib.pyplot as plt
import numpy as np

from analyze import HERE, PRIMARY_THRESHOLD, WAVE_DIR, connected, transitions


STEM = "cluster_growth_during_oscillation"
PALETTE = ("#f1f3f4", "#adc9d6", "#255d82", "#3e9e80")


def track(masks, selected):
    """Follow the largest first component, joining labels by spatial overlap."""
    images = []
    current = None
    prior_display = None
    for j in range(selected[0], selected[-1] + 1):
        labels, sizes = connected(masks[j])
        if current is None:
            chosen = int(sizes.argmax())
        else:
            overlap = np.bincount(labels[current], minlength=len(sizes))
            overlap[0] = 0
            chosen = int(overlap.argmax())
        if not chosen:
            raise ValueError("The selected cluster has no overlapping successor.")
        current = labels == chosen
        if j in selected:
            layers = masks[j].astype(np.uint8)
            layers[current] = 2
            if prior_display is not None:
                layers[current & ~prior_display] = 3
            images.append((j, layers, int(sizes[chosen])))
            prior_display = current
    return images


def render(audit):
    with np.load(WAVE_DIR / "late_fields.npz", allow_pickle=False) as data:
        run, = np.flatnonzero((data["alpha"] == 0.1) & (data["seed"] == 2026))
        time, block, side = data["time"], int(data["block"]), int(data["side"])
        fc = data["cooperation"][run]
        high = data["cooperation_counts"][run].reshape(-1, side, side) >= int(np.ceil(PRIMARY_THRESHOLD * block))
    phases = list(transitions(fc, block))[-2:]
    assert phases[0][0] == phases[1][0]
    assert phases[0][1] == "decline" and phases[1][1] == "recovery"

    ink, muted = "#1d3042", "#526374"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.2, "text.color": ink,
        "axes.titlecolor": ink, "axes.edgecolor": "#b6c2cc", "axes.linewidth": 0.55, "pdf.fonttype": 42,
    })
    fig, axes = plt.subplots(2, 3, figsize=(10.0, 7.1), facecolor="white")
    fig.subplots_adjust(left=0.080, right=0.967, top=0.812, bottom=0.170, wspace=0.14, hspace=0.46)
    titles = (
        "Cooperation decline   ·   sites below 75% cooperation",
        "Cooperation recovery   ·   sites at or above 75% cooperation",
    )
    for row, (_, phase, start, stop) in enumerate(phases):
        mask = high[start:stop + 1]
        if phase == "decline":
            mask = ~mask
        coverage = mask.mean(axis=(1, 2))
        selected = [int(np.argmin(np.abs(coverage - target))) for target in (0.15, 0.35, 0.66)]
        if not selected[0] < selected[1] < selected[2]:
            raise ValueError("Choose distinct increasing snapshots through the transition.")
        for col, (j, image, size) in enumerate(track(mask, selected)):
            ax = axes[row, col]
            ax.imshow(image, cmap=ListedColormap(PALETTE), origin="lower", interpolation="nearest", vmin=0, vmax=3)
            ax.set(xticks=[], yticks=[])
            ax.set_title(f"{time[start + j]:,} rounds   ·   {size:,} sites", fontsize=9.2, pad=6)
            ax.text(-0.091, 1.019, "abcdef"[row * 3 + col], ha="right", va="bottom",
                    transform=ax.transAxes, fontsize=10.7, weight="bold")
            print(phase, int(time[start + j]), size, flush=True)

    left = axes[0, 0].get_position().x0
    for row, title in enumerate(titles):
        fig.text(left, axes[row, 0].get_position().y1 + 0.049, title, fontsize=11.5, weight="bold")
    fig.text(left, 0.977, "Cluster growth during a cooperation cycle", va="top", fontsize=16.5, weight="bold")
    fig.text(left, 0.923,
             r"$\alpha=0.1,\ \gamma=0.996,\ L=50,\ \theta=1,\ \delta=0.1$    Seed 2026",
             va="top", fontsize=9.4, color=muted)
    items = zip(PALETTE, ("Outside the class", "Other qualifying sites", "Tracked cluster", "New to the tracked cluster"))
    fig.legend(handles=[Patch(facecolor=color, label=text) for color, text in items],
               bbox_to_anchor=(left, 0.128), borderaxespad=0, loc="upper left", ncols=4, frameon=False,
               handlelength=1.0, columnspacing=1.28, fontsize=8.75)
    fig.text(
        left, 0.027,
        "Sites are classified by their 50-round cooperation fraction. The cluster is followed by maximum overlap between\n"
        "consecutive samples using four-neighbor connectivity on the periodic lattice. Titles give the tracked cluster's size.",
        va="bottom", fontsize=8.15, color=muted, linespacing=1.35,
    )

    if audit:
        checks = HERE / "figure_checks"
        checks.mkdir(exist_ok=True)
        result = audit(fig, axes=list(axes.flat), strict=True,
                       json_out=checks / f"{STEM}.alignment.json")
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
    render(audit)


if __name__ == "__main__":
    main()
