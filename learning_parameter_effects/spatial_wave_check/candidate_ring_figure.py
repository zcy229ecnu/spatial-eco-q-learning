"""Inspect the recorded, unfiltered fields around the longest early candidate."""

import argparse
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.colors import LinearSegmentedColormap, PowerNorm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import map_coordinates

from diagnose import HERE, trough_indices


STEM = "early_candidate_ring"
RADIUS = 8
ANGLES = 2 * np.pi * (np.arange(180) + 0.5) / 180


def sample_ring(field, x, y):
    dx, dy = RADIUS * np.cos(ANGLES), RADIUS * np.sin(ANGLES)
    return np.stack([
        map_coordinates(image, [cy + dy, cx + dx], order=1, mode="grid-wrap")
        for image, cx, cy in zip(field, x, y)
    ])


def render(audit):
    paths = pd.read_csv(HERE / "longest_candidate_paths.csv")
    search = paths[(paths["window"] == "onset") & (paths["field"] == "environment") & (paths["sigma"] == 2)]
    alpha, seed = search.groupby(["alpha", "seed"]).size().idxmax()
    track = search[(search["alpha"] == alpha) & (search["seed"] == seed)]
    x, y = track["x"].to_numpy() + 0.5, track["y"].to_numpy() + 0.5

    with np.load(HERE / "onset_fields.npz", allow_pickle=False) as data:
        j, = np.flatnonzero((data["alpha"] == alpha) & (data["seed"] == seed))
        time = data["time"]
        block, side = int(data["block"]), int(data["side"])
        idx = np.searchsorted(time, track["round"])
        np.testing.assert_array_equal(time[idx], track["round"])
        fc_total = data["cooperation"][j]
        c = data["cooperation_counts"][j, idx].reshape(-1, side, side) / block
        e = data["environment"][j, idx].reshape(-1, side, side)
    ring_c = sample_ring(c, x, y)
    ring_e = sample_ring(e, x, y)
    samples = time[idx]
    peaks = trough_indices(fc_total, block)
    for trough in time[peaks]:
        selected = np.flatnonzero(np.abs(samples - trough) <= 1_500)
        if samples[0] + 1_500 < trough < samples[-1] - 1_500:
            minima = samples[selected[np.argmin(ring_c[selected], axis=0)]]
            p05, p95 = np.quantile(minima, [0.05, 0.95])
            print(f"Trough {trough:,}, angular trough timing span {p95-p05:.0f} rounds.", flush=True)
    print(f"Ring samples at environment quality at least 0.999: {(ring_e >= 0.999).mean():.2%}.", flush=True)

    ink, muted = "#1f2e3b", "#526373"
    mpl.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.1, "text.color": ink,
        "axes.labelcolor": ink, "axes.titlecolor": ink, "axes.linewidth": 0.65,
        "xtick.color": muted, "ytick.color": muted, "pdf.fonttype": 42,
    })
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 4.6), facecolor="white", sharex=True, sharey=True)
    fig.subplots_adjust(left=0.087, right=0.925, top=0.757, bottom=0.197, wspace=0.36)
    coop_cmap = LinearSegmentedColormap.from_list("ring cooperation", ["#f8e9d5", "#dba461", "#98bfcd", "#1b567d"])
    extent = ((samples[0] - block / 2) / 1_000, (samples[-1] + block / 2) / 1_000, 0, 360)
    settings = [
        ("a   Local cooperation", ring_c, coop_cmap, mpl.colors.Normalize(0, 1),
         [0, 0.25, 0.5, 0.75, 1], "Cooperation fraction"),
        ("b   Environmental loss", 1 - ring_e, "YlOrRd", PowerNorm(0.45, 0, 1),
         [0, 0.01, 0.1, 0.5, 1], r"Local $1-n_i$"),
    ]
    for ax, (title, ring, cmap, norm, ticks, units) in zip(axs, settings):
        im = ax.imshow(ring.T, origin="lower", cmap=cmap, norm=norm, aspect="auto",
                       extent=extent, interpolation="nearest")
        ax.set_title(title, fontsize=10.6, weight="bold", loc="left", pad=7)
        ax.set_xlabel("Round (thousands)")
        ax.set_yticks([0, 90, 180, 270, 360])
        ax.set_xticks([80, 90, 100, 110])
        bounds = ax.get_position()
        cax = fig.add_axes([bounds.x1 + 0.010, bounds.y0, 0.014, bounds.height])
        cb = fig.colorbar(im, cax=cax, ticks=ticks, format=mpl.ticker.StrMethodFormatter("{x:g}"))
        cb.ax.tick_params(length=2.4, pad=2.5, labelsize=8.4)
        cb.set_label(units, labelpad=5, fontsize=8.7)
        cb.outline.set_linewidth(0.55)
    axs[0].set_ylabel("Angle around candidate (degrees)")
    fig.text(0.087, 0.978, "Fields around the longest early environmental candidate", fontsize=16, weight="bold", va="top")
    fig.text(0.087, 0.894, rf"$\alpha={alpha:g},\ \gamma=0.996,\ L=50$    Seed {seed:d}    "
             f"Rounds {samples[0]:,}–{samples[-1]:,}", va="top", fontsize=9.35, color=muted)
    fig.text(
        0.087, 0.028,
        "The sampling circle follows the candidate at a radius of eight lattice sites. The panels show 50-round field means\n"
        "interpolated on the circle. The environmental color scale expands small losses.",
        va="bottom", fontsize=8.2, linespacing=1.35, color=muted,
    )
    if audit:
        out = HERE / "figure_checks"
        out.mkdir(exist_ok=True)
        report = audit(fig, axes=list(axs), strict=True, json_out=out / f"{STEM}.alignment.json")
        print(report["verdict"], flush=True)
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
