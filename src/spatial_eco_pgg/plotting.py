"""Shared publication-grade Matplotlib styling matching the repository's reference figures."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


INK = "#1f2d3d"
MUTED = "#4f6071"
GRID = "#e7ebef"
BLUE = "#236a99"
CORAL = "#b94f31"
PURPLE = "#6c5b95"
TEAL = "#287d6d"
OCHRE = "#c48a2c"
SLATE = "#6f7d8c"

PALETTE = (BLUE, CORAL, TEAL, PURPLE, OCHRE, SLATE)

COOP_CMAP = LinearSegmentedColormap.from_list(
    "pgg_cooperation", ["#f8e9d5", "#dba461", "#98bfcd", "#1b567d"]
)
MEAN_CMAP = LinearSegmentedColormap.from_list(
    "pgg_mean", ["#f0f3f8", "#91b4cb", "#0f527b"]
)
SPAN_CMAP = LinearSegmentedColormap.from_list(
    "pgg_span", ["#fdf7f0", "#eaa776", "#9a3926"]
)
DIFF_CMAP = LinearSegmentedColormap.from_list(
    "pgg_diff", ["#1f5c85", "#9bc0d8", "#f7f8fa", "#e8a586", "#9d3623"]
)


def apply_style() -> None:
    """Apply clean publication rcParams consistent with reference/fig01_parameter_maps.png."""
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.0,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.titlecolor": INK,
        "axes.edgecolor": "#b8c2cc",
        "axes.linewidth": 0.60,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "xtick.major.width": 0.50,
        "ytick.major.width": 0.50,
        "xtick.major.size": 3.0,
        "ytick.major.size": 3.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "dejavusans",
        "axes.formatter.use_mathtext": True,
        "legend.frameon": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })


def add_header(fig: plt.Figure, title: str, subtitle: str, *, left: float = 0.075) -> None:
    fig.text(left, 0.976, title, fontsize=15.5, weight="bold", va="top", color=INK)
    fig.text(left, 0.928, subtitle, fontsize=9.2, color=MUTED, va="top")


def add_footer(fig: plt.Figure, lines: list[str], *, left: float = 0.075) -> None:
    fig.text(left, 0.018, "\n".join(lines), fontsize=8.1, color=MUTED, linespacing=1.32, va="bottom")


def save_figure(fig: plt.Figure, out_dir: Path, stem: str, *, save_pdf: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300, facecolor="white")
    if save_pdf:
        fig.savefig(out_dir / f"{stem}.pdf", facecolor="white")
    plt.close(fig)
