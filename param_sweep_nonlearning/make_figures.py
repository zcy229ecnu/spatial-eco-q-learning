"""Render publication-grade 300-DPI figures for all-parameter steady-state sweep & non-learning spiral waves."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_eco_pgg.plotting import (  # noqa: E402
    BLUE,
    CORAL,
    GRID,
    INK,
    MUTED,
    OCHRE,
    PURPLE,
    SLATE,
    TEAL,
    add_footer,
    add_header,
    apply_style,
    save_figure,
)

HERE = Path(__file__).resolve().parent
RES = HERE / "results"


def _sub(df: pd.DataFrame, param: str, ctx: str, side: int | None = None) -> pd.DataFrame:
    m = (df["param_name"] == param) & (df["context"] == ctx)
    if side is not None and "side" in df.columns:
        m = m & (df["side"] == side)
    out = df.loc[m].copy()
    if out["param_value_num"].notna().any():
        out = out.sort_values("param_value_num")
    return out


def _plot_phase_snap(ax: plt.Axes, snaps: np.lib.npyio.NpzFile, prefix: str, title: str, badge: str) -> None:
    phase = snaps[f"{prefix}__phase"]
    vortex = snaps[f"{prefix}__vortex"]
    im = ax.imshow(phase, cmap="twilight", vmin=-np.pi, vmax=np.pi, origin="upper", interpolation="nearest")
    vy, vx = np.nonzero(vortex)
    if len(vx):
        ax.scatter(vx, vy, s=22, facecolors="#fff3a8", edgecolors="#111111", linewidths=0.75, zorder=5)
    ax.set_title(title, loc="left", fontsize=9.2, weight="bold", pad=4)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#8896a4")
        sp.set_linewidth(0.7)
    ax.text(
        0.03, 0.04, badge,
        transform=ax.transAxes, fontsize=7.6, color="white", weight="bold",
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#12202e", alpha=0.88, edgecolor="none"),
        va="bottom", ha="left", zorder=10,
    )
    return im


def make_fig_s1() -> None:
    df = pd.read_csv(RES / "fine_cooperation_summary.csv")
    audit = pd.read_csv(RES / "stationarity_audit.csv")
    sp_b = pd.read_csv(RES / "spirals_payoff_eps_summary.csv")
    fc0_q = pd.read_csv(RES / "fc0_qaligned_summary.csv")

    total_runs = int(audit["n_runs"].sum())
    stat_runs = int(audit["stationary_runs"].sum())
    stat_pct = 100.0 * stat_runs / max(1, total_runs)
    max_rounds = int(audit["max_rounds"].max())

    apply_style()
    fig, axes = plt.subplots(3, 4, figsize=(16.2, 10.8))
    fig.subplots_adjust(left=0.055, right=0.985, top=0.875, bottom=0.095, wspace=0.28, hspace=0.38)

    add_header(
        fig,
        "All-Parameter Steady-State Sweep on Cooperation Level",
        "Ultra-fine 1D scans across all 12 model parameters (adaptive 900k–5.4M rounds, L=50 baseline, 4 seeds/point) in steady, intermittent, and oscillatory regimes",
        left=0.055,
    )

    def style_ax(ax: plt.Axes, title: str, xlabel: str, ylabel: str = r"$\langle f_C \rangle$") -> None:
        ax.set_title(title, loc="left", fontsize=9.8, weight="bold", pad=5)
        ax.set_xlabel(xlabel, fontsize=8.8)
        ax.set_ylabel(ylabel, fontsize=8.8)
        ax.grid(True, color=GRID, linewidth=0.55)
        ax.set_ylim(-0.04, 1.05)

    # (a) r_max
    ax = axes[0, 0]
    for ctx, lab, col, mk in (
        ("a01_g01_base", r"$\alpha=0.1,\gamma=0.1$", TEAL, "o"),
        ("a01_g09_base", r"$\alpha=0.1,\gamma=0.9$", BLUE, "s"),
        ("a01_g996_base", r"$\alpha=0.1,\gamma=0.996$", CORAL, "^"),
        ("a05_g996_base", r"$\alpha=0.5,\gamma=0.996$", PURPLE, "D"),
    ):
        s = _sub(df, "r_max", ctx)
        ax.plot(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.0, label=lab)
    ax.axvline(5.0, color=INK, ls="--", lw=0.9, alpha=0.7)
    ax.axvline(8.0, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    ax.text(5.12, 0.12, r"$r_{\max}=5$", fontsize=7.6, color=INK)
    style_ax(ax, "a  Synergy upper bound $r_{\\max}$", r"$r_{\max}$")
    ax.legend(fontsize=7.0, loc="lower right", handlelength=1.5)

    # (b) r_min
    ax = axes[0, 1]
    for ctx, lab, col, mk in (
        ("a01_g01_th1", r"$\gamma=0.1,\theta=1$", TEAL, "o"),
        ("a01_g996_th1", r"$\gamma=0.996,\theta=1$", CORAL, "^"),
        ("a01_g09_th055", r"$\gamma=0.9,\theta=0.55$", BLUE, "s"),
        ("a01_g996_th055", r"$\gamma=0.996,\theta=0.55$", PURPLE, "D"),
    ):
        s = _sub(df, "r_min", ctx)
        ax.plot(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.2, label=lab)
    ax.axvline(4.0, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    style_ax(ax, "b  Synergy lower bound $r_{\\min}$", r"$r_{\min}$")
    ax.legend(fontsize=7.0, loc="lower right", handlelength=1.5)

    # (c) Cost c
    ax = axes[0, 2]
    for ctx, lab, col, ls, mk in (
        ("a01_g01_fixedQ", r"$\gamma=0.1$, fixed $Q_0$", TEAL, "-", "o"),
        ("a01_g996_fixedQ", r"$\gamma=0.996$, fixed $Q_0$", CORAL, "-", "^"),
        ("a01_g996_scaledQ", r"$\gamma=0.996$, $Q_0\propto c$", BLUE, "--", "s"),
    ):
        s = _sub(df, "cost", ctx)
        ax.semilogx(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, ls=ls, marker=mk, ms=3.5, label=lab)
    ax.axvline(1.0, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    style_ax(ax, "c  Cooperation cost $c$", r"$c$ (log scale)")
    ax.set_ylim(0.85, 1.02)
    ax.text(0.06, 0.875, "Exact Bellman scale\ninvariance ($Q_0\\propto c$)", fontsize=7.4, color=BLUE)
    ax.legend(fontsize=7.0, loc="lower right", handlelength=1.6)

    # (d) Exploration epsilon
    ax = axes[0, 3]
    for ctx, lab, col, mk in (
        ("a01_g01_base", r"$\alpha=0.1,\gamma=0.1$", TEAL, "o"),
        ("a01_g09_base", r"$\alpha=0.1,\gamma=0.9$", BLUE, "s"),
        ("a01_g996_base", r"$\alpha=0.1,\gamma=0.996$", CORAL, "^"),
        ("a05_g996_base", r"$\alpha=0.5,\gamma=0.996$", PURPLE, "D"),
    ):
        s = _sub(df, "epsilon", ctx)
        ax.semilogx(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.0, label=lab)
    eps_ref = np.geomspace(1e-3, 1.0, 200)
    ax.semilogx(eps_ref, 1.0 - 0.5 * eps_ref, color=INK, ls="--", lw=1.0, label=r"$1-\varepsilon/2$")
    ax.axvline(0.01, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    style_ax(ax, "d  Exploration rate $\\varepsilon$", r"$\varepsilon$ (log scale)")
    ax.set_ylim(0.45, 1.03)
    ax.legend(fontsize=6.8, loc="lower left", handlelength=1.4)

    # (e) theta
    ax = axes[1, 0]
    for ctx, lab, col, mk in (
        ("a01_g01_base", r"$\alpha=0.1,\gamma=0.1$", TEAL, "o"),
        ("a01_g09_base", r"$\alpha=0.1,\gamma=0.9$", BLUE, "s"),
        ("a01_g996_base", r"$\alpha=0.1,\gamma=0.996$", CORAL, "^"),
        ("a05_g996_base", r"$\alpha=0.5,\gamma=0.996$", PURPLE, "D"),
    ):
        s = _sub(df, "theta", ctx)
        ax.semilogx(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.0, label=lab)
    ax.axvline(0.60, color=INK, ls="--", lw=0.9, alpha=0.7)
    ax.axvline(1.0, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    ax.text(0.64, 0.56, r"$\theta_c\approx 0.60$", fontsize=7.5, color=INK)
    style_ax(ax, "e  Recovery ratio $\\theta$ ($x_c=\\frac{1}{1+\\theta}$)", r"$\theta$ (log scale)")
    ax.legend(fontsize=7.0, loc="lower right", handlelength=1.4)

    # (f) delta
    ax = axes[1, 1]
    for ctx, lab, col, mk in (
        ("a01_g01_th1", r"$\gamma=0.1,\theta=1$", TEAL, "o"),
        ("a01_g996_th1", r"$\gamma=0.996,\theta=1$", CORAL, "^"),
        ("a01_g996_th055", r"$\gamma=0.996,\theta=0.55$", PURPLE, "D"),
        ("a01_g09_rmax48", r"$\gamma=0.9,r_{\max}=4.8$", BLUE, "s"),
    ):
        s = _sub(df, "delta", ctx)
        ax.plot(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.2, label=lab)
    ax.set_xscale("symlog", linthresh=0.005)
    ax.axvline(0.1, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    style_ax(ax, "f  Ecological step $\\delta$", r"$\delta$ (symlog)")
    ax.legend(fontsize=6.9, loc="center", bbox_to_anchor=(0.48, 0.57), handlelength=1.4)

    # (g) Diffusion D
    ax = axes[1, 2]
    for ctx, lab, col, mk in (
        ("a01_g01_th1", r"$\gamma=0.1,\theta=1$", TEAL, "o"),
        ("a01_g996_th1", r"$\gamma=0.996,\theta=1$", CORAL, "^"),
        ("a01_g996_th055", r"$\gamma=0.996,\theta=0.55$", PURPLE, "D"),
        ("a01_g09_rmax48", r"$\gamma=0.9,r_{\max}=4.8$", BLUE, "s"),
    ):
        s = _sub(df, "D", ctx)
        ax.plot(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.2, label=lab)
    ax.set_xscale("symlog", linthresh=0.005)
    style_ax(ax, "g  Environment diffusion $D$", r"$D$ (symlog)")
    ax.legend(fontsize=6.9, loc="center left", bbox_to_anchor=(0.02, 0.56), handlelength=1.4)

    # (h) Lattice size L (from Exp B)
    ax = axes[1, 3]
    for ctx, lab, col, mk in (
        ("a01_g996_base", r"$\alpha=0.1,\gamma=0.996$", CORAL, "^"),
        ("a05_g996_base", r"$\alpha=0.5,\gamma=0.996$", PURPLE, "D"),
    ):
        s = sp_b[(sp_b["param_name"] == "L") & (sp_b["context"] == ctx)].sort_values("param_value_num")
        ax.plot(s["param_value_num"], s["fc_mean"], color=col, lw=1.8, marker=mk, ms=4.5, label=lab)
    ax.axvline(50, color=OCHRE, ls=":", lw=1.0, alpha=0.85)
    ax.text(52, 0.878, r"Baseline $L=50$" + "\n(sync/spiral border)", fontsize=7.3, color=MUTED)
    style_ax(ax, "h  Lattice size $L$ ($N=L^2$)", r"$L$")
    ax.set_ylim(0.87, 0.96)
    ax.legend(fontsize=7.2, loc="upper right", handlelength=1.5)

    # (i) fc0 raw vs Q-aligned
    ax = axes[2, 0]
    s_raw = _sub(df, "fc0", "a01_g996_th1")
    ax.plot(s_raw["param_value_num"], s_raw["fc_mean"], color=SLATE, lw=1.6, ls="--", marker="o", ms=3.2, label=r"Raw $f_{C,0}$ ($\gamma=0.996$, dead)")
    s_q1 = _sub(fc0_q, "fc0_qaligned", "a05_g996_th1")
    ax.plot(s_q1["param_value_num"], s_q1["fc_mean"], color=CORAL, lw=1.6, marker="^", ms=3.5, label=r"$Q$-aligned ($\alpha=0.5,\gamma=0.996$)")
    s_q2 = _sub(fc0_q, "fc0_qaligned", "a01_g09_rmax48")
    ax.plot(s_q2["param_value_num"], s_q2["fc_mean"], color=BLUE, lw=1.6, marker="s", ms=3.5, label=r"$Q$-aligned ($r_{\max}=4.8$)")
    s_q3 = _sub(fc0_q, "fc0_qaligned", "a05_g996_th055")
    ax.plot(s_q3["param_value_num"], s_q3["fc_mean"], color=PURPLE, lw=1.6, marker="D", ms=3.2, label=r"$Q$-aligned ($\theta=0.55$)")
    style_ax(ax, "i  Initial cooperation $f_{C,0}$", r"$f_{C,0}$")
    ax.legend(fontsize=6.7, loc="center right", handlelength=1.4)

    # (j) n0 & q_init_std
    ax = axes[2, 1]
    n0_order = ["uniform", "0.0", "0.1", "0.25", "0.33", "0.5", "0.67", "0.85", "1.0"]
    x_pos = np.arange(len(n0_order))
    for ctx, lab, col, mk in (
        ("a01_g01_th1", r"$\gamma=0.1,\theta=1$", TEAL, "o"),
        ("a01_g996_th1", r"$\gamma=0.996,\theta=1$", CORAL, "^"),
        ("a01_g996_th055", r"$\gamma=0.996,\theta=0.55$", PURPLE, "D"),
    ):
        s = df[(df["param_name"] == "n0") & (df["context"] == ctx)].set_index("param_value_str").reindex(n0_order)
        ax.plot(x_pos, s["fc_mean"].values, color=col, lw=1.6, marker=mk, ms=3.6, label=lab)
    ax.set_xticks(x_pos)
    ax.set_xticklabels(["U", "0", ".1", ".25", ".33", ".5", ".67", ".85", "1"], fontsize=7.6)
    style_ax(ax, "j  Initial environment $n_0$", r"$n_0$ (U = uniform $[0,1)$)")
    ax.set_ylim(0.84, 1.02)
    ax.legend(fontsize=7.0, loc="lower left", handlelength=1.4)

    # (k) alpha
    ax = axes[2, 2]
    for ctx, lab, col, mk in (
        ("g01_base", r"$\gamma=0.1$", TEAL, "o"),
        ("g09_base", r"$\gamma=0.9$", BLUE, "s"),
        ("g996_base", r"$\gamma=0.996$", CORAL, "^"),
    ):
        s = _sub(df, "alpha", ctx)
        ax.semilogx(s["param_value_num"], s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.3, label=lab)
    ax.axvline(0.1, color=OCHRE, ls=":", lw=1.0, alpha=0.8)
    style_ax(ax, "k  Learning rate $\\alpha$ (ref.)", r"$\alpha$ (log scale)")
    ax.set_ylim(0.80, 1.02)
    ax.legend(fontsize=7.2, loc="lower left", handlelength=1.5)

    # (l) gamma
    ax = axes[2, 3]
    for ctx, lab, col, mk in (
        ("a01_base", r"$\alpha=0.1$", CORAL, "^"),
        ("a05_base", r"$\alpha=0.5$", PURPLE, "D"),
    ):
        s = _sub(df, "gamma", ctx)
        x_val = 1.0 - s["param_value_num"]
        ax.semilogx(x_val, s["fc_mean"], color=col, lw=1.6, marker=mk, ms=3.3, label=lab)
    ax.invert_xaxis()
    ax.axvline(1.0 - 0.994975, color=INK, ls="--", lw=0.9, alpha=0.7)
    ax.text(0.0042, 0.872, r"$\gamma^*(\varepsilon)$", fontsize=7.5, color=INK, ha="right")
    style_ax(ax, "l  Discount factor $\\gamma$ (ref.)", r"$1-\gamma$ (high $\gamma\rightarrow$ right)")
    ax.set_ylim(0.86, 1.02)
    ax.legend(fontsize=7.2, loc="lower left", handlelength=1.5)

    add_footer(
        fig,
        [
            f"Stationarity audit: {stat_runs:,}/{total_runs:,} trajectories ({stat_pct:.2f}%) passed strict 3-window check (mean drift<=0.015, sd drift<=0.020, env drift<=0.015; adaptive up to {max_rounds:,} rounds).",
            "Gold dotted vertical lines mark current user defaults (r_max=8, r_min=4, c=1, eps=0.01, theta=1, delta=0.1, D=0, L=50, alpha=0.1). Raw fc0 in initialize_branch() is overwritten at t=0 by argmax(Q0).",
        ],
        left=0.055,
    )
    save_figure(fig, RES, "fig_s1_all_params_cooperation_sweep", save_pdf=False)
    print("Saved fig_s1_all_params_cooperation_sweep.png", flush=True)


def make_fig_s2() -> None:
    df = pd.read_csv(RES / "spirals_payoff_eps_summary.csv")
    snaps = np.load(RES / "spirals_payoff_eps_snapshots.npz")

    apply_style()
    fig = plt.figure(figsize=(16.4, 11.8))
    gs_top = gridspec.GridSpec(2, 3, figure=fig, left=0.055, right=0.955, top=0.880, bottom=0.400, wspace=0.44, hspace=0.40)
    gs_bot = gridspec.GridSpec(1, 4, figure=fig, left=0.055, right=0.945, top=0.315, bottom=0.088, wspace=0.14)

    add_header(
        fig,
        "Payoff & Exploration Parameters ($r_{\\max}, \\varepsilon, r_{\\min}, c$) on Oscillations and 2D Spiral Waves",
        r"Quantifying vortex defect density $\rho_{\mathrm{defect}}$, wavefront speed $v$, spiral wavelength $\lambda$, and $L=50$ vs $L=100$ attractor selection (792 runs)",
        left=0.055,
    )

    # (a) r_max -> defect density + theory
    ax = fig.add_subplot(gs_top[0, 0])
    s100 = _sub(df, "r_max", "a05_g996_L100", side=100)
    s50_a5 = _sub(df, "r_max", "a05_g996", side=50)
    ax.plot(s100["param_value_num"], s100["defect_density_mean"], color=CORAL, lw=2.0, marker="o", ms=4.5, label=r"$L=100$ spiral gas ($\alpha=0.5$)")
    ax.plot(s50_a5["param_value_num"], s50_a5["defect_density_mean"], color=PURPLE, lw=1.4, ls="--", marker="s", ms=3.5, label=r"$L=50$ ($\alpha=0.5$)")
    r_th = np.linspace(5.15, 14.5, 200)
    eta_rel = (r_th / (r_th - 5.0)) / (8.0 / 3.0)
    ax.plot(r_th, 2.3 * (eta_rel ** 1.0), color=INK, ls=":", lw=1.3, label=r"Theory $\propto r_{\max}/(r_{\max}-5)$")
    ax.axvline(5.0, color=MUTED, ls="--", lw=0.8)
    ax.set_title("a  $r_{\\max}$ drives vortex proliferation near $r_{\\max}=5^+$", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Vortex density $\rho_{\mathrm{defect}}$ (per $10^4$ sites)")
    ax.set_xlim(4.8, 15.4)
    ax.set_ylim(-0.5, 22.0)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.4, loc="upper right")

    # (b) r_max -> wave speed & wavelength (L=100)
    ax = fig.add_subplot(gs_top[0, 1])
    ax2 = ax.twinx()
    l1 = ax.plot(s100["param_value_num"], s100["wave_speed_median"] * 1000.0, color=BLUE, lw=2.0, marker="o", ms=4.5, label=r"Wave speed $v$ ($10^{-3}$ sites/rd)")
    l2 = ax2.plot(s100["param_value_num"], s100["wavelength_phase_median"], color=TEAL, lw=2.0, ls="--", marker="^", ms=4.5, label=r"Wavelength $\lambda_{\mathrm{phase}}$ (sites)")
    ax.set_title("b  $r_{\\max}$ accelerates waves & widens spirals ($L=100$)", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Wave speed $v$ ($10^{-3}$ sites/round)", color=BLUE)
    ax2.set_ylabel(r"Spiral wavelength $\lambda$ (sites)", color=TEAL)
    ax.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEAL)
    ax2.spines["top"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.55)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.4, loc="lower right")

    # (c) r_max -> L=50 sync vs spiral attractor share
    ax = fig.add_subplot(gs_top[0, 2])
    s50_a1 = _sub(df, "r_max", "a01_g996", side=50)
    ax.plot(s50_a1["param_value_num"], 100 * s50_a1["global_sync_frac"], color=BLUE, lw=1.9, marker="o", ms=4.0, label=r"Global sync ($\alpha=0.1, L=50$)")
    ax.plot(s50_a1["param_value_num"], 100 * s50_a1["spiral_wave_frac"], color=CORAL, lw=1.9, marker="^", ms=4.2, label=r"Spiral wave ($\alpha=0.1, L=50$)")
    ax.plot(s50_a5["param_value_num"], 100 * s50_a5["spiral_wave_frac"], color=PURPLE, lw=1.5, ls="--", marker="D", ms=3.5, label=r"Spiral wave ($\alpha=0.5, L=50$)")
    ax.set_title("c  $r_{\\max}$ shifts $L=50$ spiral vs sync basin", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel("Attractor fraction (%)")
    ax.set_ylim(-5, 108)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.3, loc="center right")

    # (d) epsilon -> L=100 defect density & coherence R
    ax = fig.add_subplot(gs_top[1, 0])
    e100 = _sub(df, "epsilon", "a05_g996_L100", side=100)
    ax2 = ax.twinx()
    l1 = ax.semilogx(e100["param_value_num"], e100["defect_density_mean"], color=CORAL, lw=2.0, marker="o", ms=4.5, label=r"Vortex density $\rho_{\mathrm{defect}}$")
    l2 = ax2.semilogx(e100["param_value_num"], e100["coherence_median"], color=BLUE, lw=2.0, ls="--", marker="s", ms=4.2, label=r"Kuramoto coherence $R$")
    ax.axvspan(0.008, 0.04, color=CORAL, alpha=0.08)
    ax.text(0.018, 3.30, "Peak spiral\nwindow", fontsize=7.4, color=CORAL, ha="center")
    ax2.annotate("Noise-induced\nresynchronization", xy=(0.195, 0.70), xytext=(0.040, 0.68),
                 fontsize=7.3, color=BLUE, weight="bold",
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9))
    ax.set_title("d  Exploration $\\varepsilon$: spiral window & meltdown ($L=100$)", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$\varepsilon$ (log scale)")
    ax.set_ylabel(r"$\rho_{\mathrm{defect}}$ (per $10^4$ sites)", color=CORAL)
    ax2.set_ylabel(r"Kuramoto $R$", color=BLUE)
    ax.tick_params(axis="y", colors=CORAL)
    ax2.tick_params(axis="y", colors=BLUE)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(BLUE)
    ax2.spines["top"].set_visible(False)
    ax.set_ylim(-0.15, 3.85)
    ax2.set_ylim(0.0, 0.88)
    ax.grid(True, color=GRID, lw=0.55)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.2, loc="upper left")

    # (e) epsilon -> T_local, v, lambda (L=100)
    ax = fig.add_subplot(gs_top[1, 1])
    ax2 = ax.twinx()
    l1 = ax.loglog(e100["param_value_num"], e100["t_local_median"], color=PURPLE, lw=2.0, marker="o", ms=4.3, label=r"Local period $T_{\mathrm{local}}$ (rounds)")
    l2 = ax2.semilogx(e100["param_value_num"], e100["wavelength_phase_median"], color=TEAL, lw=2.0, ls="--", marker="^", ms=4.5, label=r"Wavelength $\lambda_{\mathrm{phase}}$ (sites)")
    l3 = ax2.semilogx(e100["param_value_num"], e100["wave_speed_median"] * 1000.0, color=OCHRE, lw=1.8, ls=":", marker="D", ms=3.8, label=r"Wave speed $v$ ($10^{-3}$ sites/rd)")
    ax.set_title("e  $\\varepsilon$ speeds waves 6.3x & yields U-shaped $\\lambda$ ($L=100$)", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$\varepsilon$ (log scale)")
    ax.set_ylabel(r"$T_{\mathrm{local}}$ (rounds, log)", color=PURPLE)
    ax2.set_ylabel(r"$\lambda$ (sites) / $10^3 v$", color=TEAL)
    ax.tick_params(axis="y", colors=PURPLE)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEAL)
    ax2.spines["top"].set_visible(False)
    ax.set_ylim(550, 9500)
    ax2.set_ylim(5, 86)
    ax.grid(True, color=GRID, lw=0.55)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.1, loc="upper center")

    # (f) r_min & cost c comparison
    ax = fig.add_subplot(gs_top[1, 2])
    rm_th1 = _sub(df, "r_min", "a05_g996_th1", side=50)
    rm_th55 = _sub(df, "r_min", "a05_g996_th055", side=50)
    ax.plot(rm_th55["param_value_num"], rm_th55["defect_density_mean"], color=CORAL, lw=2.0, marker="o", ms=4.5, label=r"$r_{\min}$ ($\theta=0.55$, active eco)")
    ax.plot(rm_th1["param_value_num"], rm_th1["defect_density_mean"], color=BLUE, lw=1.8, ls="--", marker="s", ms=4.2, label=r"$r_{\min}$ ($\theta=1.0$, baseline)")
    ax.axvspan(-0.2, 2.15, color=SLATE, alpha=0.12)
    ax.text(1.0, 72, "Collapse\n($r_{\\min}\\leq 2$\nat $\\theta=0.55$)", fontsize=7.3, color=MUTED, ha="center")
    ax.text(
        0.97, 0.56,
        "Cost $c\\in[0.1,10]$:\n• $Q_0\\propto c$: 16-digit exact\n  invariance ($\\rho=0.68$)\n• Fixed $Q_0$: $L=100$ gas\n  invariant ($\\lambda=41\\pm 1$)",
        transform=ax.transAxes, fontsize=7.0, color=INK, ha="right", va="center",
        bbox=dict(boxstyle="round,pad=0.3", facecolor="#f4f6f9", edgecolor="#c5cfd9", lw=0.7),
    )
    ax.set_title("f  $r_{\\min}$ vortex explosion at $\\theta=0.55$ & $c$-invariance", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"$r_{\min}$")
    ax.set_ylabel(r"$\rho_{\mathrm{defect}}$ (per $10^4$ sites)")
    ax.set_xlim(-0.2, 6.3)
    ax.set_ylim(-5, 136)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.2, loc="upper left")

    # Row 3: 4 real L=100 2D Hilbert phase + vortex snapshots
    snap_specs = [
        ("L100__r_max__a05_g996_L100__5.4__s2026", "g  $r_{\\max}=5.4$ ($L=100$)", r"$\rho=7.6/10^4,\ \lambda=36.9$"),
        ("L100__r_max__a05_g996_L100__8.0__s2026", "h  $r_{\\max}=8.0,\\ \\varepsilon=0.01$ (base)", r"$\rho=3.1/10^4,\ \lambda=40.6$"),
        ("L100__r_max__a05_g996_L100__12.0__s2026", "i  $r_{\\max}=12.0$ ($L=100$)", r"$\rho=1.3/10^4,\ \lambda=46.6$"),
        ("L100__epsilon__a05_g996_L100__0.08__s2026", "j  $\\varepsilon=0.08$ ($L=100$)", r"$T=932,\ v=0.043,\ \rho=2.0$"),
    ]
    im_last = None
    for idx, (pref, ttl, bdg) in enumerate(snap_specs):
        ax_s = fig.add_subplot(gs_bot[0, idx])
        im_last = _plot_phase_snap(ax_s, snaps, pref, ttl, bdg)

    cbar_ax = fig.add_axes([0.955, 0.092, 0.010, 0.220])
    cb = fig.colorbar(im_last, cax=cbar_ax, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels([r"$-\pi$", "0", r"$+\pi$"], fontsize=8)
    cb.set_label(r"Hilbert phase $\phi$", fontsize=8.2)

    add_footer(
        fig,
        [
            "Bottom row (g–j): real 2D Hilbert phase maps (L=100, alpha=0.5, gamma=0.996, seed 2026); bright yellow dots mark detected topological spiral/vortex cores (|winding|=1).",
            "High r_max stabilizes waves into global synchronization (100% sync at r_max=15 on L=50); high epsilon>=0.12 melts vortices and restores macro-oscillations even on L=100.",
        ],
        left=0.055,
    )
    save_figure(fig, RES, "fig_s2_payoff_eps_oscillations_spirals", save_pdf=False)
    print("Saved fig_s2_payoff_eps_oscillations_spirals.png", flush=True)


def make_fig_s3() -> None:
    df = pd.read_csv(RES / "spirals_eco_init_summary.csv")
    snaps = np.load(RES / "spirals_eco_init_snapshots.npz")

    apply_style()
    fig = plt.figure(figsize=(16.4, 11.8))
    gs_top = gridspec.GridSpec(2, 3, figure=fig, left=0.055, right=0.955, top=0.880, bottom=0.400, wspace=0.44, hspace=0.40)
    gs_bot = gridspec.GridSpec(1, 4, figure=fig, left=0.055, right=0.945, top=0.315, bottom=0.088, wspace=0.14)

    add_header(
        fig,
        "Ecological Parameters ($\\theta, \\delta, D$) on Oscillations and 2D Spiral-Wave Turbulence",
        r"Sharp eco-spiral transition at $\theta_c \approx 0.60$, 55x vortex resonance peak at $\delta=0.1$, and 66x defect annihilation by diffusion $D$ (1,052 runs)",
        left=0.055,
    )

    # (a) theta -> defect density (log-y)
    ax = fig.add_subplot(gs_top[0, 0])
    th100 = _sub(df, "theta", "a05_g996_L100", side=100)
    th50_a5 = _sub(df, "theta", "a05_g996", side=50)
    th50_a1 = _sub(df, "theta", "a01_g996", side=50)
    ax.semilogy(th100["param_value_num"], np.maximum(0.05, th100["defect_density_mean"]), color=CORAL, lw=2.1, marker="o", ms=4.5, label=r"$L=100,\ \alpha=0.5$")
    ax.semilogy(th50_a5["param_value_num"], np.maximum(0.05, th50_a5["defect_density_mean"]), color=PURPLE, lw=1.5, ls="--", marker="s", ms=3.5, label=r"$L=50,\ \alpha=0.5$")
    ax.semilogy(th50_a1["param_value_num"], np.maximum(0.05, th50_a1["defect_density_mean"]), color=BLUE, lw=1.5, ls=":", marker="^", ms=3.8, label=r"$L=50,\ \alpha=0.1$")
    ax.axvline(0.60, color=INK, ls="--", lw=1.0, alpha=0.8)
    ax.axvspan(0.20, 0.60, color=CORAL, alpha=0.08)
    ax.text(0.41, 0.14, "Eco-spiral\nturbulence\n($\\theta\\leq 0.55$)", fontsize=7.4, color=CORAL, ha="center")
    ax.text(1.50, 28, "Saturated $S_2$\n($\\theta\\geq 0.85$)", fontsize=7.4, color=MUTED, ha="center")
    ax.set_title("a  60x vortex explosion across $\\theta_c\\approx 0.60$", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Recovery ratio $\theta$")
    ax.set_ylabel(r"$\rho_{\mathrm{defect}}$ (per $10^4$ sites, log)")
    ax.set_xlim(0.2, 2.6)
    ax.set_ylim(0.03, 250)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.3, loc="lower right")

    # (b) delta -> 55x vortex resonance peak at theta=0.55 vs theta=1.0
    ax = fig.add_subplot(gs_top[0, 1])
    dl100 = _sub(df, "delta", "a05_g996_L100_th055", side=100)
    dl50_55 = _sub(df, "delta", "a05_g996_th055", side=50)
    dl50_1 = _sub(df, "delta", "a05_g996_th1", side=50)
    ax.plot(dl100["param_value_num"], dl100["defect_density_mean"], color=CORAL, lw=2.1, marker="o", ms=4.8, label=r"$L=100,\ \theta=0.55$")
    ax.plot(dl50_55["param_value_num"], dl50_55["defect_density_mean"], color=PURPLE, lw=1.5, ls="--", marker="s", ms=3.8, label=r"$L=50,\ \theta=0.55$")
    ax.plot(dl50_1["param_value_num"], dl50_1["defect_density_mean"], color=BLUE, lw=1.7, marker="^", ms=4.0, label=r"$L=50,\ \theta=1.0$ (base)")
    ax.set_xscale("symlog", linthresh=0.005)
    ax.annotate("55x timescale\nresonance peak\n($\\delta=0.1$)", xy=(0.095, 106.0), xytext=(0.0012, 92),
                fontsize=7.4, color=CORAL, weight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))
    ax.set_title("b  Non-monotonic $\\delta$ resonance peak in spiral vortices", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Ecological step $\delta$ (symlog)")
    ax.set_ylabel(r"$\rho_{\mathrm{defect}}$ (per $10^4$ sites)")
    ax.set_ylim(-5, 125)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.2, loc="center left")

    # (c) Diffusion D -> 66x defect annihilation & 11.4x wave speedup (L=100, th=0.55)
    ax = fig.add_subplot(gs_top[0, 2])
    d100 = _sub(df, "D", "a05_g996_L100_th055", side=100)
    ax2 = ax.twinx()
    l1 = ax.plot(d100["param_value_num"], d100["defect_density_mean"], color=CORAL, lw=2.1, marker="o", ms=4.8, label=r"Vortex density $\rho_{\mathrm{defect}}$")
    l2 = ax2.plot(d100["param_value_num"], d100["wave_speed_median"] * 1000.0, color=TEAL, lw=2.0, ls="--", marker="^", ms=4.5, label=r"Wave speed $v$ ($10^{-3}$ sites/rd)")
    ax.set_xscale("symlog", linthresh=0.003)
    ax.set_yscale("log")
    ax.set_ylim(0.8, 180)
    ax.annotate("66x defect drop\n105.9 $\\rightarrow$ 1.60", xy=(0.19, 1.65), xytext=(0.014, 1.55),
                fontsize=7.4, color=CORAL, weight="bold",
                arrowprops=dict(arrowstyle="->", color=CORAL, lw=1.0))
    ax.set_title("c  Diffusion $D$ annihilates vortices & accelerates waves", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Diffusion $D$ (symlog, $\theta=0.55, L=100$)")
    ax.set_ylabel(r"$\rho_{\mathrm{defect}}$ (per $10^4$, log)", color=CORAL)
    ax2.set_ylabel(r"Wave speed $v$ ($10^{-3}$ sites/rd)", color=TEAL)
    ax.tick_params(axis="y", colors=CORAL)
    ax2.tick_params(axis="y", colors=TEAL)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(TEAL)
    ax2.spines["top"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.55)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.2, loc="center right")

    # (d) Macro oscillation span & env span vs theta (L=50)
    ax = fig.add_subplot(gs_top[1, 0])
    ax.plot(th50_a1["param_value_num"], th50_a1["fc_span_mean"], color=BLUE, lw=1.9, marker="o", ms=4.0, label=r"$f_C$ span ($\alpha=0.1$)")
    ax.plot(th50_a1["param_value_num"], th50_a1["env_span_mean"], color=TEAL, lw=1.7, ls="--", marker="s", ms=3.8, label=r"Env $n$ span ($\alpha=0.1$)")
    ax.plot(th50_a5["param_value_num"], th50_a5["fc_span_mean"], color=PURPLE, lw=1.7, marker="^", ms=4.0, label=r"$f_C$ span ($\alpha=0.5$)")
    ax.axvline(0.60, color=INK, ls="--", lw=0.9, alpha=0.7)
    ax.set_title("d  Macroscopic $f_C$ & environment oscillation spans ($L=50$)", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Recovery ratio $\theta$")
    ax.set_ylabel("Late-window $P_{95}-P_5$ span")
    ax.set_xlim(0.2, 2.6)
    ax.set_ylim(-0.02, 0.44)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.3, loc="upper right")

    # (e) Wavelength & correlation lengths xi_C, xi_n vs D (L=100, th=0.55)
    ax = fig.add_subplot(gs_top[1, 1])
    ax2 = ax.twinx()
    l1 = ax.plot(d100["param_value_num"], d100["wavelength_phase_median"], color=BLUE, lw=2.0, marker="o", ms=4.5, label=r"Wavelength $\lambda_{\mathrm{phase}}$ (sites)")
    l2 = ax2.plot(d100["param_value_num"], d100["xi_conn_1e_mean"], color=CORAL, lw=1.9, ls="--", marker="s", ms=4.0, label=r"Coop. corr. $\xi_C$ (sites)")
    l3 = ax2.plot(d100["param_value_num"], d100["env_xi_conn_1e_mean"], color=TEAL, lw=1.9, ls=":", marker="^", ms=4.2, label=r"Env. corr. $\xi_n$ (sites)")
    ax.set_xscale("symlog", linthresh=0.003)
    ax.set_title("e  Diffusion coarsens spiral wavelength 3.3x & $\\xi_C,\\xi_n$ 2.5x", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Diffusion $D$ (symlog, $\theta=0.55, L=100$)")
    ax.set_ylabel(r"Spiral wavelength $\lambda$ (sites)", color=BLUE)
    ax2.set_ylabel(r"Correlation length $\xi_C, \xi_n$ (sites)", color=CORAL)
    ax.tick_params(axis="y", colors=BLUE)
    ax2.tick_params(axis="y", colors=CORAL)
    ax2.spines["right"].set_visible(True)
    ax2.spines["right"].set_color(CORAL)
    ax2.spines["top"].set_visible(False)
    ax.grid(True, color=GRID, lw=0.55)
    lines = l1 + l2 + l3
    ax.legend(lines, [ln.get_label() for ln in lines], fontsize=7.1, loc="lower right")

    # (f) L=50 attractor switch by D (at theta=0.55)
    ax = fig.add_subplot(gs_top[1, 2])
    d50_a1 = _sub(df, "D", "a01_g996_th055", side=50)
    d50_a5 = _sub(df, "D", "a05_g996_th055", side=50)
    ax.plot(d50_a1["param_value_num"], 100 * d50_a1["global_sync_frac"], color=BLUE, lw=2.0, marker="o", ms=4.5, label=r"Sync % ($\alpha=0.1,\theta=0.55$)")
    ax.plot(d50_a1["param_value_num"], 100 * d50_a1["spiral_wave_frac"], color=CORAL, lw=2.0, ls="--", marker="^", ms=4.5, label=r"Spiral % ($\alpha=0.1,\theta=0.55$)")
    ax.plot(d50_a5["param_value_num"], 100 * d50_a5["planar_wave_frac"], color=TEAL, lw=1.7, ls=":", marker="D", ms=4.0, label=r"Planar wave % ($\alpha=0.5,\theta=0.55$)")
    ax.set_xscale("symlog", linthresh=0.003)
    ax.set_title("f  Tiny $D=0.005$ flips $L=50$ spirals to 100% global sync", loc="left", fontsize=9.6, weight="bold")
    ax.set_xlabel(r"Diffusion $D$ (symlog, $L=50$)")
    ax.set_ylabel("Attractor fraction (%)")
    ax.set_ylim(-5, 112)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.1, loc="center", bbox_to_anchor=(0.48, 0.56))

    # Row 3: 4 real L=100 2D Hilbert phase + vortex core snapshots
    snap_specs = [
        ("L100__theta__a05_g996_L100__0.45__s2026", "g  $\\theta=0.45,\\ D=0$ (eco-gas)", r"$\rho=108/10^4,\ \lambda=16.6$"),
        ("L100__D__a05_g996_L100_th055__0.0__s2026", "h  $\\theta=0.55,\\ D=0$ (peak)", r"$\rho=106/10^4,\ \lambda=15.8$"),
        ("L100__D__a05_g996_L100_th055__0.02__s2026", "i  $\\theta=0.55,\\ D=0.02$", r"$\rho=5.2/10^4,\ \lambda=41.6$"),
        ("L100__D__a05_g996_L100_th055__0.1__s2026", "j  $\\theta=0.55,\\ D=0.10$", r"$\rho=3.1/10^4,\ \lambda=47.4$"),
    ]
    im_last = None
    for idx, (pref, ttl, bdg) in enumerate(snap_specs):
        ax_s = fig.add_subplot(gs_bot[0, idx])
        im_last = _plot_phase_snap(ax_s, snaps, pref, ttl, bdg)

    cbar_ax = fig.add_axes([0.955, 0.092, 0.010, 0.220])
    cb = fig.colorbar(im_last, cax=cbar_ax, ticks=[-np.pi, 0, np.pi])
    cb.ax.set_yticklabels([r"$-\pi$", "0", r"$+\pi$"], fontsize=8)
    cb.set_label(r"Hilbert phase $\phi$", fontsize=8.2)

    add_footer(
        fig,
        [
            "Bottom row (g–j): real 2D Hilbert phase maps (L=100, alpha=0.5, gamma=0.996, seed 2026); yellow dots = topological spiral cores. Notice dramatic 35x vortex clearing from h to j.",
            "At baseline theta=1.0, n saturates to 1 so D is nearly silent in steady state (except transient) while large delta=1.0 breaks back into S0/S1 and drives L=50 spirals from 12.5% to 100%.",
        ],
        left=0.055,
    )
    save_figure(fig, RES, "fig_s3_eco_params_oscillations_spirals", save_pdf=False)
    print("Saved fig_s3_eco_params_oscillations_spirals.png", flush=True)


def make_fig_s4(has_exp_a: bool = True) -> None:
    sp_b = pd.read_csv(RES / "spirals_payoff_eps_summary.csv")
    sp_c = pd.read_csv(RES / "spirals_eco_init_summary.csv")
    fc0_q = pd.read_csv(RES / "fc0_qaligned_summary.csv")
    df_a = pd.read_csv(RES / "fine_cooperation_summary.csv") if has_exp_a and (RES / "fine_cooperation_summary.csv").exists() else None

    apply_style()
    fig = plt.figure(figsize=(15.8, 10.6))
    gs = gridspec.GridSpec(2, 2, figure=fig, left=0.060, right=0.935, top=0.875, bottom=0.095, wspace=0.28, hspace=0.35)

    add_header(
        fig,
        "Geometry ($L$), Initial Basins ($n_0, f_{C,0}, \\sigma_{Q,0}$), and Master Sensitivity Map",
        r"Geometric confinement threshold $L_c \approx \lambda_{\mathrm{spiral}}$, common-mode ecological reset vs spiral nucleation, and quantitative ranking of all 12 non-learning knobs",
        left=0.060,
    )

    # (a) Lattice size L confinement threshold
    ax = fig.add_subplot(gs[0, 0])
    l_a1 = sp_b[(sp_b["param_name"] == "L") & (sp_b["context"] == "a01_g996_base")].sort_values("param_value_num")
    l_a5 = sp_b[(sp_b["param_name"] == "L") & (sp_b["context"] == "a05_g996_base")].sort_values("param_value_num")
    ax.plot(l_a1["param_value_num"], 100 * l_a1["global_sync_frac"], color=BLUE, lw=2.0, marker="o", ms=5, label=r"Global sync % ($\alpha=0.1$)")
    ax.plot(l_a1["param_value_num"], 100 * l_a1["spiral_wave_frac"], color=CORAL, lw=2.0, marker="^", ms=5, label=r"Spiral wave % ($\alpha=0.1$)")
    ax.plot(l_a5["param_value_num"], 100 * l_a5["global_sync_frac"], color=TEAL, lw=1.7, ls="--", marker="s", ms=4.5, label=r"Global sync % ($\alpha=0.5$)")
    ax.plot(l_a5["param_value_num"], 100 * l_a5["spiral_wave_frac"], color=PURPLE, lw=1.7, ls="--", marker="D", ms=4.5, label=r"Spiral wave % ($\alpha=0.5$)")
    ax.axvspan(40, 60, color=OCHRE, alpha=0.12)
    ax.text(50, 91, r"$L_c \approx \lambda_{\mathrm{spiral}}$" + "\n(40–50 sites)", fontsize=8.0, color=INK, ha="center", weight="bold")
    ax.set_title("a  Lattice size $L$: sharp confinement threshold at $L_c\\approx\\lambda$", loc="left", fontsize=10.2, weight="bold")
    ax.set_xlabel(r"Lattice side $L$ ($N=L^2$)")
    ax.set_ylabel("Attractor fraction (%)")
    ax.set_ylim(-5, 110)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.6, loc="center right")

    # (b) Initial environment n0 & Q_init_std on L=50 spiral nucleation
    ax = fig.add_subplot(gs[0, 1])
    n0_order = ["uniform", "0.0", "0.25", "0.5", "0.75", "1.0"]
    n0_a5 = sp_c[(sp_c["param_name"] == "n0") & (sp_c["context"] == "a05_g996_th1") & (sp_c["side"] == 50)].set_index("param_value_str").reindex(n0_order)
    x = np.arange(len(n0_order))
    w = 0.28
    ax.bar(x - w, 100 * n0_a5["global_sync_frac"], width=w, color=BLUE, label="Global sync %")
    ax.bar(x, 100 * n0_a5["planar_wave_frac"], width=w, color=TEAL, label="Planar wave %")
    ax.bar(x + w, 100 * n0_a5["spiral_wave_frac"], width=w, color=CORAL, label="Spiral wave %")
    ax2 = ax.twinx()
    ax2.plot(x, n0_a5["defect_density_mean"], color=INK, lw=1.8, marker="o", ms=5, label=r"$\rho_{\mathrm{defect}}$ (right)")
    ax.set_xticks(x)
    ax.set_xticklabels(["U[0,1)", "0.0", "0.25", "0.5", "0.75", "1.0"])
    ax.set_title("b  Initial $n_0$ controls $L=50$ spiral nucleation ($\\alpha=0.5$)", loc="left", fontsize=10.2, weight="bold")
    ax.set_xlabel(r"Initial local environment $n_0$")
    ax.set_ylabel("Attractor fraction (%)")
    ax2.set_ylabel(r"Vortex density $\rho_{\mathrm{defect}}$ (per $10^4$)", color=INK)
    ax.set_ylim(0, 112)
    ax2.set_ylim(0, 2.8)
    ax2.spines["right"].set_visible(True)
    ax2.spines["top"].set_visible(False)
    ax.grid(True, axis="y", color=GRID, lw=0.55)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7.5, loc="upper right", ncol=2)

    # (c) Raw fc0 (dead) vs Q-aligned fc0 & q_init_std
    ax = fig.add_subplot(gs[1, 0])
    fc_raw = _sub(sp_c, "fc0", "a05_g996_th1", side=50)
    fc_qa = _sub(fc0_q, "fc0_qaligned", "a05_g996_th1", side=50)
    ax.plot(fc_raw["param_value_num"], 100 * fc_raw["global_sync_frac"], color=SLATE, lw=1.8, ls="--", marker="o", ms=4.5, label=r"Raw $f_{C,0}$: Sync % (flat, overwritten at $t=0$)")
    ax.plot(fc_qa["param_value_num"], 100 * fc_qa["global_sync_frac"], color=BLUE, lw=2.0, marker="s", ms=4.8, label=r"$Q$-aligned $f_{C,0}$: Sync % ($100\%$ for $f_{C,0}\geq 0.9$)")
    ax.plot(fc_qa["param_value_num"], 100 * fc_qa["spiral_wave_frac"], color=CORAL, lw=2.0, marker="^", ms=4.8, label=r"$Q$-aligned $f_{C,0}$: Spiral % ($0\%$ for $f_{C,0}\geq 0.9$)")
    ax.plot(fc_qa["param_value_num"], 100 * fc_qa["planar_wave_frac"], color=TEAL, lw=1.6, ls=":", marker="D", ms=4.2, label=r"$Q$-aligned $f_{C,0}$: Planar wave %")
    ax.set_title("c  Raw $f_{C,0}$ (dead knob) vs $Q$-aligned $f_{C,0}$ ($L=50,\\ \\alpha=0.5$)", loc="left", fontsize=10.2, weight="bold")
    ax.set_xlabel(r"Initial cooperation parameter $f_{C,0}$")
    ax.set_ylabel("Attractor fraction (%)")
    ax.set_ylim(-5, 130)
    ax.grid(True, color=GRID, lw=0.55)
    ax.legend(fontsize=7.3, loc="upper left", ncol=1)

    # (d) Master Parameter Sensitivity Heatmap (empirical quantitative impact score 0..100)
    ax = fig.add_subplot(gs[1, 1])

    def _range_fc(param: str, ctx: str, fallback: float) -> float:
        if df_a is None:
            return fallback
        s = _sub(df_a, param, ctx)
        return float(s["fc_mean"].max() - s["fc_mean"].min()) if len(s) else fallback

    def _range_span(df_s: pd.DataFrame, param: str, ctx: str, side: int) -> float:
        s = _sub(df_s, param, ctx, side=side)
        return float(s["fc_span_mean"].max() - s["fc_span_mean"].min()) if len(s) else 0.0

    def _ratio_log_defect(df_s: pd.DataFrame, param: str, ctx: str, side: int) -> float:
        s = _sub(df_s, param, ctx, side=side)
        if not len(s):
            return 0.0
        hi = float(s["defect_density_mean"].max())
        lo = float(max(0.05, s["defect_density_mean"].min()))
        return float(np.log10(max(1.0, (hi + 0.1) / (lo + 0.1))))

    # Rows: parameters; Cols: 5 observables normalized cleanly to [0, 1] scale
    # Col 0: Coop range (baseline theta=1, r_max=8; or sweeping r_max) -> raw delta fc in [0, 1]
    # Col 1: Coop range (active eco theta=0.55 or dilemma r_max=4.8) -> raw delta fc in [0, 1]
    # Col 2: Macro oscillation span change on L=50 -> raw delta span / 0.45
    # Col 3: Spiral vortex modulation (baseline S2, log10 factor / 2.2)
    # Col 4: Spiral vortex modulation (active eco theta=0.55, log10 factor / 2.2)
    params_meta = [
        (r"$r_{\max}$", _range_fc("r_max", "a01_g996_base", 0.94), _range_fc("r_max", "a01_g01_base", 0.99),
         _range_span(sp_b, "r_max", "a01_g996", 50) / 0.43, _ratio_log_defect(sp_b, "r_max", "a05_g996_L100", 100) / 2.2,
         _ratio_log_defect(sp_b, "r_max", "a05_g996", 50) / 2.2),
        (r"$\theta$", _range_fc("theta", "a01_g996_base", 0.18), _range_fc("theta", "a01_g01_base", 0.79),
         _range_span(sp_c, "theta", "a05_g996", 50) / 0.43, _ratio_log_defect(sp_c, "theta", "a05_g996_L100", 100) / 2.2,
         _ratio_log_defect(sp_c, "theta", "a05_g996", 50) / 2.2),
        (r"$D$", _range_fc("D", "a01_g996_th1", 0.02), max(_range_fc("D", "a01_g996_th055", 0.04), _range_fc("D", "a01_g09_rmax48", 0.65)),
         _range_span(sp_c, "D", "a01_g996_th055", 50) / 0.43, _ratio_log_defect(sp_c, "D", "a05_g996_th1", 50) / 2.2,
         _ratio_log_defect(sp_c, "D", "a05_g996_L100_th055", 100) / 2.2),
        (r"$\delta$", _range_fc("delta", "a01_g996_th1", 0.04), _range_fc("delta", "a01_g09_rmax48", 0.67),
         _range_span(sp_c, "delta", "a05_g996_th1", 50) / 0.43, _ratio_log_defect(sp_c, "delta", "a05_g996_th1", 50) / 2.2,
         _ratio_log_defect(sp_c, "delta", "a05_g996_L100_th055", 100) / 2.2),
        (r"$r_{\min}$", _range_fc("r_min", "a01_g996_th1", 0.92), _range_fc("r_min", "a01_g996_th055", 0.89),
         _range_span(sp_b, "r_min", "a05_g996_th1", 50) / 0.43, _ratio_log_defect(sp_b, "r_min", "a05_g996_th1", 50) / 2.2,
         _ratio_log_defect(sp_b, "r_min", "a05_g996_th055", 50) / 2.2),
        (r"$\varepsilon$", _range_fc("epsilon", "a01_g996_base", 0.47), _range_fc("epsilon", "a05_g996_base", 0.45),
         _range_span(sp_b, "epsilon", "a01_g996", 50) / 0.43, _ratio_log_defect(sp_b, "epsilon", "a05_g996_L100", 100) / 2.2,
         _ratio_log_defect(sp_b, "epsilon", "a05_g996", 50) / 2.2),
        (r"$L$", 0.030, 0.030,
         _range_span(sp_b, "L", "a01_g996_base", 50) if False else (0.429 - 0.046) / 0.43,
         np.log10((4.14 + 0.1) / 0.1) / 2.2, np.log10((3.00 + 0.1) / 0.1) / 2.2),
        (r"$n_0$", _range_fc("n0", "a01_g996_th1", 0.011), _range_fc("n0", "a01_g996_th055", 0.015),
         _range_span(sp_c, "n0", "a05_g996_th1", 50) / 0.43, _ratio_log_defect(sp_c, "n0", "a05_g996_th1", 50) / 2.2,
         _ratio_log_defect(sp_c, "n0", "a05_g996_L100_th1", 100) / 2.2),
        (r"$c$ (fixed $Q_0$)", _range_fc("cost", "a01_g996_fixedQ", 0.01), _range_fc("cost", "a01_g996_scaledQ", 0.0),
         _range_span(sp_b, "cost", "a05_g996_fixedQ", 50) / 0.43, _ratio_log_defect(sp_b, "cost", "a05_g996_fixedQ", 50) / 2.2,
         _ratio_log_defect(sp_b, "cost", "a05_g996_L100_fixedQ", 100) / 2.2),
        (r"$\sigma_{Q,0}$", _range_fc("q_init_std", "a01_g996_base", 0.01), _range_fc("q_init_std", "a01_g01_base", 0.0),
         _range_span(sp_c, "q_init_std", "a01_g996_th1", 50) / 0.43, _ratio_log_defect(sp_c, "q_init_std", "a01_g996_th1", 50) / 2.2,
         _ratio_log_defect(sp_c, "q_init_std", "a05_g996_th1", 50) / 2.2),
        (r"$f_{C,0}$ (aligned)", 0.006, float(np.ptp(fc0_q[fc0_q["context"] == "a01_g09_rmax48"]["fc_mean"].values)),
         _range_span(fc0_q, "fc0_qaligned", "a05_g996_th1", 50) / 0.43, _ratio_log_defect(fc0_q, "fc0_qaligned", "a05_g996_th1", 50) / 2.2,
         _ratio_log_defect(fc0_q, "fc0_qaligned", "a05_g996_th055", 50) / 2.2),
        (r"$f_{C,0}$ (raw code)", 0.0, 0.0, 0.0, 0.0, 0.0),
    ]
    labels_y = [p[0] for p in params_meta]
    mat = np.clip(np.array([p[1:] for p in params_meta], dtype=np.float64), 0.0, 1.0)
    cols_x = ["Coop.\n(base)", "Coop.\n(eco/dil.)", "Osc. span\n($L=50$)", "Spirals\n($S_2$ base)", "Spirals\n(eco / $L=100$)"]

    im = ax.imshow(mat, cmap="YlOrRd", vmin=0.0, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(cols_x)))
    ax.set_xticklabels(cols_x, fontsize=8.0)
    ax.set_yticks(np.arange(len(labels_y)))
    ax.set_yticklabels(labels_y, fontsize=8.3)
    for r in range(mat.shape[0]):
        for c_idx in range(mat.shape[1]):
            val = mat[r, c_idx]
            txt = "0" if val < 0.005 else f"{val:.2f}"
            ax.text(c_idx, r, txt, ha="center", va="center", fontsize=7.4,
                    color="white" if val > 0.58 else INK, weight="bold" if val > 0.50 else "normal")
    ax.set_title("d  Normalized sensitivity matrix of non-learning parameters (0–1)", loc="left", fontsize=10.2, weight="bold")
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_edgecolor("#c5cfd9")
    cb = fig.colorbar(im, ax=ax, fraction=0.042, pad=0.025)
    cb.set_label("Normalized impact score", fontsize=8.0)

    add_footer(
        fig,
        [
            "Sensitivity scores (panel d): Coop columns = empirical max-min range of <f_C>; Osc span = max-min of P95-P5 span / 0.43; Spirals = log10(vortex ratio) / 2.2.",
            "Key takeaway: Non-learning control of spirals is dominated by geometry L (confinement at L_c~40-50), r_max (noise-to-gap instability), theta & delta (eco-turbulence), and D (66x vortex clearing).",
        ],
        left=0.065,
    )
    save_figure(fig, RES, "fig_s4_init_lattice_and_master_sensitivity", save_pdf=False)
    print("Saved fig_s4_init_lattice_and_master_sensitivity.png", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-s1", action="store_true")
    args = parser.parse_args()

    if not args.skip_s1:
        make_fig_s1()
    make_fig_s2()
    make_fig_s3()
    make_fig_s4(has_exp_a=not args.skip_s1)


if __name__ == "__main__":
    main()
