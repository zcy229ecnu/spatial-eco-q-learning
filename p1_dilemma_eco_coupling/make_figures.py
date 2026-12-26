"""Generate all 4 publication-grade P1 figures for social dilemma & eco-learning strong coupling."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

from spatial_eco_pgg.plotting import (
    BLUE,
    COOP_CMAP,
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
RES_DIR = HERE / "results"

ENV_CMAP = LinearSegmentedColormap.from_list(
    "pgg_env", ["#8d2f24", "#e3a668", "#f3f1e4", "#66a997", "#15574a"]
)


def make_fig1_dilemma_hysteresis() -> None:
    """Fig P1-1: Strict social dilemma coexistence, hysteresis, gamma-rescue & fluid spatial maps."""
    dh = pd.read_csv(RES_DIR / "dilemma_hysteresis_summary.csv")
    dg = pd.read_csv(RES_DIR / "dilemma_gamma_scan_summary.csv")
    ex = np.load(RES_DIR / "dilemma_coexistence_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.0), facecolor="white")
    add_header(
        fig,
        r"Strict Social Dilemma ($r_{\max} \leq 5$): Dynamic Coexistence, Hysteresis & Intertemporal $\gamma$-Rescue",
        r"One-shot defection is strictly dominant everywhere for $r_{\max} \leq 5.0$ ($\Delta\pi_i \leq 0$), yet fast ecology ($\delta=1$) and patient Q-learning sustain fluid coexistence up to $f_C = 0.86$.",
        left=0.055,
    )

    # Top row panels A & B
    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.058, right=0.925, top=0.872, bottom=0.545, wspace=0.26,
    )
    # Bottom-left panel C
    gs_bl = gridspec.GridSpec(
        1, 1, figure=fig, left=0.058, right=0.455, top=0.432, bottom=0.112,
    )
    # Bottom-right panel D (maps strictly below the D header at y=0.448)
    gs_br = gridspec.GridSpec(
        1, 3, figure=fig, left=0.542, right=0.935, top=0.398, bottom=0.132, wspace=0.14,
    )

    # Panel A: Hysteresis f_C(r_max) across init modes for delta=0.1 vs delta=1.0
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.axvspan(3.95, 5.0, color="#fdf3ec", zorder=0, label=r"Strict dilemma ($r_{\max} \leq 5$)")
    ax_a.axvline(5.0, color=CORAL, ls="--", lw=1.0, alpha=0.85)
    ax_a.grid(True, color=GRID, lw=0.6)

    d1 = dh[dh["delta"] == 1.0]
    d01 = dh[dh["delta"] == 0.1]
    styles = [
        (d1, "random", BLUE, "-", "o", 2.0, r"$\delta=1.0$: random / stripe / high"),
        (d01, "random", CORAL, "-", "s", 1.8, r"$\delta=0.1$: random"),
        (d01, "stripe", OCHRE, "--", "^", 1.6, r"$\delta=0.1$: stripe"),
        (d01, "high", TEAL, ":", "D", 1.6, r"$\delta=0.1$: high"),
        (d1, "low", SLATE, "-.", "v", 1.4, r"low start (absorbing trap, all $\delta$)"),
    ]
    for sub_df, mode, col, ls, mk, lw, lab in styles:
        s = sub_df[(sub_df["init_mode"] == mode) & (sub_df["r_max"] <= 6.0)].sort_values("r_max")
        ax_a.plot(
            s["r_max"], s["cooperation_mean_mean"], color=col, ls=ls, marker=mk,
            ms=4.3, lw=lw, label=lab, zorder=3,
        )
    ax_a.annotate(
        "3-way splitting at\n" + r"$\delta=0.1,\, r_{\max}=5.1$" + "\n(0.37 / 0.64 / 0.88)",
        xy=(5.10, 0.638), xytext=(5.30, 0.56),
        fontsize=7.6, color=INK,
        arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_a.annotate(
        "Onset shifted into\nstrict dilemma\n" + r"($r_{\max} \approx 4.72$)",
        xy=(4.75, 0.56), xytext=(4.04, 0.70),
        fontsize=7.7, color=BLUE, weight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
    )
    ax_a.set_xlim(3.98, 6.05)
    ax_a.set_ylim(-0.04, 1.05)
    ax_a.set_xlabel(r"Healthy synergy upper bound $r_{\max}$ ($r_{\min}=4.0$)")
    ax_a.set_ylabel(r"Late mean cooperation $\langle f_C \rangle$")
    ax_a.set_title(r"A  Bifurcation & Initial-Condition Hysteresis ($\gamma = 0.9$)", loc="left", fontsize=10.2, weight="bold")
    ax_a.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.27), fontsize=7.2,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel B: Fluid vs frozen coexistence at delta=1.0
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.axvspan(3.95, 5.0, color="#fdf3ec", zorder=0)
    ax_b.axvline(5.0, color=CORAL, ls="--", lw=1.0, alpha=0.85)
    ax_b.grid(True, color=GRID, lw=0.6)
    s1 = d1[(d1["init_mode"] == "random") & (d1["r_max"] <= 6.0)].sort_values("r_max")
    ax_b.plot(s1["r_max"], s1["in_coexistence_band_mean"], color=TEAL, lw=2.0, marker="o", ms=4.0, label=r"In coexistence band ($0.1 \leq g_C \leq 0.9$)")
    ax_b.plot(s1["r_max"], s1["greedy_c_mean_mean"], color=BLUE, lw=1.8, ls="--", marker="s", ms=3.8, label=r"Mean greedy-$C$ fraction")
    ax_b.plot(s1["r_max"], s1["fraction_mostly_c_mean"], color=PURPLE, lw=1.8, marker="^", ms=4.2, label=r"Persistent $C$ sites ($\mathrm{occ} \geq 0.9$)")
    ax_b.plot(s1["r_max"], s1["fraction_mostly_d_mean"], color=SLATE, lw=1.5, ls=":", marker="v", ms=3.8, label=r"Persistent $D$ sites ($\mathrm{occ} \leq 0.1$)")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(CORAL)
    ax_b2.plot(s1["r_max"], s1["switch_rate_mean_mean"], color=CORAL, lw=2.0, marker="D", ms=4.0, label="State switch rate (right axis)")
    ax_b2.set_ylabel("State switch rate (per site / round)", color=CORAL)
    ax_b2.tick_params(axis="y", colors=CORAL)
    ax_b2.set_ylim(-0.004, 0.095)
    ax_b.set_xlim(3.98, 6.05)
    ax_b.set_ylim(-0.04, 1.28)
    ax_b.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_b.set_xlabel(r"Healthy synergy upper bound $r_{\max}$ ($\delta=1.0, \gamma=0.9$)")
    ax_b.set_ylabel("Population / window fraction")
    ax_b.set_title(r"B  Dynamic Switching vs Frozen Segregation ($\delta = 1.0$)", loc="left", fontsize=10.2, weight="bold")
    lines1, labs1 = ax_b.get_legend_handles_labels()
    lines2, labs2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(
        lines1 + lines2, labs1 + labs2, loc="upper left", ncol=2, fontsize=6.9,
        columnspacing=0.9, handlelength=1.8, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel C: Intertemporal gamma-rescue inside the strict social dilemma
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.axvspan(4.32, 5.0, color="#fdf3ec", zorder=0)
    ax_c.axvline(5.0, color=CORAL, ls="--", lw=1.0, alpha=0.85)
    ax_c.grid(True, color=GRID, lw=0.6)
    g_colors = {0.0: SLATE, 0.5: OCHRE, 0.9: TEAL, 0.99: BLUE, 0.996: PURPLE}
    g_markers = {0.0: "x", 0.5: "^", 0.9: "s", 0.99: "o", 0.996: "D"}
    for gam in [0.0, 0.5, 0.9, 0.99, 0.996]:
        sub = dg[(dg["init_mode"] == "random") & (np.isclose(dg["gamma"], gam)) & (dg["r_max"] <= 5.25)].sort_values("r_max")
        ax_c.plot(
            sub["r_max"], sub["cooperation_mean"], color=g_colors[gam],
            marker=g_markers[gam], ms=5.0, lw=2.0, label=rf"$\gamma = {gam:g}$",
        )
    ax_c.annotate(
        r"Myopic $\gamma = 0$: total collapse ($f_C = 0.005$)",
        xy=(4.70, 0.012), xytext=(4.38, 0.085),
        fontsize=7.5, color=SLATE,
        arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_c.annotate(
        r"$\gamma = 0.996$ sustains $f_C = 0.72$ at $r_{\max} = 4.4$" + "\n(+ oscillations span ~ 0.12)",
        xy=(4.40, 0.725), xytext=(4.42, 0.925),
        fontsize=7.6, color=PURPLE, weight="bold",
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9),
    )
    ax_c.set_xlim(4.34, 5.26)
    ax_c.set_ylim(-0.04, 1.09)
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax_c.set_xlabel(r"Healthy synergy upper bound $r_{\max}$ ($\delta=1.0$, random start)")
    ax_c.set_ylabel(r"Late mean cooperation $\langle f_C \rangle$")
    ax_c.set_title(r"C  Intertemporal Reciprocity: $\gamma$ Unlocks Dilemma Cooperation", loc="left", fontsize=10.2, weight="bold")
    ax_c.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.47), fontsize=7.5,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel D: 3 spatial maps at strict dilemma r_max=4.8, delta=1.0, gamma=0.9
    labels = list(ex["labels"])
    idx_ex = labels.index("d1_rm480_rand")
    maps = [
        (ex["final_coop_map"][idx_ex], COOP_CMAP, r"50-round coop $c_i$"),
        (ex["final_env_map"][idx_ex], ENV_CMAP, r"Local env $n_i$"),
        (ex["greedy_occ_map"][idx_ex], COOP_CMAP, r"Tail greedy-$C$ occ"),
    ]
    for j, (arr, cmap, title) in enumerate(maps):
        ax_m = fig.add_subplot(gs_br[0, j])
        im = ax_m.imshow(arr, vmin=0.0, vmax=1.0, cmap=cmap, origin="lower", interpolation="nearest")
        ax_m.set_xticks([])
        ax_m.set_yticks([])
        for sp in ax_m.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#b8c2cc")
        ax_m.set_title(title, fontsize=8.8, color=INK, pad=5)
        ax_m.set_xlabel(f"mean={arr.mean():.2f}, sd={arr.std():.2f}", fontsize=7.8, color=MUTED)
        if j == 2:
            cax = fig.add_axes([0.946, 0.165, 0.010, 0.205])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=7.5)
    fig.text(
        0.542, 0.448,
        r"D  Fluid Spatial Coexistence at $r_{\max} = 4.8, \delta = 1.0, \gamma = 0.9$ ($L = 50$)",
        fontsize=10.2, weight="bold", color=INK,
    )

    add_footer(
        fig,
        [
            r"Setup: $L = 50$ ($N = 2{,}500$), $\alpha = 0.1$, $\theta = 1.0$, $r_{\min} = 4.0$, $\epsilon = 0.01$, 720,000 rounds (480,000-round late window), 3 seeds per cell.",
            r"Key takeaway: Fast ecology ($\delta=1$) + discounting ($\gamma \geq 0.9$) make preserving $S_2$ Bellman-optimal despite one-shot defection dominance; sites switch fluidly (occ sd = 0.09).",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p1_1_dilemma_hysteresis_coexistence")


def make_fig2_active_eco_theta() -> None:
    """Fig P1-2: Low-theta active ecological state switching, period shift & spatial fragmentation."""
    dt = pd.read_csv(RES_DIR / "theta_coupling_summary.csv")
    ex = np.load(RES_DIR / "theta_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.0), facecolor="white")
    add_header(
        fig,
        r"Active Ecological Switching (Low $\theta$): $S_2 \leftrightarrow S_1 \leftrightarrow S_0$ Transitions, Period Shift & Degradation",
        r"Lowering $\theta$ raises the recovery threshold $x_c = 1/(1+\theta)$ from 0.50 to 0.80, letting learning troughs cross discrete Q-state boundaries ($2/3$ and $1/3$) and reshape dynamics.",
        left=0.055,
    )

    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.058, right=0.922, top=0.872, bottom=0.545, wspace=0.27,
    )
    gs_bl = gridspec.GridSpec(
        1, 1, figure=fig, left=0.058, right=0.455, top=0.432, bottom=0.112,
    )
    gs_br = gridspec.GridSpec(
        2, 3, figure=fig, left=0.542, right=0.935, top=0.398, bottom=0.118,
        hspace=0.35, wspace=0.15, height_ratios=[1.05, 1.0],
    )

    # Panel A: Mean environment vs x_c across presets (delta=0.1, init=high & random)
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)
    ax_a.axhline(2.0 / 3.0, color=MUTED, ls=":", lw=0.9, alpha=0.8)
    ax_a.axhline(1.0 / 3.0, color=MUTED, ls=":", lw=0.9, alpha=0.8)
    ax_a.text(0.505, 0.68, r"$S_2 / S_1$ ($2/3$)", fontsize=7.5, color=MUTED)
    ax_a.text(0.505, 0.35, r"$S_1 / S_0$ ($1/3$)", fontsize=7.5, color=MUTED)

    preset_meta = [
        ("steady_a01_g01", r"steady ($\alpha=0.1, \gamma=0.1$)", SLATE, "--", "s"),
        ("low_g_a01_g09", r"low-$\gamma$ ($\alpha=0.1, \gamma=0.9$)", TEAL, "-", "^"),
        ("mid_g_a01_g99", r"mid-$\gamma$ ($\alpha=0.1, \gamma=0.99$)", BLUE, "-", "o"),
        ("high_g_a01_g996", r"high-$\gamma$ ($\alpha=0.1, \gamma=0.996$)", CORAL, "-", "D"),
        ("fast_a05_g996", r"fast-$\alpha$ ($\alpha=0.5, \gamma=0.996$)", PURPLE, "-", "v"),
    ]
    sub_h = dt[(dt["delta"] == 0.1) & (dt["init_mode"] == "high") & (~dt["is_fixed_env"])]
    for pname, lab, col, ls, mk in preset_meta:
        s = sub_h[sub_h["preset"] == pname].sort_values("x_c")
        ax_a.plot(s["x_c"], s["environment_mean"], color=col, ls=ls, marker=mk, ms=4.5, lw=1.9, label=lab)
    s_rand = dt[(dt["delta"] == 0.1) & (dt["init_mode"] == "random") & (dt["preset"] == "steady_a01_g01")].sort_values("x_c")
    ax_a.plot(s_rand["x_c"], s_rand["environment_mean"], color=SLATE, ls=":", marker="x", ms=5.5, lw=1.3, label="steady (random-start crash)")
    ax_a.set_xlim(0.49, 0.815)
    ax_a.set_ylim(-0.04, 1.05)
    ax_a.set_xlabel(r"Ecological recovery threshold $x_c = 1/(1+\theta)$")
    ax_a.set_ylabel(r"Late mean environment $\langle n \rangle$")
    ax_a.set_title(r"A  Learning Oscillations Trigger Ecological Drawdown ($\delta = 0.1$)", loc="left", fontsize=10.1, weight="bold")
    ax_a.legend(
        loc="lower left", fontsize=7.2,
        frameon=True, facecolor="white", framealpha=0.90, edgecolor="#d5dce3",
    )

    # Panel B: Stacked Q-state occupancies + switch rate for high_g_a01_g996 (delta=0.1, init=high)
    ax_b = fig.add_subplot(gs_top[0, 1])
    s_hi = sub_h[sub_h["preset"] == "high_g_a01_g996"].sort_values("theta")
    th = s_hi["theta"].to_numpy()
    p0 = s_hi["p_s0_mean"].to_numpy()
    p1 = s_hi["p_s1_mean"].to_numpy()
    ax_b.fill_between(th, 0.0, p0, color="#c95b45", alpha=0.80, label=r"Crisis $S_0$ ($n < 1/3$)")
    ax_b.fill_between(th, p0, p0 + p1, color="#e0ad58", alpha=0.85, label=r"Intermediate $S_1$ ($1/3 \leq n < 2/3$)")
    ax_b.fill_between(th, p0 + p1, 1.0, color="#3b829d", alpha=0.72, label=r"Healthy $S_2$ ($n \geq 2/3$)")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.plot(th, s_hi["switch_rate_mean"], color="white", lw=3.2)
    ax_b2.plot(th, s_hi["switch_rate_mean"], color=INK, lw=1.9, marker="o", ms=4.5, label="State switch rate (right)")
    ax_b2.plot(th, s_hi["env_span"] * 0.05, color=INK, lw=1.5, ls="--", marker="s", ms=3.8, label=r"$0.05 \times \mathrm{env\_span}$ (peak 0.32 at $\theta=0.55$)")
    ax_b2.set_ylabel("Switch rate / scaled env span", color=INK)
    ax_b2.set_ylim(0.0, 0.022)
    ax_b.set_xlim(1.02, 0.23)
    ax_b.set_ylim(0.0, 1.0)
    ax_b.set_xlabel(r"Recovery rate $\theta$ (decreasing $\theta \Rightarrow$ higher stress $x_c$)")
    ax_b.set_ylabel("Discrete Q-state occupancy")
    ax_b.set_title(r"B  Q-State Partition & Switching Peak ($\alpha=0.1, \gamma=0.996, \delta=0.1$)", loc="left", fontsize=10.1, weight="bold")
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(
        h1 + h2, l1 + l2, loc="upper left", fontsize=7.0,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel C: Period shift T(theta) & delta=0.5 rescue
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, color=GRID, lw=0.6)
    for pname, lab, col, mk in [
        ("low_g_a01_g09", r"$\gamma=0.9,\; \delta=0.1$", TEAL, "^"),
        ("mid_g_a01_g99", r"$\gamma=0.99,\; \delta=0.1$", BLUE, "o"),
        ("high_g_a01_g996", r"$\gamma=0.996,\; \delta=0.1$", CORAL, "D"),
    ]:
        s = sub_h[(sub_h["preset"] == pname) & (sub_h["theta"] >= 0.35)].sort_values("theta")
        ax_c.plot(s["theta"], s["spectral_period_rounds"] / 1000.0, color=col, marker=mk, ms=5.0, lw=2.0, label=lab)
    sub_d05 = dt[(dt["delta"] == 0.5) & (dt["init_mode"] == "high") & (dt["preset"] == "high_g_a01_g996") & (dt["theta"] >= 0.35)].sort_values("theta")
    ax_c.plot(sub_d05["theta"], sub_d05["spectral_period_rounds"] / 1000.0, color=CORAL, ls="--", marker="D", ms=4.2, lw=1.6, alpha=0.85, label=r"$\gamma=0.996,\; \delta=0.5$")
    ax_c.set_yscale("log")
    ax_c.set_xlim(1.03, 0.32)
    ax_c.set_ylim(3.0, 75.0)
    ax_c.set_xlabel(r"Recovery rate $\theta$ (decreasing $\theta \Rightarrow$ stronger eco-coupling)")
    ax_c.set_ylabel("Dominant period $T$ (thousands of rounds)")
    ax_c.set_title("C  Eco-Learning Frequency Shift & Speedup vs Slow Drift", loc="left", fontsize=10.1, weight="bold")
    ax_c.annotate(
        r"$\gamma=0.9$ speeds up $5\times$" + "\n(27.3k -> 4.6k rounds)",
        xy=(0.35, 4.56), xytext=(0.68, 5.4),
        fontsize=7.5, color=TEAL, weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
    )
    ax_c.annotate(
        r"$\gamma=0.996$ speeds up" + "\n(20k -> 15.3k) then\nfragments (>40k)",
        xy=(0.55, 15.3), xytext=(0.99, 41.0),
        fontsize=7.4, color=CORAL,
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_c.legend(
        loc="lower left", fontsize=7.4,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel D: Coupled trajectories + trough 2D env snapshots at theta = 1.0, 0.55, 0.35
    labels = list(ex["labels"])
    block = int(ex["block"])
    cases = [
        ("g996_th100", r"$\theta=1.00$ (frozen $n=1$)"),
        ("g996_th055", r"$\theta=0.55$ (active cycles)"),
        ("g996_th035", r"$\theta=0.35$ ($S_0$ fragments)"),
    ]
    for j, (key, ttl) in enumerate(cases):
        idx = labels.index(key)
        tr = ex["traces"][idx][-2000:]
        t_k = np.arange(len(tr)) * block / 1000.0
        ax_t = fig.add_subplot(gs_br[0, j])
        ax_t.plot(t_k, tr[:, 0], color=BLUE, lw=1.0, label=r"$f_C$")
        ax_t.plot(t_k, tr[:, 1], color=TEAL, lw=1.1, label=r"$n$")
        ax_t.axhline(2.0 / 3.0, color=MUTED, ls=":", lw=0.6)
        ax_t.set_ylim(0.35, 1.04)
        ax_t.set_xlim(0, 100)
        ax_t.set_title(ttl, fontsize=8.3, weight="bold", color=INK, pad=4)
        if j == 0:
            ax_t.set_ylabel(r"$f_C,\; n$", fontsize=8.2)
            ax_t.legend(loc="lower left", fontsize=6.9, ncol=2)
        else:
            ax_t.set_yticklabels([])
        ax_t.set_xlabel("t (k rounds)", fontsize=7.4)
        ax_t.tick_params(labelsize=7.2)

        ax_im = fig.add_subplot(gs_br[1, j])
        im = ax_im.imshow(ex["trough_env_map"][idx], vmin=0.0, vmax=1.0, cmap=ENV_CMAP, origin="lower", interpolation="nearest")
        ax_im.set_xticks([])
        ax_im.set_yticks([])
        for sp in ax_im.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#b8c2cc")
        ax_im.set_xlabel(f"trough n={ex['trough_env_map'][idx].mean():.2f}", fontsize=7.5, color=MUTED)
        if j == 2:
            cax = fig.add_axes([0.946, 0.120, 0.009, 0.118])
            cb = fig.colorbar(im, cax=cax)
            cb.ax.tick_params(labelsize=7.1)
    fig.text(
        0.542, 0.448,
        r"D  Coupled Trajectories $(f_C, n)$ & Trough Environment Maps ($\gamma = 0.996$)",
        fontsize=10.1, weight="bold", color=INK,
    )

    add_footer(
        fig,
        [
            r"Setup: $L = 50$, $r_{\min} = 4.0$, $r_{\max} = 8.0$, $\epsilon = 0.01$, 720,000 rounds, 4 seeds per cell. Lowering $\theta$ raises $x_c = 1/(1+\theta)$ from 0.50 to 0.80.",
            r"Key takeaway: Steady $\gamma=0.1$ stays frozen at $n=1$ (high start), while learning oscillations actively drive $S_2 \leftrightarrow S_1 \leftrightarrow S_0$ switching below $\theta \approx 0.85$ (peak $\mathrm{env\_span} = 0.32$–$0.38$ near $\theta=0.55$).",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p1_2_active_eco_theta_switching")


def make_fig3_spatial_diffusion() -> None:
    """Fig P1-3: Spatial environmental diffusion D > 0 across regimes, L=100 validation & theta_c(D)."""
    ds = pd.read_csv(RES_DIR / "diffusion_scan_summary.csv")
    dc = pd.read_csv(RES_DIR / "diffusion_collapse_threshold.csv")
    dl = pd.read_csv(RES_DIR / "diffusion_L100_summary.csv")
    ex = np.load(RES_DIR / "diffusion_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.0), facecolor="white")
    add_header(
        fig,
        r"Spatial Environmental Diffusion ($D > 0$): Pattern Coarsening, Dilemma Rescue & Non-Monotonic Tipping",
        r"Laplacian diffusion $D\nabla^2 n$ grows $\xi_n$ by $6$–$9\times$, suppresses topological defects, boosts strict-dilemma cooperation by +21 pp, and creates a rescue-vs-sync trade-off.",
        left=0.055,
    )

    gs_top = gridspec.GridSpec(
        1, 2, figure=fig, left=0.058, right=0.955, top=0.872, bottom=0.545, wspace=0.25,
    )
    gs_bl = gridspec.GridSpec(
        1, 1, figure=fig, left=0.058, right=0.455, top=0.432, bottom=0.112,
    )
    gs_br = gridspec.GridSpec(
        2, 3, figure=fig, left=0.542, right=0.935, top=0.402, bottom=0.118,
        wspace=0.13, hspace=0.28,
    )

    def x_pos(arr: np.ndarray) -> np.ndarray:
        return np.where(arr == 0.0, 0.002, arr)

    # Panel A: Environment correlation length xi_n(D) at L=50 & L=100
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)
    reg_styles = [
        ("active_osc_a01", r"active osc ($\alpha=0.1, \theta=0.55$)", BLUE, "o"),
        ("active_osc_a05", r"fast wave ($\alpha=0.5, \theta=0.65$)", PURPLE, "s"),
        ("dilemma_coex", r"dilemma ($r_{\max}=4.8, \delta=1$)", TEAL, "^"),
        ("weitz_osc", r"spatial Weitz ($r_{\min}=2$)", CORAL, "D"),
    ]
    for rname, lab, col, mk in reg_styles:
        s = ds[ds["regime_name"] == rname].sort_values("diffusion")
        ax_a.plot(x_pos(s["diffusion"].to_numpy()), s["env_xi_conn_1e_mean"], color=col, marker=mk, ms=4.8, lw=2.0, label=lab)
    # Overlay L=100 validation points as open markers
    for rname, col, mk, lab in [
        ("active_osc_a01", BLUE, "o", r"active osc ($L=100$ check)"),
        ("active_osc_a05", PURPLE, "s", r"fast wave ($L=100$ check)"),
        ("weitz_osc", CORAL, "D", None),
    ]:
        sl = dl[dl["regime_name"] == rname].sort_values("diffusion")
        if len(sl):
            ax_a.plot(
                x_pos(sl["diffusion"].to_numpy()), sl["env_xi_conn_1e"], color=col,
                marker=mk, ms=7.2, mfc="white", mew=1.6, ls="none", label=lab,
            )
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax_a.set_xticklabels(["0", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    ax_a.set_xlabel(r"Environmental diffusion coefficient $D$")
    ax_a.set_ylabel(r"Connected env correlation length $\xi_{n,\mathrm{conn}}$ (sites)")
    ax_a.set_title(r"A  Spatial Pattern Scale $\xi_n(D)$ ($L=50$ solid, $L=100$ open)", loc="left", fontsize=10.1, weight="bold")
    ax_a.legend(
        loc="upper left", fontsize=7.1,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel B: Regime-specific macroscopic responses to D
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.grid(True, color=GRID, lw=0.6)
    s_dil = ds[ds["regime_name"] == "dilemma_coex"].sort_values("diffusion")
    s_a01 = ds[ds["regime_name"] == "active_osc_a01"].sort_values("diffusion")
    s_wtz = ds[ds["regime_name"] == "weitz_osc"].sort_values("diffusion")

    ax_b.plot(x_pos(s_dil["diffusion"].to_numpy()), s_dil["cooperation_mean_mean"], color=TEAL, marker="^", ms=5.0, lw=2.1, label=r"Dilemma $\langle f_C \rangle$ ($0.67 \to 0.88$)")
    ax_b.plot(x_pos(s_dil["diffusion"].to_numpy()), s_dil["environment_mean_mean"], color=TEAL, ls="--", marker="^", ms=4.0, lw=1.5, label=r"Dilemma $\langle n \rangle$ ($0.75 \to 0.99$)")
    ax_b.plot(x_pos(s_a01["diffusion"].to_numpy()), s_a01["coherence_median_mean"], color=BLUE, marker="o", ms=5.0, lw=2.0, label=r"Active osc coherence $R$ ($0.61 \to 0.98$)")
    ax_b.plot(x_pos(s_wtz["diffusion"].to_numpy()), s_wtz["cooperation_mean_mean"], color=CORAL, marker="D", ms=4.6, lw=2.0, label=r"Spatial Weitz $\langle f_C \rangle$ ($\to 0.500 = x_c$)")
    ax_b.plot(x_pos(s_wtz["diffusion"].to_numpy()), s_wtz["env_sigma_local_mean"], color=CORAL, ls=":", marker="D", ms=4.0, lw=1.6, label=r"Spatial Weitz local $\sigma_n$ ($0.29 \to 0.04$)")
    ax_b.axhline(0.5, color=CORAL, ls="-.", lw=0.7, alpha=0.5)
    ax_b.set_xscale("log")
    ax_b.set_xticks([0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2])
    ax_b.set_xticklabels(["0", "0.005", "0.01", "0.02", "0.05", "0.1", "0.2"])
    ax_b.set_ylim(-0.02, 1.06)
    ax_b.set_xlabel(r"Environmental diffusion coefficient $D$")
    ax_b.set_ylabel("Macroscopic order / fluctuation metric")
    ax_b.set_title("B  Dilemma Cooperation Boost, Coherence Jump & Weitz Smoothing", loc="left", fontsize=10.1, weight="bold")
    ax_b.legend(
        loc="center right", bbox_to_anchor=(0.99, 0.30), fontsize=7.1,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel C: Non-monotonic ecological tipping shift theta_c(D)
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, color=GRID, lw=0.6)
    d_cols = {0.0: CORAL, 0.02: TEAL, 0.1: BLUE, 0.2: PURPLE}
    d_mks = {0.0: "o", 0.02: "s", 0.1: "^", 0.2: "D"}
    for dv in [0.0, 0.02, 0.1, 0.2]:
        s = dc[np.isclose(dc["diffusion"], dv)].sort_values("theta")
        ax_c.plot(
            s["theta"], s["p_s0_mean"], color=d_cols[dv], marker=d_mks[dv],
            ms=5.0, lw=2.0, label=rf"$D = {dv:g}$",
        )
    ax_c.annotate(
        r"Optimal rescue at $D=0.02$:" + "\n" + r"$p(S_0)$ drops $35\times$–$100\times$" + "\nacross " + r"$\theta \in [0.40, 0.60]$",
        xy=(0.40, 0.012), xytext=(0.66, 0.16),
        fontsize=7.5, color=TEAL, weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_c.annotate(
        r"Strong $D=0.20$ syncs" + "\nglobal troughs, lifting\n" + r"$p(S_0)$ back to $0.21$",
        xy=(0.305, 0.210), xytext=(0.54, 0.295),
        fontsize=7.4, color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9),
    )
    ax_c.set_xlim(0.77, 0.28)
    ax_c.set_ylim(-0.018, 0.40)
    ax_c.set_xlabel(r"Recovery rate $\theta$ (decreasing $\theta \Rightarrow$ stronger ecological stress)")
    ax_c.set_ylabel(r"Crisis state occupancy $p(S_0)$")
    ax_c.set_title(r"C  Non-Monotonic Rescue vs Global-Sync Trade-Off in $p(S_0)$", loc="left", fontsize=10.1, weight="bold")
    ax_c.legend(
        loc="upper left", fontsize=7.6,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel D: 2x3 2D environment snapshots across D = 0, 0.02, 0.2 for active_osc_a01 and dilemma_coex
    row_cfgs = [
        ("active_osc_a01", r"Active ($\theta=0.55$)"),
        ("dilemma_coex", r"Dilemma ($r_{\max}=4.8$)"),
    ]
    d_tags = [("0p0", r"$D = 0$"), ("0p02", r"$D = 0.02$"), ("0p2", r"$D = 0.20$")]
    for r_i, (rname, rlabel) in enumerate(row_cfgs):
        for c_i, (dtag, dlabel) in enumerate(d_tags):
            ax_im = fig.add_subplot(gs_br[r_i, c_i])
            arr = ex[f"{rname}_D{dtag}_env"]
            im = ax_im.imshow(arr, vmin=0.0, vmax=1.0, cmap=ENV_CMAP, origin="lower", interpolation="nearest")
            ax_im.set_xticks([])
            ax_im.set_yticks([])
            for sp in ax_im.spines.values():
                sp.set_visible(True)
                sp.set_edgecolor("#b8c2cc")
            if r_i == 0:
                ax_im.set_title(dlabel, fontsize=8.8, weight="bold", color=INK, pad=4)
            if c_i == 0:
                ax_im.set_ylabel(rlabel, fontsize=7.9, color=INK)
            ax_im.set_xlabel(f"n={arr.mean():.2f}, sd={arr.std():.2f}", fontsize=7.2, color=MUTED)
            if r_i == 1 and c_i == 2:
                cax = fig.add_axes([0.946, 0.130, 0.009, 0.258])
                cb = fig.colorbar(im, cax=cax)
                cb.ax.tick_params(labelsize=7.2)
    fig.text(
        0.542, 0.448,
        r"D  2D Environment Maps $n_i$ Across Diffusion $D = 0 \to 0.20$ ($L = 50$)",
        fontsize=10.1, weight="bold", color=INK,
    )

    add_footer(
        fig,
        [
            r"Setup: $L = 50$ (5 seeds, 720,000 rounds) and $L = 100$ validation (3 seeds, 450,000 rounds); explicit 2D 4-neighbor Laplacian satisfies $4D \leq 0.8 < 1$.",
            r"Key takeaway: Small diffusion ($D \approx 0.02$) eliminates isolated $S_0$ pinning via resource flux; large $D$ coarsens env scales ($\xi_n \sim 9$–$10$ sites at $L=100$) and synchronizes active waves ($R \to 0.98$).",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p1_3_spatial_diffusion_effects")


def make_fig4_weitz_vs_learning() -> None:
    """Fig P1-4: Dual-mechanism discriminator — Weitz reverse feedback vs pure Q-learning oscillations."""
    dw = pd.read_csv(RES_DIR / "weitz_comparison_summary.csv")
    dg = pd.read_csv(RES_DIR / "weitz_global_pool_summary.csv")
    ex_s = np.load(RES_DIR / "weitz_exemplars.npz", allow_pickle=True)
    ex_g = np.load(RES_DIR / "weitz_global_pool_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.1), facecolor="white")
    add_header(
        fig,
        "Dual-Mechanism Discriminator: Pure Q-Learning Oscillations vs Weitz Reverse-Feedback Cycles",
        r"Counterfactual full-action updates annihilate positive-feedback learning oscillations (and active low-$\theta$ coupling) yet preserve or amplify Weitz eco-cycles at all $\gamma \geq 0$.",
        left=0.055,
    )

    gs_tl = gridspec.GridSpec(1, 1, figure=fig, left=0.058, right=0.455, top=0.870, bottom=0.545)
    gs_tr = gridspec.GridSpec(3, 1, figure=fig, left=0.542, right=0.962, top=0.842, bottom=0.542, hspace=0.55)
    gs_bl = gridspec.GridSpec(1, 1, figure=fig, left=0.058, right=0.455, top=0.432, bottom=0.112)
    gs_br = gridspec.GridSpec(2, 2, figure=fig, left=0.542, right=0.935, top=0.398, bottom=0.105, hspace=0.24, wspace=0.16, height_ratios=[1.05, 1.05])

    # Panel A: Causal ablation discriminator across gamma (std vs counterfactual)
    ax_a = fig.add_subplot(gs_tl[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)
    gam_vals = [0.0, 0.1, 0.5, 0.9, 0.99, 0.996]
    x_idx = np.arange(len(gam_vals))

    def _pull_series(df, mask, col):
        s = df[mask].set_index("gamma")
        return [float(s.loc[g, col]) if g in s.index else np.nan for g in gam_vals]

    y_pq_std = _pull_series(dw, (dw["mechanism"] == "pure_learning_fixed_env") & (dw["update"] == "standard") & (np.isclose(dw["alpha"], 0.1)), "cooperation_span")
    y_pq_cf = _pull_series(dw, (dw["mechanism"] == "pure_learning_fixed_env") & (dw["update"] == "counterfactual") & (np.isclose(dw["alpha"], 0.1)), "cooperation_span")
    y_pos_std = _pull_series(dw, (dw["mechanism"] == "pos_active_low_theta") & (dw["update"] == "standard") & (np.isclose(dw["alpha"], 0.1)), "env_span")
    y_pos_cf = _pull_series(dw, (dw["mechanism"] == "pos_active_low_theta") & (dw["update"] == "counterfactual") & (np.isclose(dw["alpha"], 0.1)), "env_span")
    y_gp_std = _pull_series(dg, (dg["update"] == "standard") & (np.isclose(dg["delta"], 0.01)), "env_span")
    y_gp_cf_fc = _pull_series(dg, (dg["update"] == "counterfactual") & (np.isclose(dg["delta"], 0.10)), "cooperation_span")
    y_gp_cf_n = _pull_series(dg, (dg["update"] == "counterfactual") & (np.isclose(dg["delta"], 0.10)), "env_span")

    ax_a.plot(x_idx, y_pq_std, color=BLUE, marker="o", ms=5.0, lw=2.1, label=r"Positive fixed-env $f_C$ span (std Q)")
    ax_a.plot(x_idx, y_pq_cf, color=BLUE, ls="--", marker="x", ms=5.5, lw=1.6, label=r"Positive fixed-env $f_C$ span (cf $\to 0$)")
    ax_a.plot(x_idx, y_pos_std, color=TEAL, marker="^", ms=4.8, lw=2.0, label=r"Positive low-$\theta$ env span (std Q)")
    ax_a.plot(x_idx, y_pos_cf, color=TEAL, ls=":", marker="x", ms=5.0, lw=1.4, label=r"Positive low-$\theta$ env span (cf $\to 0$)")
    ax_a.plot(x_idx, y_gp_std, color=CORAL, marker="s", ms=4.8, lw=2.1, label=r"Global Weitz env span (std Q, $\delta=0.01$)")
    ax_a.plot(x_idx, y_gp_cf_fc, color=PURPLE, marker="D", ms=4.6, lw=2.1, label=r"Global Weitz $f_C$ span (cf Q, $\delta=0.10 \to 0.99$)")
    ax_a.plot(x_idx, y_gp_cf_n, color=OCHRE, ls="-.", marker="v", ms=4.5, lw=1.8, label=r"Global Weitz env span (cf Q, $\delta=0.10 \to 0.36$)")

    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([f"{g:g}" for g in gam_vals])
    ax_a.set_ylim(-0.04, 1.09)
    ax_a.set_xlabel(r"Discount factor $\gamma$ ($\alpha = 0.1$)")
    ax_a.set_ylabel("Late oscillation span (p95 - p05)")
    ax_a.set_title(r"A  Causal Ablation Matrix: Opposite $\gamma$ & Counterfactual Signatures", loc="left", fontsize=10.1, weight="bold")
    ax_a.legend(
        loc="center left", bbox_to_anchor=(0.01, 0.63), fontsize=6.9,
        frameon=True, facecolor="white", framealpha=0.93, edgecolor="#d5dce3",
    )

    # Panel B: Canonical time series
    labels_s = list(ex_s["labels"])
    block_s = int(ex_s["block"])
    fig.text(0.542, 0.880, "B  Time-Series Signatures Across the Three Oscillatory Regimes", fontsize=10.1, weight="bold", color=INK)

    ax_b1 = fig.add_subplot(gs_tr[0, 0])
    tr_pq = ex_s["traces"][labels_s.index("pure_q_g996")][-1600:]
    t_pq = np.arange(len(tr_pq)) * block_s / 1000.0
    ax_b1.plot(t_pq, tr_pq[:, 0], color=BLUE, lw=1.3, label=r"$f_C$")
    ax_b1.plot(t_pq, tr_pq[:, 1], color=TEAL, lw=1.3, ls="--", label=r"$n \equiv 1.000$")
    ax_b1.set_ylim(0.42, 1.08)
    ax_b1.set_xlim(0, 80)
    ax_b1.set_title(r"Pure Q-learning (pos, $\delta=0, \gamma=0.996$): frozen $n=1, T=20$k", loc="left", fontsize=8.3, weight="bold", color=BLUE, pad=3)
    ax_b1.legend(loc="lower left", fontsize=6.9, ncol=2)
    ax_b1.tick_params(labelsize=7.3)

    ax_b2 = fig.add_subplot(gs_tr[1, 0])
    tr_pa = ex_s["traces"][labels_s.index("pos_lowth_g996")][-1600:]
    ax_b2.plot(t_pq, tr_pa[:, 0], color=BLUE, lw=1.3, label=r"$f_C$")
    ax_b2.plot(t_pq, tr_pa[:, 1], color=TEAL, lw=1.3, label=r"$n$ (in-phase, $r=+0.98$)")
    ax_b2.set_ylim(0.42, 1.08)
    ax_b2.set_xlim(0, 80)
    ax_b2.set_title(r"Positive active eco-coupling ($\theta=0.55, \delta=0.1, \gamma=0.996$): in-phase drops", loc="left", fontsize=8.3, weight="bold", color=TEAL, pad=3)
    ax_b2.legend(loc="lower right", fontsize=6.9, ncol=2)
    ax_b2.tick_params(labelsize=7.3)

    ax_b3 = fig.add_subplot(gs_tr[2, 0])
    tr_gp_cf = ex_g["gp_g00_d01_counterfactual"][-120:]
    t_gp = np.arange(len(tr_gp_cf))
    ax_b3.plot(t_gp, tr_gp_cf[:, 0], color=PURPLE, lw=1.3, label=r"$f_C$ (cf, $\gamma=0$)")
    ax_b3.plot(t_gp, tr_gp_cf[:, 1], color=CORAL, lw=1.5, label=r"$n$ ($S_0 \leftrightarrow S_1 \leftrightarrow S_2$)")
    ax_b3.axhline(2.0 / 3.0, color=MUTED, ls=":", lw=0.6)
    ax_b3.axhline(1.0 / 3.0, color=MUTED, ls=":", lw=0.6)
    ax_b3.set_ylim(-0.06, 1.30)
    ax_b3.set_yticks([0.0, 0.5, 1.0])
    ax_b3.set_xlim(0, 120)
    ax_b3.set_xlabel("Rounds (top/mid: thousands; bottom: single rounds)", fontsize=7.9)
    ax_b3.set_title(r"Global Weitz counterfactual ($\gamma=0, \delta=0.10$): full CCW eco-cycle ($T=16, \mathrm{sw}=0.28$)", loc="left", fontsize=8.3, weight="bold", color=CORAL, pad=3)
    ax_b3.legend(loc="upper right", fontsize=6.9, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_b3.tick_params(labelsize=7.3)

    # Panel C: (f_C, n) Phase portraits
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, color=GRID, lw=0.6)
    ax_c.axhline(1.0 / 3.0, color=MUTED, ls=":", lw=0.7)
    ax_c.axhline(2.0 / 3.0, color=MUTED, ls=":", lw=0.7)
    ax_c.axvline(0.5, color=MUTED, ls=":", lw=0.7)

    ax_c.plot(tr_pq[:, 0], tr_pq[:, 1], color=BLUE, lw=3.0, label=r"Pure Q-learning (flat line $n=1$)")
    ax_c.plot(tr_pa[-500:, 0], tr_pa[-500:, 1], color=TEAL, lw=1.5, alpha=0.85, label=r"Pos active low-$\theta$ (in-phase diagonal)")
    tr_gp_std = ex_g["gp_g0996_d001_standard"][-6000:]
    ax_c.plot(tr_gp_std[::10, 0], tr_gp_std[::10, 1], color=CORAL, lw=1.6, alpha=0.9, label=r"Global Weitz std ($\gamma=0.996, \delta=0.01, \Delta n=0.50$)")
    tr_gp_cf_loop = ex_g["gp_g00_d01_counterfactual"][-200:]
    ax_c.plot(tr_gp_cf_loop[:, 0], tr_gp_cf_loop[:, 1], color=PURPLE, lw=1.7, alpha=0.9, label=r"Global Weitz cf ($\gamma=0, \delta=0.10$, area $+0.33$)")
    ax_c.annotate("", xy=(0.18, 0.72), xytext=(0.78, 0.72), arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.6))
    ax_c.annotate("", xy=(0.82, 0.28), xytext=(0.22, 0.28), arrowprops=dict(arrowstyle="->", color=PURPLE, lw=1.6))
    ax_c.text(0.03, 0.75, r"$S_2$ ($n \geq 2/3$)", fontsize=7.5, color=MUTED)
    ax_c.text(0.03, 0.48, r"$S_1$", fontsize=7.5, color=MUTED)
    ax_c.text(0.03, 0.05, r"$S_0$ ($n < 1/3$)", fontsize=7.5, color=MUTED)
    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(-0.03, 1.05)
    ax_c.set_xlabel(r"Cooperation fraction $f_C$")
    ax_c.set_ylabel(r"Mean environment $n$")
    ax_c.set_title(r"C  Phase-Plane Geometry $(f_C, n)$: Line vs Diagonal vs CCW Limit Cycle", loc="left", fontsize=10.1, weight="bold")
    ax_c.legend(
        loc="lower right", fontsize=7.0,
        frameon=True, facecolor="white", framealpha=0.93, edgecolor="#d5dce3",
    )

    # Panel D: Spatial contrast + five-criterion comparison table
    idx_pa = labels_s.index("pos_lowth_g996")
    idx_wt = labels_s.index("weitz_g000")
    fig.text(0.542, 0.448, "D  Spatial Contrast & Five-Criterion Dual-Mechanism Table", fontsize=10.1, weight="bold", color=INK)

    ax_m1 = fig.add_subplot(gs_br[0, 0])
    ax_m1.imshow(ex_s["snap_env"][idx_pa], vmin=0.0, vmax=1.0, cmap=ENV_CMAP, origin="lower", interpolation="nearest")
    ax_m1.set_xticks([]); ax_m1.set_yticks([])
    for sp in ax_m1.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#b8c2cc")
    ax_m1.set_title(r"Pos active ($\theta=0.55, \gamma=0.996$)" + "\nCoherent domain (R=0.60)", fontsize=8.1, weight="bold", color=TEAL, pad=4)

    ax_m2 = fig.add_subplot(gs_br[0, 1])
    im2 = ax_m2.imshow(ex_s["snap_env"][idx_wt], vmin=0.0, vmax=1.0, cmap=ENV_CMAP, origin="lower", interpolation="nearest")
    ax_m2.set_xticks([]); ax_m2.set_yticks([])
    for sp in ax_m2.spines.values():
        sp.set_visible(True); sp.set_edgecolor("#b8c2cc")
    ax_m2.set_title(r"Local Weitz ($D=0, \gamma=0$)" + "\nMicro-turbulence (R=0.05, sw=0.067)", fontsize=8.1, weight="bold", color=CORAL, pad=4)
    cax = fig.add_axes([0.946, 0.262, 0.009, 0.136])
    cb = fig.colorbar(im2, cax=cax)
    cb.ax.tick_params(labelsize=7.1)

    ax_tbl = fig.add_subplot(gs_br[1, :])
    ax_tbl.axis("off")
    col_labels = ["Criterion", "Pure Q (pos)", r"Pos low-$\theta$", "Weitz (local)", "Weitz (global)"]
    cell_text = [
        [r"Active at $\gamma=0$?", r"No ($f_C=0.995$)", r"No ($n=1$)", "Yes (sw=0.067)", r"Yes (cf $\Delta f_C=0.99$)"],
        ["Counterfactual Q", "KILLED (0)", "KILLED (0)", "SURVIVES (sw=0.09)", "AMPLIFIED (+0.33)"],
        ["Env switching", r"0 ($S_2$ only)", "0.005–0.016", "0.053–0.135", "0.009–0.283"],
        [r"$\mathrm{corr}(f_C, n)$", "Undefined", "+0.98 (in-phase)", "+0.68 (local)", r"$\approx 0$ (quadrature)"],
        ["Macro coherence", "High (R=0.98)", "Med (R=0.60)", "Desync (R<0.05)", r"Global ($D\to\infty$)"],
    ]
    tbl = ax_tbl.table(
        cellText=cell_text,
        colLabels=col_labels,
        loc="center",
        cellLoc="center",
        colColours=["#edf2f7", "#e3eef6", "#e1f2ee", "#fbeae6", "#eee9f6"],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7.2)
    tbl.scale(1.0, 1.35)
    for (_, _), cell in tbl.get_celld().items():
        cell.set_edgecolor("#cfd7df")
        cell.set_linewidth(0.5)

    add_footer(
        fig,
        [
            r"Setup: $L = 50$, $\alpha = 0.1$, $r_{\max} = 8.0$, $\epsilon = 0.01$ (4 seeds). Weitz reverse feedback uses $r(n) = r_{\max} - (r_{\max}-r_{\min})n$ with $r_{\min} = 2.0$ ($n^* = 0.50$).",
            r"Key takeaway: Pure Q-learning cycles require $\gamma > \gamma_c$ and stale-Q memory (vanish under counterfactual Q); Weitz cycles survive $\gamma=0$ & counterfactual Q, needing $D \to \infty$ for global coherence.",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p1_4_weitz_vs_pure_learning")


def main() -> None:
    apply_style()
    print("Rendering fig_p1_1_dilemma_hysteresis_coexistence...", flush=True)
    make_fig1_dilemma_hysteresis()
    print("Rendering fig_p1_2_active_eco_theta_switching...", flush=True)
    make_fig2_active_eco_theta()
    print("Rendering fig_p1_3_spatial_diffusion_effects...", flush=True)
    make_fig3_spatial_diffusion()
    print("Rendering fig_p1_4_weitz_vs_pure_learning...", flush=True)
    make_fig4_weitz_vs_learning()
    print("All 4 P1 figures rendered successfully.", flush=True)


if __name__ == "__main__":
    main()
