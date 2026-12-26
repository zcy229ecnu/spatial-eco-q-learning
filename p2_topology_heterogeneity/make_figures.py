"""Generate all 3 publication-grade P2 figures for network topology, heterogeneity, and hybrid Q+Fermi."""

from __future__ import annotations

from pathlib import Path

import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from spatial_eco_pgg.plotting import (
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
RES_DIR = HERE / "results"


def make_fig1_network_topology() -> None:
    """Fig P2-1: Watts-Strogatz small-world, 5-topology benchmark, hub effects & dilemma resilience."""
    ws = pd.read_csv(RES_DIR / "network_ws_rewiring_summary.csv")
    gs_df = pd.read_csv(RES_DIR / "network_graph_stats.csv")
    nb = pd.read_csv(RES_DIR / "network_benchmark_summary.csv")
    ex = np.load(RES_DIR / "network_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.1), facecolor="white")
    add_header(
        fig,
        r"Network Topology Robustness: Small-World Synchronization, Scale-Free Hubs & Dilemma Resilience",
        r"High-$\gamma$ Q-learning oscillations survive all 5 topologies ($N=2{,}500, \langle k\rangle=4$); 1% small-world rewiring eliminates spiral multistability, while scale-free hubs flip low-$\gamma$ stability.",
        left=0.055,
    )

    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.058, right=0.955, top=0.870, bottom=0.545, wspace=0.28)
    gs_bl = gridspec.GridSpec(1, 1, figure=fig, left=0.058, right=0.455, top=0.432, bottom=0.112)
    gs_br = gridspec.GridSpec(2, 1, figure=fig, left=0.542, right=0.962, top=0.402, bottom=0.112, hspace=0.45)

    # Panel A: Watts-Strogatz rewiring curve p in [0, 1]
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)

    def x_ws(arr: np.ndarray) -> np.ndarray:
        return np.where(arr == 0.0, 0.0008, arr)

    ws_c = ws[~ws["degree_scaled_r"]]
    for rname, lab, col, mk in [
        ("high_g_a01", r"$\alpha=0.1, \gamma=0.996$ (span)", BLUE, "o"),
        ("high_g_a05", r"$\alpha=0.5, \gamma=0.996$ (span)", PURPLE, "s"),
        ("myopic_a03", r"$\alpha=0.3, \gamma=0.0$ (span)", CORAL, "^"),
    ]:
        s = ws_c[ws_c["regime_name"] == rname].sort_values("p_rewire")
        x = x_ws(s["p_rewire"].to_numpy())
        y = s["cooperation_span"].to_numpy()
        yerr = s["cooperation_span_sd"].fillna(0.0).to_numpy()
        ax_a.errorbar(x, y, yerr=yerr, color=col, marker=mk, ms=4.8, lw=2.0, capsize=2.5, label=lab)

    # Secondary axis: normalized average shortest path length l(p) / l(0)
    ws_stats = gs_df[gs_df["family"] == "watts_strogatz"].sort_values("p_rewire")
    ax_a2 = ax_a.twinx()
    ax_a2.spines["top"].set_visible(False)
    ax_a2.spines["right"].set_color(SLATE)
    ax_a2.plot(
        x_ws(ws_stats["p_rewire"].to_numpy()),
        ws_stats["avg_shortest_path"].to_numpy(),
        color=SLATE, ls=":", lw=1.6, marker="x", ms=4.2, label=r"Avg shortest path $\ell(p)$ (right)",
    )
    ax_a2.set_ylabel(r"Avg shortest path $\ell(p)$", color=SLATE)
    ax_a2.tick_params(axis="y", colors=SLATE)
    ax_a2.set_ylim(0, 28)

    ax_a.annotate(
        r"$p \geq 0.01$ kills spiral" + "\nmultistability (SD: 0.18 -> 0.001)",
        xy=(0.01, 0.41), xytext=(0.025, 0.24),
        fontsize=7.4, color=PURPLE, weight="bold",
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_a.set_xscale("log")
    ax_a.set_xticks([0.0008, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0])
    ax_a.set_xticklabels(["0", ".002", ".005", ".01", ".02", ".05", ".1", ".25", ".5", "1"], fontsize=7.6)
    ax_a.set_ylim(-0.02, 0.54)
    ax_a.set_xlabel(r"Watts-Strogatz rewiring probability $p$")
    ax_a.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_a.set_title(r"A  Small-World Rewiring ($L=50 \to$ Random): Shortcut Synchronization", loc="left", fontsize=10.1, weight="bold")
    h1, l1 = ax_a.get_legend_handles_labels()
    h2, l2 = ax_a2.get_legend_handles_labels()
    ax_a.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel B: 5-Topology grouped bars (const_r vs degree_scaled_r across high_g, myopic, steady)
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.grid(True, axis="y", color=GRID, lw=0.6)
    topos = ["lattice_2d", "ws_p0.05", "random_regular", "erdos_renyi", "barabasi_albert"]
    topo_labels = ["2D Lattice\n(k=4)", "Small-World\n(p=0.05)", "Random Reg\n(k=4)", "Erdos-Renyi\n(<k>=4)", "BA Scale-Free\n(k_max=122)"]
    x_pos = np.arange(len(topos))
    w = 0.19

    bar_specs = [
        ("high_g_a01_g996", False, BLUE, -1.5 * w, r"$\gamma=0.996$ (const $r$)"),
        ("myopic_a03_g00", False, CORAL, -0.5 * w, r"$\gamma=0.0$ (const $r$)"),
        ("myopic_a03_g00", True, OCHRE, +0.5 * w, r"$\gamma=0.0$ (scaled $r$)"),
        ("steady_a01_g01", True, TEAL, +1.5 * w, r"$\gamma=0.1$ (scaled $r$)"),
    ]
    for rname, sc, col, dx, lab in bar_specs:
        sub = nb[(nb["regime_name"] == rname) & (nb["degree_scaled_r"] == sc)].set_index("topology")
        vals = [float(sub.loc[t, "cooperation_span"]) for t in topos]
        ax_b.bar(x_pos + dx, vals, width=w * 0.92, color=col, alpha=0.88, label=lab)

    ax_b.annotate(
        r"BA hubs quench $\gamma=0$" + "\n(const $r$: 0.012) but ignite\n" + r"$\gamma=0.1$ cycles (scaled $r$: 0.185!)",
        xy=(4 + 1.5 * w, 0.19), xytext=(1.55, 0.255),
        fontsize=7.3, color=INK,
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(topo_labels, fontsize=7.8)
    ax_b.set_ylim(0.0, 0.50)
    ax_b.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_b.set_title(r"B  Five-Topology Benchmark: Constant-$r$ vs Degree-Scaled-$r$", loc="left", fontsize=10.1, weight="bold")
    ax_b.legend(loc="upper right", ncol=2, fontsize=6.9, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel C: Strict social dilemma (r_max=4.8, delta=1, gamma=0.9) across all 5 topologies
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, axis="y", color=GRID, lw=0.6)
    sub_dc = nb[(nb["regime_name"] == "dilemma_r48_d1") & (~nb["degree_scaled_r"])].set_index("topology")
    sub_ds = nb[(nb["regime_name"] == "dilemma_r48_d1") & (nb["degree_scaled_r"])].set_index("topology")
    w2 = 0.28
    ax_c.bar(x_pos - w2 / 2, [float(sub_dc.loc[t, "cooperation_mean"]) for t in topos], width=w2 * 0.92, color=BLUE, alpha=0.88, label=r"Overall $\langle f_C \rangle$ (const $r$)")
    ax_c.bar(x_pos + w2 / 2, [float(sub_ds.loc[t, "cooperation_mean"]) for t in topos], width=w2 * 0.92, color=TEAL, alpha=0.85, label=r"Overall $\langle f_C \rangle$ (scaled $r$)")
    # Overlay hub vs bulk markers for const_r
    ax_c.plot(x_pos - w2 / 2, [float(sub_dc.loc[t, "fc_hub_mean"]) for t in topos], color=CORAL, marker="D", ms=5.2, ls="none", label=r"Top-10% degree hubs (const $r$)")
    for idx_t, t in enumerate(topos):
        vc = float(sub_dc.loc[t, "cooperation_mean"])
        ax_c.text(idx_t - w2 / 2, vc + 0.025, f"{vc:.2f}", ha="center", va="bottom", fontsize=7.3, color=BLUE, weight="bold")
    ax_c.set_xticks(x_pos)
    ax_c.set_xticklabels(topo_labels, fontsize=7.6)
    ax_c.set_ylim(0.0, 0.85)
    ax_c.set_ylabel(r"Late mean cooperation $\langle f_C \rangle$")
    ax_c.set_title(r"C  Strict Dilemma ($r_{\max}=4.8, \delta=1$): Spatial Locality & Hub Rescue", loc="left", fontsize=10.1, weight="bold")
    ax_c.legend(loc="upper right", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel D: Barabasi-Albert exemplar trajectories (Hubs vs Bulk, and const_r vs scaled_r at gamma=0)
    block = int(ex["block"])
    fig.text(0.542, 0.432, r"D  Barabasi-Albert Scale-Free Trajectories: Hub Amplification & $\gamma=0$ Flip", fontsize=10.1, weight="bold", color=INK)

    ax_d1 = fig.add_subplot(gs_br[0, 0])
    tr_ba_hi = ex["high_g_a01_g996_barabasi_albert_const"][-2000:]
    t_k = np.arange(len(tr_ba_hi)) * block / 1000.0
    ax_d1.plot(t_k, tr_ba_hi[:, 2], color=BLUE, lw=1.2, label=r"Bulk ($k \leq 7$, mean 0.87, span 0.36)")
    ax_d1.plot(t_k, tr_ba_hi[:, 3], color=CORAL, lw=1.3, label=r"Hubs (top 10%, mean 0.93, span 0.42)")
    ax_d1.set_xlim(0, 100)
    ax_d1.set_ylim(0.45, 1.05)
    ax_d1.set_ylabel(r"$f_C$", fontsize=8.5)
    ax_d1.set_title(r"BA scale-free ($\alpha=0.1, \gamma=0.996$, const $r$): hubs cooperate more yet swing wider", loc="left", fontsize=8.3, weight="bold", color=BLUE, pad=3)
    ax_d1.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d1.tick_params(labelsize=7.5)

    ax_d2 = fig.add_subplot(gs_br[1, 0])
    tr_ba_my_c = ex["myopic_a03_g00_barabasi_albert_const"][-1200:]
    tr_ba_my_s = ex["myopic_a03_g00_barabasi_albert_scaled"][-1200:]
    t_k2 = np.arange(len(tr_ba_my_c)) * block / 1000.0
    ax_d2.plot(t_k2, tr_ba_my_c[:, 0], color=CORAL, lw=1.4, label=r"const $r=8$: hubs pin steady (span 0.012)")
    ax_d2.plot(t_k2, tr_ba_my_s[:, 0], color=OCHRE, lw=1.3, label=r"scaled $r$: hub shocks drive cycles (span 0.201)")
    ax_d2.set_xlim(0, 60)
    ax_d2.set_ylim(0.68, 1.02)
    ax_d2.set_xlabel("Time (thousands of rounds)", fontsize=8.2)
    ax_d2.set_ylabel(r"$f_C$", fontsize=8.5)
    ax_d2.set_title(r"BA scale-free myopic ($\alpha=0.3, \gamma=0.0$): opposite stability under const-$r$ vs scaled-$r$", loc="left", fontsize=8.3, weight="bold", color=CORAL, pad=3)
    ax_d2.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d2.tick_params(labelsize=7.5)

    add_footer(
        fig,
        [
            r"Setup: $N = 2{,}500$, $\langle k\rangle = 4$, $r_{\min}=4, r_{\max}=8$ (or $4.8$ in Panel C), $\varepsilon=0.01$, 600,000 rounds (400,000-round late window), 4–5 independent graph realizations per point.",
            r"Key takeaway: High-$\gamma$ stale-$Q_D$ avalanches persist across all topologies (100% periodic); small-world shortcuts ($p \geq 0.01$) restore global sync, while random-regular graphs collapse strict-dilemma cooperation.",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p2_1_network_topology_robustness")


def make_fig2_param_heterogeneity() -> None:
    """Fig P2-2: Continuous (alpha_i, gamma_i) disorder asymmetry & bimodal pacemaker entrainment."""
    hd = pd.read_csv(RES_DIR / "hetero_disorder_summary.csv")
    hb = pd.read_csv(RES_DIR / "hetero_bimodal_summary.csv")
    ex = np.load(RES_DIR / "hetero_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.1), facecolor="white")
    add_header(
        fig,
        r"Agent-Level Learning Heterogeneity $(\alpha_i, \gamma_i)$: Disorder Asymmetry & Pacemaker Entrainment",
        r"Avalanches survive huge discount-factor disorder ($\sigma_{\log(1-\gamma)}=2.0$) but desynchronize under learning-rate disorder ($\sigma_{\log\alpha}\geq 1.5$); 10% pacemakers entrain 90% steady agents.",
        left=0.055,
    )

    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.058, right=0.922, top=0.870, bottom=0.545, wspace=0.27)
    gs_bl = gridspec.GridSpec(1, 1, figure=fig, left=0.058, right=0.440, top=0.432, bottom=0.112)
    gs_br = gridspec.GridSpec(2, 1, figure=fig, left=0.548, right=0.962, top=0.402, bottom=0.112, hspace=0.45)

    # Panel A: Continuous log-normal disorder sigma
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)
    series_meta = [
        ("gamma_a01", r"$(1-\gamma_i)$ disorder ($\alpha=0.1$)", BLUE, "o", "-"),
        ("gamma_a05", r"$(1-\gamma_i)$ disorder ($\alpha=0.5$)", TEAL, "^", "--"),
        ("alpha_a01", r"$\alpha_i$ disorder ($\gamma=0.996$)", CORAL, "s", "-"),
        ("joint_a01", r"Joint $(\alpha_i, 1-\gamma_i)$ disorder", PURPLE, "D", "-."),
    ]
    for sname, lab, col, mk, ls in series_meta:
        s = hd[hd["series"] == sname].sort_values("sigma")
        ax_a.plot(s["sigma"], s["cooperation_span"], color=col, marker=mk, ls=ls, ms=5.0, lw=2.0, label=lab)
    ax_a.annotate(
        r"Mild $\gamma_i$ disorder ($\sigma=0.5$)" + "\nbreaks spirals & boosts\nsync to span = 0.431",
        xy=(0.5, 0.431), xytext=(0.78, 0.41),
        fontsize=7.4, color=BLUE, weight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_a.annotate(
        r"$\alpha_i$ disorder desynchronizes" + "\n" + r"(near-periodic $\to 0\%$ at $\sigma \geq 1.5$)",
        xy=(1.5, 0.112), xytext=(0.92, 0.025),
        fontsize=7.3, color=CORAL,
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.9),
    )
    ax_a.set_xlim(-0.05, 2.08)
    ax_a.set_ylim(-0.02, 0.50)
    ax_a.set_xlabel(r"Log-normal disorder width $\sigma$")
    ax_a.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_a.set_title(r"A  Continuous Disorder: Robust to $\gamma_i$ Spread, Fragile to $\alpha_i$ Spread", loc="left", fontsize=10.1, weight="bold")
    ax_a.legend(loc="lower left", fontsize=7.2, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel B: Bimodal pacemaker (gamma=0.996) vs stabilizer (gamma=0.1)
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.grid(True, color=GRID, lw=0.6)
    sg = hb[hb["series"] == "bimodal_gamma"].sort_values("frac1")
    ax_b.plot(sg["frac1"], sg["cooperation_span"], color=BLUE, marker="o", ms=5.0, lw=2.1, label="Total population span")
    ax_b.plot(sg["frac1"], sg["fc_sub1_span"], color=CORAL, marker="s", ms=4.5, lw=1.8, ls="--", label=r"Pacemakers ($\gamma=0.996$) span")
    ax_b.plot(sg["frac1"], sg["fc_sub0_span"], color=TEAL, marker="^", ms=4.5, lw=1.8, ls=":", label=r"Stabilizers ($\gamma=0.1$) span")
    ax_b2 = ax_b.twinx()
    ax_b2.spines["top"].set_visible(False)
    ax_b2.spines["right"].set_color(PURPLE)
    ax_b2.plot(sg["frac1"], sg["subpop_corr"], color=PURPLE, marker="D", ms=4.3, lw=1.6, label=r"Subpopulation corr $r$ (right)")
    ax_b2.set_ylabel(r"Subpopulation correlation $r$", color=PURPLE)
    ax_b2.tick_params(axis="y", colors=PURPLE)
    ax_b2.set_ylim(0.0, 1.08)
    ax_b.annotate(
        "Even 10% pacemakers drag\n90% stabilizers (r = +0.97!)",
        xy=(0.10, 0.058), xytext=(0.24, 0.025),
        fontsize=7.4, color=TEAL, weight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_b.set_xlim(-0.03, 1.03)
    ax_b.set_ylim(-0.02, 0.48)
    ax_b.set_xlabel(r"Pacemaker fraction $f_1$ ($\gamma_H=0.996$ mixed with $\gamma_L=0.1$)")
    ax_b.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_b.set_title(r"B  Pacemaker vs Stabilizer Mix: Minority-Triggered Global Cascades", loc="left", fontsize=10.1, weight="bold")
    h1, l1 = ax_b.get_legend_handles_labels()
    h2, l2 = ax_b2.get_legend_handles_labels()
    ax_b.legend(
        h1 + h2, l1 + l2, loc="center left", bbox_to_anchor=(0.01, 0.56), fontsize=6.9,
        frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3",
    )

    # Panel C: Two-frequency competition (alpha=0.5 fast vs alpha=0.1 slow at gamma=0.996)
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, color=GRID, lw=0.6)
    sa = hb[hb["series"] == "bimodal_alpha"].sort_values("frac1")
    ax_c.plot(sa["frac1"], sa["cooperation_span"], color=BLUE, marker="o", ms=5.0, lw=2.1, label="Total span")
    ax_c.plot(sa["frac1"], sa["fc_sub0_span"], color=TEAL, marker="^", ms=4.5, lw=1.7, ls="--", label=r"Slow ($\alpha=0.1$) span")
    ax_c.plot(sa["frac1"], sa["fc_sub1_span"], color=CORAL, marker="s", ms=4.5, lw=1.7, ls=":", label=r"Fast ($\alpha=0.5$) span")
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color(OCHRE)
    ax_c2.plot(sa["frac1"], sa["spectral_period_rounds"] / 1000.0, color=OCHRE, marker="D", ms=4.4, lw=1.9, label=r"Period $T$ (k rounds, right)")
    ax_c2.set_ylabel(r"Dominant period $T$ (k rounds)", color=OCHRE)
    ax_c2.tick_params(axis="y", colors=OCHRE)
    ax_c2.set_yscale("log")
    ax_c2.set_ylim(2.0, 28.0)
    ax_c.annotate(
        "50/50 frustration\nminimum (span=0.15)",
        xy=(0.50, 0.149), xytext=(0.16, 0.05),
        fontsize=7.4, color=INK, weight="bold",
        arrowprops=dict(arrowstyle="->", color=INK, lw=0.9),
        bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_c.set_xlim(-0.03, 1.03)
    ax_c.set_ylim(-0.02, 0.52)
    ax_c.set_xlabel(r"Fast-learner fraction $f_1$ ($\alpha_H=0.5$ mixed with $\alpha_L=0.1$, $\gamma=0.996$)")
    ax_c.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_c.set_title(r"C  Two-Frequency Competition: Frustration Dip & $6\times$ Fast Entrainment", loc="left", fontsize=10.1, weight="bold")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(
        h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.48, 0.99), fontsize=6.8,
        frameon=True, facecolor="white", framealpha=0.93, edgecolor="#d5dce3",
    )

    # Panel D: Subpopulation entrainment trajectories (random vs spatially segregated stripe)
    block = int(ex["block"])
    fig.text(0.548, 0.432, r"D  Subpopulation Synchronization: Mixed Entrainment vs Spatial Decoupling", fontsize=10.1, weight="bold", color=INK)

    ax_d1 = fig.add_subplot(gs_br[0, 0])
    tr_ba80 = ex["bimodal_alpha_f0p8"][-1000:]  # 50k rounds
    t_k1 = np.arange(len(tr_ba80)) * block / 1000.0
    ax_d1.plot(t_k1, tr_ba80[:, 2], color=TEAL, lw=1.3, label=r"Slow $\alpha=0.1$ (entrained to $T=3.0$k!)")
    ax_d1.plot(t_k1, tr_ba80[:, 3], color=CORAL, lw=1.2, alpha=0.85, label=r"Fast $\alpha=0.5$ (pacemakers, $r=+0.79$)")
    ax_d1.set_xlim(0, 50)
    ax_d1.set_ylim(0.45, 1.05)
    ax_d1.set_ylabel(r"$f_C$", fontsize=8.5)
    ax_d1.set_title(r"Random mix ($80\%$ fast / $20\%$ slow): slow learners forced $6\times$ faster than natural $20$k", loc="left", fontsize=8.2, weight="bold", color=TEAL, pad=3)
    ax_d1.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d1.tick_params(labelsize=7.5)

    ax_d2 = fig.add_subplot(gs_br[1, 0])
    tr_st = ex["bimodal_alpha_stripe_f0p5"][-1000:]
    ax_d2.plot(t_k1, tr_st[:, 2], color=TEAL, lw=1.4, label=r"Slow half ($\alpha=0.1$, own slow cycles)")
    ax_d2.plot(t_k1, tr_st[:, 3], color=CORAL, lw=1.2, alpha=0.85, label=r"Fast half ($\alpha=0.5$, own fast cycles, $r=0.00$)")
    ax_d2.set_xlim(0, 50)
    ax_d2.set_ylim(0.45, 1.05)
    ax_d2.set_xlabel("Time (thousands of rounds)", fontsize=8.2)
    ax_d2.set_ylabel(r"$f_C$", fontsize=8.5)
    ax_d2.set_title(r"Spatially segregated stripe ($50\% / 50\%$): two halves decouple into independent frequencies", loc="left", fontsize=8.2, weight="bold", color=CORAL, pad=3)
    ax_d2.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d2.tick_params(labelsize=7.5)

    add_footer(
        fig,
        [
            r"Setup: $L = 50$ ($N = 2{,}500$), $r_{\min}=4, r_{\max}=8, \delta=0.1, \theta=1, \varepsilon=0.01$, 600,000 rounds, 5 seeds per point.",
            r"Key takeaway: Because avalanche recruitment speed scales with $\alpha_i$, populations tolerate huge $\gamma_i$ disorder yet desynchronize under $\alpha_i$ spread; random mixing enables strong pacemaker entrainment.",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p2_2_parameter_heterogeneity")


def make_fig3_hybrid_q_fermi() -> None:
    """Fig P2-3: Hybrid Q-learning + Fermi social imitators — quenching threshold & dilemma symbiosis."""
    hq = pd.read_csv(RES_DIR / "hybrid_q_fermi_summary.csv")
    ex = np.load(RES_DIR / "hybrid_exemplars.npz", allow_pickle=True)

    fig = plt.figure(figsize=(14.6, 10.1), facecolor="white")
    add_header(
        fig,
        r"Hybrid Q-Learning + Fermi Social Imitators: Avalanche Quenching & Strict-Dilemma Symbiosis",
        r"At $r_{\max}=8$, Q-learning avalanches sweep Fermi imitators ($r=+0.999$) up to a $K$-dependent quenching threshold $\phi_c \approx 0.60$–$0.75$; at $r_{\max}=4.8$, 40% Fermi boosts cooperation by +18 pp!",
        left=0.055,
    )

    gs_top = gridspec.GridSpec(1, 2, figure=fig, left=0.058, right=0.955, top=0.870, bottom=0.545, wspace=0.26)
    gs_bl = gridspec.GridSpec(1, 1, figure=fig, left=0.058, right=0.440, top=0.432, bottom=0.112)
    gs_br = gridspec.GridSpec(2, 1, figure=fig, left=0.548, right=0.962, top=0.402, bottom=0.112, hspace=0.45)

    # Panel A: High-gamma oscillation span vs phi_Fermi across K in {0.1, 0.5, 2.0} and alpha=0.5
    ax_a = fig.add_subplot(gs_top[0, 0])
    ax_a.grid(True, color=GRID, lw=0.6)
    for rname, lab, col, mk, ls in [
        ("high_g_a01_K01", r"$\alpha=0.1, K=0.1$ (strong selection)", TEAL, "^", "-"),
        ("high_g_a01_K05", r"$\alpha=0.1, K=0.5$ (baseline Fermi)", BLUE, "o", "-"),
        ("high_g_a01_K20", r"$\alpha=0.1, K=2.0$ (weak selection)", PURPLE, "D", "--"),
        ("high_g_a05_K05", r"$\alpha=0.5, K=0.5$ (fast Q-waves)", CORAL, "s", "-."),
    ]:
        s = hq[hq["regime_name"] == rname].sort_values("phi_fermi")
        ax_a.plot(s["phi_fermi"], s["cooperation_span"], color=col, marker=mk, ls=ls, ms=4.8, lw=2.0, label=lab)
    ax_a.axvspan(0.58, 0.77, color="#f4eef8", alpha=0.75, zorder=0)
    ax_a.text(0.675, 0.435, r"Quenching band $\phi_c(K)$", ha="center", fontsize=7.6, color=PURPLE, weight="bold")
    ax_a.set_xlim(-0.03, 1.03)
    ax_a.set_ylim(-0.02, 0.48)
    ax_a.set_xlabel(r"Fermi imitator fraction $\phi_{\mathrm{Fermi}}$ ($r_{\max}=8.0, \gamma=0.996$)")
    ax_a.set_ylabel(r"Cooperation span ($P_{95} - P_5$)")
    ax_a.set_title(r"A  Oscillation Robustness & $K$-Dependent Quenching Threshold", loc="left", fontsize=10.1, weight="bold")
    ax_a.legend(loc="lower left", fontsize=7.1, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel B: Strict Social Dilemma Symbiosis (r_max=4.8, delta=1.0)
    ax_b = fig.add_subplot(gs_top[0, 1])
    ax_b.grid(True, color=GRID, lw=0.6)
    sd9 = hq[hq["regime_name"] == "dilemma_r48_g09"].sort_values("phi_fermi")
    sd996 = hq[hq["regime_name"] == "dilemma_r48_g996"].sort_values("phi_fermi")

    ax_b.plot(sd9["phi_fermi"], sd9["cooperation_mean"], color=BLUE, marker="o", ms=5.0, lw=2.2, label=r"Total $\langle f_C \rangle$ ($\gamma=0.9$, peak 0.847!)")
    ax_b.plot(sd9["phi_fermi"], sd9["fc_q_mean"], color=TEAL, marker="^", ms=4.2, lw=1.6, ls="--", label=r"Q-learners $\langle f_{C,Q} \rangle$ ($\gamma=0.9$)")
    ax_b.plot(sd9["phi_fermi"], sd9["fc_fermi_mean"], color=CORAL, marker="s", ms=4.2, lw=1.6, ls=":", label=r"Fermi $\langle f_{C,\mathrm{Fermi}} \rangle$ ($\gamma=0.9$)")
    ax_b.plot(sd996["phi_fermi"], sd996["cooperation_mean"], color=PURPLE, marker="D", ms=4.5, lw=1.9, ls="-.", label=r"Total $\langle f_C \rangle$ ($\gamma=0.996$)")

    ax_b.annotate(
        "Symbiotic peak (+18 pp!)\n0.666 -> 0.847 at phi = 0.40\ndespite pure Fermi = 0.013",
        xy=(0.40, 0.847), xytext=(0.06, 0.30),
        fontsize=7.5, color=BLUE, weight="bold",
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#cfd7df", lw=0.7),
    )
    ax_b.set_xlim(-0.03, 1.03)
    ax_b.set_ylim(-0.03, 1.03)
    ax_b.set_xlabel(r"Fermi imitator fraction $\phi_{\mathrm{Fermi}}$ ($r_{\max}=4.8, \delta=1.0, K=0.5$)")
    ax_b.set_ylabel(r"Late mean cooperation $\langle f_C \rangle$")
    ax_b.set_title(r"B  Strict Dilemma ($r_{\max}=4.8$): Cross-Species Cooperative Symbiosis", loc="left", fontsize=10.1, weight="bold")
    ax_b.legend(loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel C: Period speedup & Q-Fermi co-oscillation correlation
    ax_c = fig.add_subplot(gs_bl[0, 0])
    ax_c.grid(True, color=GRID, lw=0.6)
    for rname, lab, col, mk in [
        ("high_g_a01_K01", r"$K=0.1$ period $T$", TEAL, "^"),
        ("high_g_a01_K05", r"$K=0.5$ period $T$", BLUE, "o"),
        ("high_g_a01_K20", r"$K=2.0$ period $T$", PURPLE, "D"),
    ]:
        s = hq[(hq["regime_name"] == rname) & (hq["phi_fermi"] <= 0.75)].sort_values("phi_fermi")
        ax_c.plot(s["phi_fermi"], s["spectral_period_rounds"] / 1000.0, color=col, marker=mk, ms=4.8, lw=2.0, label=lab)
    ax_c2 = ax_c.twinx()
    ax_c2.spines["top"].set_visible(False)
    ax_c2.spines["right"].set_color(CORAL)
    s_k05 = hq[(hq["regime_name"] == "high_g_a01_K05") & (hq["phi_fermi"] > 0) & (hq["phi_fermi"] < 1.0)].sort_values("phi_fermi")
    ax_c2.plot(s_k05["phi_fermi"], s_k05["q_fermi_corr"], color=CORAL, marker="s", ms=4.4, lw=1.7, ls="--", label=r"Q-Fermi corr $r$ ($K=0.5$, right)")
    ax_c2.set_ylabel(r"Q-Fermi correlation $r$", color=CORAL)
    ax_c2.tick_params(axis="y", colors=CORAL)
    ax_c2.set_ylim(0.3, 1.05)
    ax_c.set_xlim(-0.03, 0.94)
    ax_c.set_ylim(9.0, 21.5)
    ax_c.set_xlabel(r"Fermi imitator fraction $\phi_{\mathrm{Fermi}}$ ($\alpha=0.1, \gamma=0.996$)")
    ax_c.set_ylabel(r"Dominant period $T$ (thousands of rounds)")
    ax_c.set_title(r"C  Refractory Speedup & Tight Q-Fermi Phase Locking ($r > 0.99$)", loc="left", fontsize=10.1, weight="bold")
    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_c2.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.0, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#d5dce3")

    # Panel D: Subpopulation trajectories (Q-learners vs Fermi imitators)
    block = int(ex["block"])
    fig.text(0.548, 0.432, r"D  Co-Evolutionary Trajectories: Locked Cascades vs Dilemma Symbiosis", fontsize=10.1, weight="bold", color=INK)

    ax_d1 = fig.add_subplot(gs_br[0, 0])
    tr_h40 = ex["high_g_a01_K05_phi0p4"][-1600:]
    t_k = np.arange(len(tr_h40)) * block / 1000.0
    ax_d1.plot(t_k, tr_h40[:, 2], color=BLUE, lw=1.4, label=r"Q-learners ($60\%$)")
    ax_d1.plot(t_k, tr_h40[:, 3], color=CORAL, lw=1.2, ls="--", label=r"Fermi imitators ($40\%$, $r=+0.998$)")
    ax_d1.set_xlim(0, 80)
    ax_d1.set_ylim(0.45, 1.05)
    ax_d1.set_ylabel(r"$f_C$", fontsize=8.5)
    ax_d1.set_title(r"Benchmark ($r_{\max}=8, \phi=0.40, K=0.5$): Fermi imitators lock step-for-step with Q-avalanches", loc="left", fontsize=8.2, weight="bold", color=BLUE, pad=3)
    ax_d1.legend(loc="lower left", fontsize=7.0, ncol=2, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d1.tick_params(labelsize=7.5)

    ax_d2 = fig.add_subplot(gs_br[1, 0])
    tr_d40 = ex["dilemma_r48_g09_phi0p4"][-1600:]
    ax_d2.plot(t_k, tr_d40[:, 2], color=TEAL, lw=1.3, label=r"Q-learners ($60\%$, mean 0.88)")
    ax_d2.plot(t_k, tr_d40[:, 3], color=CORAL, lw=1.2, label=r"Fermi imitators ($40\%$, mean 0.80)")
    ax_d2.plot(t_k, tr_d40[:, 1], color=SLATE, lw=1.1, ls=":", label=r"Mean env $\langle n \rangle = 0.94$")
    ax_d2.set_xlim(0, 80)
    ax_d2.set_ylim(0.55, 1.03)
    ax_d2.set_xlabel("Time (thousands of rounds)", fontsize=8.2)
    ax_d2.set_ylabel(r"$f_C,\; n$", fontsize=8.5)
    ax_d2.set_title(r"Strict dilemma ($r_{\max}=4.8, \delta=1, \phi=0.40$): Q-learners anchor $S_2$, Fermi amplifies clusters", loc="left", fontsize=8.2, weight="bold", color=TEAL, pad=3)
    ax_d2.legend(loc="lower left", fontsize=6.9, ncol=3, frameon=True, facecolor="white", framealpha=0.9, edgecolor="none")
    ax_d2.tick_params(labelsize=7.5)

    add_footer(
        fig,
        [
            r"Setup: $L = 50$ ($N = 2{,}500$), Fermi mutation floor $\mu = \varepsilon/2 = 0.005$ matched to Q-learners, 600,000 rounds (400,000-round late window), 5 seeds per cell.",
            r"Key takeaway: Q-learning oscillations are remarkably robust to up to 60–75% Fermi imitators; in strict social dilemmas, combining patient Q-learners with Fermi imitators yields a +18 pp cooperative synergy.",
        ],
        left=0.055,
    )
    save_figure(fig, RES_DIR, "fig_p2_3_hybrid_q_fermi")


def main() -> None:
    apply_style()
    print("Rendering fig_p2_1_network_topology_robustness...", flush=True)
    make_fig1_network_topology()
    print("Rendering fig_p2_2_parameter_heterogeneity...", flush=True)
    make_fig2_param_heterogeneity()
    print("Rendering fig_p2_3_hybrid_q_fermi...", flush=True)
    make_fig3_hybrid_q_fermi()
    print("All 3 P2 figures rendered successfully.", flush=True)


if __name__ == "__main__":
    main()
