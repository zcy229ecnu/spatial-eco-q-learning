"""Generate publication-grade figures for P0-1: Causal Mechanism Decoupling & Analytical Scaling Theory."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.colors import TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_eco_pgg import (
    ALPHAS,
    BLOCK,
    COST,
    EPSILON,
    GAMMAS,
    R_MAX,
    bootstrapping_q_std,
    crossover_gamma,
    instability_parameter,
    matched_softmax_beta,
    payoff_gap,
    refractory_gap_trajectory,
    timescales,
)
from spatial_eco_pgg.plotting import (
    BLUE,
    CORAL,
    DIFF_CMAP,
    GRID,
    INK,
    MUTED,
    OCHRE,
    PALETTE,
    PURPLE,
    SLATE,
    SPAN_CMAP,
    TEAL,
    add_footer,
    add_header,
    apply_style,
    save_figure,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
REF_SUMMARY = ROOT / "reference" / "parameter_summary.csv"
CONTROL_ALPHAS = (0.05, 0.1, 0.2, 0.3, 0.5)


def fig_fixed_env_control() -> None:
    apply_style()
    comp = pd.read_csv(RESULTS_DIR / "fixed_env_vs_baseline.csv")
    is_multi = (
        (comp["gamma"] >= 0.999)
        | ((comp["alpha"] == 0.3) & (comp["gamma"] == 0.996))
        | ((comp["alpha"].isin([0.1, 0.3])) & (comp["gamma"] == 0.99))
    )
    uni = comp[~is_multi]
    multi = comp[is_multi]

    def grid_vals(col: str) -> np.ndarray:
        return comp.pivot(index="alpha", columns="gamma", values=col).loc[list(CONTROL_ALPHAS), list(GAMMAS)].to_numpy()

    span_base = 100.0 * grid_vals("span_mean_baseline")
    span_fix = 100.0 * grid_vals("span_mean_fixed_env")
    span_diff = span_fix - span_base

    fig = plt.figure(figsize=(14.4, 7.7), facecolor="white")
    gs = fig.add_gridspec(
        2, 3, left=0.065, right=0.965, bottom=0.125, top=0.845,
        wspace=0.28, hspace=0.40,
    )

    vmax = max(45.0, float(np.ceil(max(span_base.max(), span_fix.max()) / 5.0) * 5.0))
    for col_idx, (title, vals, cmap, norm, cbar_lbl) in enumerate((
        ("a  Baseline span (δ = 0.1, pp)", span_base, SPAN_CMAP, mpl.colors.Normalize(0, vmax), "Span (pp)"),
        ("b  Fixed-env span (δ = 0, n ≡ 1, pp)", span_fix, SPAN_CMAP, mpl.colors.Normalize(0, vmax), "Span (pp)"),
        ("c  Difference: fixed-env − baseline (pp)", span_diff, DIFF_CMAP, TwoSlopeNorm(0.0, vmin=-15.0, vmax=15.0), "Δ span (pp)"),
    )):
        ax = fig.add_subplot(gs[0, col_idx])
        mesh = ax.pcolormesh(
            np.arange(len(GAMMAS) + 1) - 0.5,
            np.arange(len(CONTROL_ALPHAS) + 1) - 0.5,
            vals, cmap=cmap, norm=norm, edgecolors="white", linewidth=0.45,
        )
        # Mark multistable cells in panel c
        if col_idx == 2:
            for ai, a in enumerate(CONTROL_ALPHAS):
                for gi, g in enumerate(GAMMAS):
                    if g >= 0.999 or (a == 0.3 and g == 0.996) or (a in (0.1, 0.3) and g == 0.99):
                        ax.text(gi, ai, "M", ha="center", va="center", fontsize=6.5, color=INK, weight="bold")
        cb = fig.colorbar(mesh, ax=ax, fraction=0.046, pad=0.03)
        cb.outline.set_visible(False)
        cb.ax.tick_params(labelsize=7.8, length=2)
        cb.set_label(cbar_lbl, fontsize=8.0)
        ax.set_title(title, loc="left", fontsize=10.2, weight="bold", pad=6)
        ax.set_xticks(np.arange(len(GAMMAS)), [f"{g:g}" for g in GAMMAS], fontsize=7.2, rotation=90)
        ax.set_yticks(np.arange(len(CONTROL_ALPHAS)), [f"{a:g}" for a in CONTROL_ALPHAS], fontsize=8.2)
        ax.tick_params(length=0, pad=3)
        for sp in ax.spines.values():
            sp.set_visible(False)
        if col_idx == 0:
            ax.set_ylabel("Learning rate α")
        ax.set_xlabel("Discount factor γ", fontsize=8.5, labelpad=3)

    # Panel d: Mean cooperation 1:1
    ax_d = fig.add_subplot(gs[1, 0])
    lo_fc = 100.0 * min(comp["cooperation_mean_baseline"].min(), comp["cooperation_mean_fixed_env"].min()) - 0.5
    ax_d.plot([lo_fc, 100.2], [lo_fc, 100.2], color=SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax_d.scatter(100 * uni["cooperation_mean_baseline"], 100 * uni["cooperation_mean_fixed_env"],
                 s=26, color=BLUE, alpha=0.85, edgecolors="white", linewidths=0.4, label="Unimodal cells", zorder=3)
    ax_d.scatter(100 * multi["cooperation_mean_baseline"], 100 * multi["cooperation_mean_fixed_env"],
                 s=38, marker="^", color=CORAL, edgecolors="white", linewidths=0.4, label="Multistable (M)", zorder=4)
    r_fc_uni = float(np.corrcoef(uni["cooperation_mean_baseline"], uni["cooperation_mean_fixed_env"])[0, 1])
    max_d_fc = float(100 * uni["delta_cooperation_mean"].abs().max())
    ax_d.text(0.05, 0.87, f"Unimodal r = {r_fc_uni:.5f}\nmax |Δf_C| = {max_d_fc:.2f} pp",
              transform=ax_d.transAxes, fontsize=8.2, color=INK,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f6f8fa", ec="#d8e0e8", lw=0.6))
    ax_d.set_title("d  Mean cooperation (%)", loc="left", fontsize=10.2, weight="bold", pad=6)
    ax_d.set_xlabel("Baseline δ = 0.1 (%)")
    ax_d.set_ylabel("Fixed env δ = 0, n ≡ 1 (%)")
    ax_d.grid(True, color=GRID, linewidth=0.6)
    ax_d.legend(loc="lower right", fontsize=8.0)

    # Panel e: Fluctuation span 1:1
    ax_e = fig.add_subplot(gs[1, 1])
    ax_e.plot([0, vmax], [0, vmax], color=SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax_e.scatter(100 * uni["span_mean_baseline"], 100 * uni["span_mean_fixed_env"],
                 s=26, color=TEAL, alpha=0.85, edgecolors="white", linewidths=0.4, label="Unimodal cells", zorder=3)
    ax_e.scatter(100 * multi["span_mean_baseline"], 100 * multi["span_mean_fixed_env"],
                 s=38, marker="^", color=CORAL, edgecolors="white", linewidths=0.4, label="Multistable (M)", zorder=4)
    r_sp_uni = float(np.corrcoef(uni["span_mean_baseline"], uni["span_mean_fixed_env"])[0, 1])
    med_d_sp = float(100 * uni["delta_span_mean"].abs().median())
    ax_e.text(0.05, 0.87, f"Unimodal r = {r_sp_uni:.5f}\nmedian |Δspan| = {med_d_sp:.2f} pp",
              transform=ax_e.transAxes, fontsize=8.2, color=INK,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f6f8fa", ec="#d8e0e8", lw=0.6))
    ax_e.set_title("e  Fluctuation span P95 − P5 (pp)", loc="left", fontsize=10.2, weight="bold", pad=6)
    ax_e.set_xlabel("Baseline δ = 0.1 (pp)")
    ax_e.set_ylabel("Fixed env δ = 0, n ≡ 1 (pp)")
    ax_e.grid(True, color=GRID, linewidth=0.6)
    ax_e.legend(loc="lower right", fontsize=8.0)

    # Panel f: Period 1:1 (log-log)
    ax_f = fig.add_subplot(gs[1, 2])
    per_uni = uni.dropna(subset=["period_median_baseline", "period_median_fixed_env"])
    per_mul = multi.dropna(subset=["period_median_baseline", "period_median_fixed_env"])
    all_p = pd.concat([per_uni, per_mul])
    lo_p = 0.7 * min(all_p["period_median_baseline"].min(), all_p["period_median_fixed_env"].min())
    hi_p = 1.4 * max(all_p["period_median_baseline"].max(), all_p["period_median_fixed_env"].max())
    ax_f.plot([lo_p, hi_p], [lo_p, hi_p], color=SLATE, linestyle="--", linewidth=0.9, zorder=1)
    ax_f.scatter(per_uni["period_median_baseline"], per_uni["period_median_fixed_env"],
                 s=28, color=PURPLE, alpha=0.88, edgecolors="white", linewidths=0.4, label="Unimodal periodic", zorder=3)
    if len(per_mul):
        ax_f.scatter(per_mul["period_median_baseline"], per_mul["period_median_fixed_env"],
                     s=38, marker="^", color=CORAL, edgecolors="white", linewidths=0.4, label="Multistable (M)", zorder=4)
    ax_f.set_xscale("log")
    ax_f.set_yscale("log")
    ax_f.set_xlim(lo_p, hi_p)
    ax_f.set_ylim(lo_p, hi_p)
    ratios = per_uni["period_ratio_fixed_over_base"]
    ax_f.text(0.05, 0.85,
              f"Unimodal n = {len(per_uni)}\nmedian T_fix/T_base = {ratios.median():.4f}\n"
              f"range [{ratios.min():.3f}, {ratios.max():.3f}]",
              transform=ax_f.transAxes, fontsize=8.0, color=INK,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f6f8fa", ec="#d8e0e8", lw=0.6))
    ax_f.set_title("f  Oscillation period T (rounds)", loc="left", fontsize=10.2, weight="bold", pad=6)
    ax_f.set_xlabel("Baseline δ = 0.1 (rounds)")
    ax_f.set_ylabel("Fixed env δ = 0, n ≡ 1 (rounds)")
    ax_f.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_f.legend(loc="lower right", fontsize=8.0)

    add_header(
        fig,
        "Fixed healthy environment reproduces the entire oscillatory phase diagram",
        r"80 cells: $\alpha \in \{0.05, 0.1, 0.2, 0.3, 0.5\}$, all 16 $\gamma \in [0, 0.999]$, 3 seeds each ($L=50, r_{\max}=8, \varepsilon=0.01$)",
        left=0.065,
    )
    add_footer(fig, [
        "Baseline runs evolve local micro-environments (δ = 0.1 from uniform n₀); fixed-env controls lock n ≡ 1 (state S₂, δ = 0) from t = 0.",
        "Only cells marked M (multistable γ = 0.999, (0.3, 0.996), and fixed-env (0.1/0.3, 0.99)) differ because 3-seed runs sample coexisting wave attractors.",
    ], left=0.065)
    save_figure(fig, RESULTS_DIR, "fig_p0_1_fixed_env_control")


def fig_causal_ablations() -> None:
    apply_style()
    abl = pd.read_csv(RESULTS_DIR / "ablation_summary.csv")
    sm = pd.read_csv(RESULTS_DIR / "softmax_sweep_summary.csv")
    eps_df = pd.read_csv(RESULTS_DIR / "epsilon_scan_summary.csv")
    traces = np.load(HERE / "ablation_traces.npz", allow_pickle=False)

    order = [
        ("baseline", "Baseline (δ=0.1)"),
        ("fixed_env", "Fixed env (δ=0, n≡1)"),
        ("random_tie", "Random tie-break"),
        ("async", "Async sequential"),
        ("double_q", "Double Q (α)"),
        ("double_q_2x", "Double Q (2α)"),
        ("well_mixed", "Well-mixed (no lattice)"),
        ("softmax_matched", "Softmax (matched β)"),
        ("counterfactual", "Counterfactual (both Q)"),
    ]
    pts = [((0.1, 0.996), BLUE, "α=0.1, γ=0.996"), ((0.5, 0.996), CORAL, "α=0.5, γ=0.996"), ((0.3, 0.0), TEAL, "α=0.3, γ=0.0")]

    fig = plt.figure(figsize=(13.8, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.155, right=0.965, bottom=0.115, top=0.855, wspace=0.25, hspace=0.36)

    # Panel a: Horizontal grouped bar chart of span across ablations
    ax_a = fig.add_subplot(gs[0, 0])
    y_pos = np.arange(len(order))
    height = 0.25
    for k, ((a_v, g_v), col, lbl) in enumerate(pts):
        sub = abl[(abl["alpha"] == a_v) & (abl["gamma"] == g_v)].set_index("ablation")
        vals = [100.0 * float(sub.loc[key, "span_mean"]) if key in sub.index else 0.0 for key, _ in order]
        ax_a.barh(y_pos + (1 - k) * height, vals, height=height * 0.92, color=col, alpha=0.9, label=lbl)
    ax_a.set_yticks(y_pos, [lbl for _, lbl in order], fontsize=8.4)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Fluctuation span P95 − P5 (pp)")
    ax_a.set_title("a  Mechanism ablation across 3 oscillatory regimes", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_a.xaxis.grid(True, color=GRID, linewidth=0.65)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower right", fontsize=8.0)

    # Panel b: Late trajectories at (0.5, 0.996)
    ax_b = fig.add_subplot(gs[0, 1])
    show_curves = [
        ("fixed_env", "Fixed env (δ=0)", BLUE, "-", 1.25),
        ("async", "Async sequential", TEAL, "-", 1.15),
        ("double_q", "Double Q (α)", PURPLE, "--", 1.15),
        ("well_mixed", "Well-mixed", OCHRE, "-", 1.15),
        ("softmax_matched", "Softmax (β=8.82)", SLATE, ":", 1.3),
        ("counterfactual", "Counterfactual", CORAL, "-", 1.35),
    ]
    win_blocks = 300  # 15,000 rounds
    t_axis = np.arange(win_blocks) * BLOCK / 1_000.0
    for key, lbl, col, ls, lw in show_curves:
        arr_key = f"{key}_a0.5_g0.996"
        if arr_key in traces:
            y = 100.0 * traces[arr_key][-win_blocks:]
            ax_b.plot(t_axis, y, color=col, linestyle=ls, linewidth=lw, label=lbl)
    ax_b.set_xlim(0, t_axis[-1])
    ax_b.set_ylim(50, 102)
    ax_b.set_xlabel("Late time window (thousands of rounds)")
    ax_b.set_ylabel("Cooperation (%)")
    ax_b.set_title("b  Late trajectories at α = 0.5, γ = 0.996", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_b.yaxis.grid(True, color=GRID, linewidth=0.65)
    ax_b.legend(loc="lower left", ncols=2, fontsize=7.5, columnspacing=1.0,
                frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dde3e9")

    # Panel c: Softmax temperature sweep (mean cooperation + zero-span confirmation)
    ax_c = fig.add_subplot(gs[1, 0])
    beta_m = matched_softmax_beta(EPSILON, R_MAX, COST)
    for (a_v, g_v), col, mk in (((0.1, 0.996), BLUE, "o"), ((0.5, 0.996), CORAL, "s")):
        sub = sm[(sm["alpha"] == a_v) & (sm["gamma"] == g_v)].sort_values("beta")
        ax_c.plot(sub["beta"], 100.0 * sub["cooperation_mean"], marker=mk, markersize=4.8,
                  color=col, linewidth=1.45, label=f"Softmax f_C: α={a_v:g}, γ={g_v:g}")
    ax_c.axhline(93.8, color=BLUE, linestyle=":", linewidth=1.1, alpha=0.8, label=r"$\varepsilon$-greedy f_C (α=0.1)")
    ax_c.axhline(90.9, color=CORAL, linestyle=":", linewidth=1.1, alpha=0.8, label=r"$\varepsilon$-greedy f_C (α=0.5)")
    ax_c.axvline(beta_m, color=INK, linestyle="--", linewidth=0.95)
    ax_c.text(beta_m + 0.3, 76.0,
              f"Matched β = {beta_m:.2f}\n(plateau P(D)=0.5%)\nSpan = 0.00 pp\nfor ALL β ∈ [0.5, 15]",
              fontsize=8.0, color=INK,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f6f8fa", ec="#d8e0e8", lw=0.6))
    ax_c.set_ylim(45, 102)
    ax_c.set_xlabel("Boltzmann inverse temperature β")
    ax_c.set_ylabel("Mean cooperation f_C (%)")
    ax_c.set_title("c  Boltzmann / Softmax exploration freeze (zero drops)", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_c.yaxis.grid(True, color=GRID, linewidth=0.65)
    ax_c.legend(loc="center left", bbox_to_anchor=(0.01, 0.65), fontsize=7.6)

    # Panel d: Epsilon scan T(epsilon) on log-log axes (global-sync branch)
    ax_d = fig.add_subplot(gs[1, 1])
    eps_seed = pd.read_csv(RESULTS_DIR / "epsilon_scan_per_seed.csv")
    eps_styles = [
        ((0.1, 0.996), BLUE, "o", "α=0.1, γ=0.996 (high-γ)"),
        ((0.5, 0.996), CORAL, "s", "α=0.5, γ=0.996 (high-γ)"),
        ((0.2, 0.99),  PURPLE, "^", "α=0.2, γ=0.99 (crossover)"),
        ((0.1, 0.95),  OCHRE, "D", "α=0.1, γ=0.95 (mid-high)"),
        ((0.3, 0.7),   TEAL, "v", "α=0.3, γ=0.70 (low-γ)"),
        ((0.3, 0.0),   INK, "P", "α=0.3, γ=0.00 (myopic)"),
    ]
    for (a_v, g_v), col, mk, lbl in eps_styles:
        sub_s = eps_seed[
            (eps_seed["alpha"] == a_v) & (eps_seed["gamma"] == g_v)
            & (eps_seed["near_periodic"]) & (eps_seed["window_check"])
        ].copy()
        plateau = 1.0 - 0.5 * sub_s["epsilon"]
        sync_s = sub_s[sub_s["cooperation_max"] >= plateau - 0.015]
        agg = sync_s.groupby("epsilon", sort=True)["median_gap_rounds"].median()
        if len(agg):
            ax_d.plot(agg.index, agg.values, marker=mk, markersize=5.2,
                      color=col, linewidth=1.4, label=lbl)
    # Reference slope T ~ eps^-1
    e_ref = np.array([0.0025, 0.035])
    ax_d.plot(e_ref, 22.0 / e_ref, color=MUTED, linestyle="--", linewidth=0.9)
    ax_d.text(0.0032, 22.0 / 0.0032 * 1.18, r"$T \propto \varepsilon^{-1}$", fontsize=8.5, color=MUTED)
    ax_d.set_xscale("log")
    ax_d.set_yscale("log")
    ax_d.set_xlabel("Exploration rate ε")
    ax_d.set_ylabel("Median oscillation period T (rounds)")
    ax_d.set_title("d  Period scaling with exploration rate ε", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_d.grid(True, which="major", color=GRID, linewidth=0.65)
    ax_d.legend(loc="lower left", fontsize=7.6)

    add_header(
        fig,
        "Causal ablations confirm stale-Q_D hysteresis and spatial contagion",
        r"3 seeds per condition at $L=50,\ r_{\max}=8,\ c=1$; fixed healthy environment ($n \equiv 1$) for all ablations except baseline",
        left=0.065,
    )
    add_footer(fig, [
        "Counterfactual updates (updating both Q_C and Q_D every step) and Boltzmann/Softmax exploration eliminate the stale-Q_D refractory loop.",
        "In panel d, low-γ points obey T ∝ ε⁻¹ (governed by τ_D = 2/(εα)), whereas high-γ points cross over to τ_C = [(1−ε/2)α(1−γ)]⁻¹ as ε increases.",
    ], left=0.065)
    save_figure(fig, RESULTS_DIR, "fig_p0_2_causal_ablations")


def fig_analytical_scaling_theory() -> None:
    apply_style()
    ref = pd.read_csv(REF_SUMMARY)
    fits = pd.read_csv(RESULTS_DIR / "scaling_fit_summary.csv").set_index("analysis")
    master = pd.read_csv(RESULTS_DIR / "period_scaling_master_table.csv")
    eff_map = pd.read_csv(RESULTS_DIR / "effective_model_phase_map.csv")
    eff_tr = np.load(HERE / "effective_model_traces.npz", allow_pickle=False)

    fig = plt.figure(figsize=(13.8, 8.6), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.080, right=0.965, bottom=0.115, top=0.855, wspace=0.25, hspace=0.36)

    # Panel a: Instability boundary in (1 - gamma, alpha) log-log space
    ax_a = fig.add_subplot(gs[0, 0])
    x_om = 1.0 - ref["gamma"].to_numpy()
    y_a = ref["alpha"].to_numpy()
    stable = ref["drops_per_100k"] <= 0.05
    irreg = (ref["drops_per_100k"] > 0.05) & (ref["checked_periodic_seeds"] == 0)
    per = ref["checked_periodic_seeds"] > 0

    ax_a.scatter(x_om[stable], y_a[stable], s=42, marker="o", facecolors="#eef2f6",
                 edgecolors=SLATE, linewidths=0.8, label="Steady cooperation")
    ax_a.scatter(x_om[irreg], y_a[irreg], s=48, marker="s", color=OCHRE,
                 edgecolors="white", linewidths=0.4, label="Irregular drops")
    ax_a.scatter(x_om[per], y_a[per], s=56, marker="D", color=CORAL,
                 edgecolors="white", linewidths=0.4, label="Near-periodic")

    # Analytical iso-eta boundary (critical alpha/(1-gamma) from bootstrapping noise)
    ratio_c = np.sqrt(
        float(fits.loc["instability_onset_bootstrapping_alpha_le_0.1", "param_3_value"])
        * float(fits.loc["instability_onset_bootstrapping_alpha_le_0.1", "param_4_value"])
    )
    om_line = np.logspace(-3.1, -0.3, 120)
    a_line = ratio_c * om_line
    mask_line = (a_line >= 0.018) & (a_line <= 1.2)
    ax_a.plot(om_line[mask_line], a_line[mask_line], color=INK, linestyle="--", linewidth=1.3,
              label=rf"$\alpha/(1-\gamma) \approx {ratio_c:.2f}$ ($\eta_c$)")
    # Crossover line 1 - gamma* = (eps/2)/(1-eps/2)
    om_cross = 1.0 - float(crossover_gamma(EPSILON))
    ax_a.axvline(om_cross, color=BLUE, linestyle=":", linewidth=1.2,
                 label=rf"$\lambda_C = \lambda_D$ ($1-\gamma^*={om_cross:.4f}$)")

    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.invert_xaxis()
    ax_a.set_xlim(1.3, 7e-4)
    ax_a.set_ylim(0.018, 1.35)
    ax_a.set_xlabel(r"Effective discount decay $1 - \gamma$ (far-sighted $\rightarrow$)")
    ax_a.set_ylabel("Learning rate α")
    ax_a.set_title("a  Phase boundary & bootstrapping scaling", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_a.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_a.legend(loc="lower left", fontsize=7.4, frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dde3e9")

    # Panel b: U-shaped period T(gamma) with theoretical two-timescale master curve
    ax_b = fig.add_subplot(gs[0, 1])
    c_d = float(fits.loc["unified_two_timescale_master_law", "param_1_value"])
    c_c = float(fits.loc["unified_two_timescale_master_law", "param_2_value"])
    q0 = float(fits.loc["unified_two_timescale_master_law", "param_3_value"])
    k_s = float(fits.loc["unified_two_timescale_master_law", "param_4_value"])

    g_dense = 1.0 - np.logspace(0.0, -3.0, 200)
    for a_v, col, mk in ((0.05, PURPLE, "s"), (0.1, BLUE, "o"), (0.2, TEAL, "^"), (0.3, OCHRE, "D"), (0.5, CORAL, "v")):
        sub = master[(master["alpha"] == a_v) & (np.isclose(master["epsilon"], EPSILON))].sort_values("gamma")
        if len(sub):
            x_s = -np.log10(1.0 - sub["gamma"])
            ax_b.scatter(x_s, sub["period"], s=34, marker=mk, color=col, zorder=4, label=f"α = {a_v:g}")
            ts_d = timescales(a_v, g_dense, EPSILON)
            sig_d = bootstrapping_q_std(a_v, g_dense, EPSILON, R_MAX, COST)
            d_pi = payoff_gap(R_MAX, COST)
            log_c = np.log(1.0 + q0 / ((1.0 - g_dense) * (d_pi + k_s * sig_d)))
            log_d = np.log(1.0 + (4.0 * d_pi) / (d_pi + k_s * sig_d))
            t_th = c_d * ts_d["tau_d"] * log_d + c_c * ts_d["tau_c"] * log_c
            valid_g = g_dense >= sub["gamma"].min() - 0.02
            ax_b.plot(-np.log10(1.0 - g_dense[valid_g]), t_th[valid_g], color=col, linewidth=1.15, alpha=0.8)
    ax_b.axvline(-np.log10(om_cross), color=INK, linestyle=":", linewidth=1.1)
    ax_b.text(-np.log10(om_cross) - 0.08, 1.3e5, r"$\gamma^* = 0.995$", ha="right", fontsize=8.0, color=INK)
    g_ticks = [0.0, 0.5, 0.85, 0.95, 0.99, 0.996, 0.999]
    ax_b.set_xticks([-np.log10(1.0 - g) for g in g_ticks], [f"{g:g}" for g in g_ticks], fontsize=8.0)
    ax_b.set_yscale("log")
    ax_b.set_xlabel("Discount factor γ")
    ax_b.set_ylabel("Synchronized period T (rounds)")
    ax_b.set_title("b  U-shaped period & two-timescale crossover", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_b.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_b.legend(loc="upper left", fontsize=7.8, ncols=2)

    # Panel c: Master collapse T_theory vs T_sim across ALL (alpha, gamma, eps)
    ax_c = fig.add_subplot(gs[1, 0])
    hi_mask = master["rate_ratio"] < 0.7      # tau_C dominated
    cr_mask = (master["rate_ratio"] >= 0.7) & (master["rate_ratio"] <= 3.0)
    lo_mask = master["rate_ratio"] > 3.0      # tau_D dominated

    lo_t = 0.7 * min(master["period"].min(), master["period_theory"].min())
    hi_t = 1.4 * max(master["period"].max(), master["period_theory"].max())
    ax_c.plot([lo_t, hi_t], [lo_t, hi_t], color=INK, linestyle="--", linewidth=1.0, zorder=1)
    ax_c.fill_between([lo_t, hi_t], [lo_t * 0.8, hi_t * 0.8], [lo_t * 1.2, hi_t * 1.2],
                      color=GRID, alpha=0.65, label="±20% band")
    ax_c.scatter(master.loc[hi_mask, "period_theory"], master.loc[hi_mask, "period"],
                 s=36, color=CORAL, marker="o", edgecolors="white", linewidths=0.4, label=r"High-$\gamma$ ($\tau_C$ dom.)", zorder=4)
    ax_c.scatter(master.loc[cr_mask, "period_theory"], master.loc[cr_mask, "period"],
                 s=38, color=PURPLE, marker="^", edgecolors="white", linewidths=0.4, label=r"Crossover ($\tau_C \sim \tau_D$)", zorder=4)
    ax_c.scatter(master.loc[lo_mask, "period_theory"], master.loc[lo_mask, "period"],
                 s=36, color=TEAL, marker="s", edgecolors="white", linewidths=0.4, label=r"Low-$\gamma$ ($\tau_D$ dom.)", zorder=4)
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xlim(lo_t, hi_t)
    ax_c.set_ylim(lo_t, hi_t)
    r2_m = float(fits.loc["unified_two_timescale_master_law", "r2_log"])
    mape_m = 100.0 * float(fits.loc["unified_two_timescale_master_law", "mape"])
    ax_c.text(0.05, 0.81, f"n = {len(master)} (α, γ, ε) states\n" + r"$R^2_{\log} = $" + f"{r2_m:.4f}\nMAPE = {mape_m:.1f}%",
              transform=ax_c.transAxes, fontsize=8.2, color=INK,
              bbox=dict(boxstyle="round,pad=0.3", fc="#f6f8fa", ec="#d8e0e8", lw=0.6))
    ax_c.set_xlabel(r"Analytical prediction $T_{\mathrm{theory}}(\alpha,\gamma,\varepsilon)$ (rounds)")
    ax_c.set_ylabel(r"Simulated period $T_{\mathrm{sim}}$ (rounds)")
    ax_c.set_title("c  Universal two-timescale period collapse", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_c.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_c.legend(loc="lower right", fontsize=7.6)

    # Panel d: Minimal 3-variable effective model + closed-form two-timescale Q-gap relaxation
    ax_d = fig.add_subplot(gs[1, 1])
    fc_eff = eff_tr["fc_a0.1_g0.996"]
    qc_eff = eff_tr["qc_a0.1_g0.996"]
    qd_eff = eff_tr["qd_a0.1_g0.996"]
    gap_eff = qc_eff - qd_eff
    # Show ~2.5 cycles from the end
    n_show = min(1400, len(fc_eff))
    t_k = np.arange(n_show) * BLOCK / 1_000.0
    gap_slice = np.maximum(0.1, gap_eff[-n_show:])
    fc_slice = 100.0 * fc_eff[-n_show:]

    ax_d.plot(t_k, gap_slice, color=PURPLE, linewidth=1.35, label=r"3-var model $Q_C - Q_D$")
    # Overlay closed-form refractory ODE decay starting right after a peak in Q-gap
    peak_idx = int(np.argmax(gap_slice[: n_show // 2]))
    t_ode = np.arange(0, min(500, n_show - peak_idx)) * BLOCK
    _, _, gap_ode = refractory_gap_trajectory(
        t_ode, alpha=0.1, gamma=0.996, epsilon=EPSILON,
        qc_deficit_0=float(gap_slice[peak_idx]) * 0.25,
        qd_deficit_0=float(gap_slice[peak_idx]) * 1.25,
    )
    ax_d.plot(t_k[peak_idx : peak_idx + len(t_ode)], np.maximum(0.1, gap_ode),
              color=CORAL, linestyle="--", linewidth=1.35, label="Exact 2-mode ODE decay")
    ax_d.set_yscale("log")
    ax_d.set_ylim(0.3, max(300.0, float(gap_slice.max()) * 2.5))
    ax_d.set_xlabel("Late time window (thousands of rounds)")
    ax_d.set_ylabel(r"Q-value gap $Q_C - Q_D$ (log scale)", color=PURPLE)
    ax_d.tick_params(axis="y", colors=PURPLE)
    ax_d.grid(True, which="major", color=GRID, linewidth=0.6)

    ax_d2 = ax_d.twinx()
    ax_d2.spines["top"].set_visible(False)
    ax_d2.spines["right"].set_visible(True)
    ax_d2.spines["right"].set_color(BLUE)
    ax_d2.plot(t_k, fc_slice, color=BLUE, linewidth=1.0, alpha=0.85, label=r"3-var model $f_C$ (%)")
    ax_d2.set_ylabel("Cooperation (%)", color=BLUE)
    ax_d2.tick_params(axis="y", colors=BLUE)
    ax_d2.set_ylim(40, 105)
    ax_d.set_title("d  Minimal 3-variable effective dynamics (α=0.1, γ=0.996)", loc="left", fontsize=10.4, weight="bold", pad=6)

    h1, l1 = ax_d.get_legend_handles_labels()
    h2, l2 = ax_d2.get_legend_handles_labels()
    ax_d.legend(h1 + h2, l1 + l2, loc="lower left", fontsize=7.6)

    add_header(
        fig,
        "Analytical two-timescale scaling theory and 3-variable effective dynamics",
        r"Exact plateau moments ($\Delta\pi=0.60$, $\mathrm{Var}(\pi)=\frac{\varepsilon}{2}(1-\frac{\varepsilon}{2})\frac{36}{625}r_{\max}^2$) and relaxation rates $\lambda_C=(1-\frac{\varepsilon}{2})\alpha(1-\gamma)$, $\lambda_D=\frac{\varepsilon}{2}\alpha$",
        left=0.080,
    )
    add_footer(fig, [
        "Panel b & c fit the 4-parameter master law T = c_d τ_D ln[1 + 4Δπ/(Δπ+k_σ σ_Q)] + c_c τ_C ln[1 + q₀/((1−γ)(Δπ+k_σ σ_Q))] across all global-sync (α, γ, ε) states.",
        "Panel d shows the first-principles 3-variable stochastic effective model reproducing both the O(10²) post-recovery Q-gap overshoot and refractory relaxation.",
    ], left=0.080)
    save_figure(fig, RESULTS_DIR, "fig_p0_3_analytical_scaling_theory")


def main() -> None:
    fig_fixed_env_control()
    fig_causal_ablations()
    fig_analytical_scaling_theory()
    print("Generated all P0-1 figures in", RESULTS_DIR, flush=True)


if __name__ == "__main__":
    main()
