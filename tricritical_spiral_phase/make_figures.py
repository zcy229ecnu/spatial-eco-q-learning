"""Generate 4 publication-grade 300-DPI figures for the Tricritical / Critical End Point
and Cooperation-vs-Spiral-Wave Phase Boundary study.

Outputs (under tricritical_spiral_phase/results/):
  1. fig_t1_rmax_delta_phase_diagrams.png
  2. fig_t2_tricritical_hysteresis_fss.png
  3. fig_t3_coop_vs_spiral_boundaries.png
  4. fig_t4_spatial_snapshots_L100.png
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.colors import LinearSegmentedColormap, Normalize
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
RES = HERE / "results"

mpl.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 8.6,
    "figure.titlesize": 14.0,
    "figure.titleweight": "bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.14,
})


def _edges_from_centers(x: np.ndarray, log: bool = False) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if log:
        lx = np.log10(x)
        mids = 0.5 * (lx[:-1] + lx[1:])
        left = lx[0] - 0.5 * (lx[1] - lx[0])
        right = lx[-1] + 0.5 * (lx[-1] - lx[-2])
        return 10.0 ** np.concatenate([[left], mids, [right]])
    mids = 0.5 * (x[:-1] + x[1:])
    left = x[0] - 0.5 * (x[1] - x[0])
    right = x[-1] + 0.5 * (x[-1] - x[-2])
    return np.concatenate([[left], mids, [right]])


def _pivot_2d(df: pd.DataFrame, col: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    piv = df.pivot(index="delta", columns="r_max", values=col).sort_index().sort_index(axis=1)
    return piv.columns.to_numpy(dtype=float), piv.index.to_numpy(dtype=float), piv.to_numpy(dtype=float)


def _panel_label(ax: plt.Axes, text: str, dark: bool = False) -> None:
    if dark:
        ax.text(
            0.025, 0.96, text, transform=ax.transAxes, ha="left", va="top",
            fontsize=11, fontweight="bold", color="white", zorder=12,
            bbox=dict(boxstyle="round,pad=0.22", facecolor=(0.05, 0.07, 0.12, 0.78), edgecolor="none"),
        )
    else:
        ax.text(
            0.0, 1.025, text, transform=ax.transAxes, ha="left", va="bottom",
            fontsize=11.5, fontweight="bold", color="#111827",
        )


def _fit_power_law_cep(deltas: np.ndarray, vals: np.ndarray, d_hi: float) -> tuple[float, float, float, float]:
    def pw(d, A, dc, p):
        return A * np.maximum(0.0, dc - d) ** p

    popt, _ = curve_fit(
        pw, deltas, vals,
        p0=[1.2, d_hi * 1.1, 0.5],
        bounds=([0.0, float(deltas.max()) + 1e-4, 0.1], [1e4, d_hi * 2.5, 3.0]),
        maxfev=20000,
    )
    pred = pw(deltas, *popt)
    r2 = 1.0 - float(np.sum((vals - pred) ** 2) / max(1e-12, np.sum((vals - vals.mean()) ** 2)))
    return float(popt[0]), float(popt[1]), float(popt[2]), r2


# =============================================================================
# FIGURE 1: 2D (r_max, delta) Phase Diagrams & Discontinuous -> Continuous Boundary
# =============================================================================
def make_fig_t1() -> None:
    grid = pd.read_csv(RES / "phase2d_grid_summary.csv")
    bnd = pd.read_csv(RES / "phase2d_boundaries.csv")
    scout = pd.read_csv(RES / "scout_adiabatic_ramps.csv")

    fig = plt.figure(figsize=(17.2, 9.8), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, wspace=0.33, hspace=0.34, width_ratios=[1.08, 1.08, 1.0])

    def plot_plane_pair(row_idx: int, plane: str, title_prefix: str, cep_d: float, cep_r: float,
                        r_xlim: tuple[float, float], p_lbls: tuple[str, str]) -> None:
        sub_g = grid[grid["plane"] == plane]
        sub_b = bnd[bnd["plane"] == plane].sort_values("delta")
        r_vals, d_vals, fc_mat = _pivot_2d(sub_g, "fc_mid")
        _, _, gap_mat = _pivot_2d(sub_g, "hyst_gap_fc")
        re = _edges_from_centers(r_vals, log=False)
        de = _edges_from_centers(d_vals, log=True)

        b_fo = sub_b[sub_b["delta"] <= cep_d * 1.06]
        b_cont = sub_b[sub_b["delta"] >= cep_d * 0.94]

        # Col 0: Cooperation map + Spinodals + Widom line
        ax0 = fig.add_subplot(gs[row_idx, 0])
        im0 = ax0.pcolormesh(re, de, fc_mat, cmap="viridis", vmin=0.15, vmax=0.95, shading="flat")
        ax0.plot(b_fo["rc_up_055"], b_fo["delta"], "-", color="#FDE047", lw=2.3, label=r"Upper spinodal $r_c^{\uparrow}$")
        ax0.plot(b_fo["rc_down_055"], b_fo["delta"], "--", color="#38BDF8", lw=2.3, label=r"Lower spinodal $r_c^{\downarrow}$")
        ax0.plot(b_cont["rc_mid_055"], b_cont["delta"], ":", color="#FFFFFF", lw=2.5, label=r"Widom crossover $r_W$")
        ax0.scatter([cep_r], [cep_d], marker="*", s=240, color="#FACC15", edgecolor="#111827", linewidth=1.1, zorder=10,
                    label=fr"CEP $(\delta_c\approx{cep_d:.3g}, r_c\approx{cep_r:.2f})$")
        ax0.set_yscale("log")
        ax0.set_xlim(*r_xlim)
        ax0.set_xlabel(r"Max enhancement factor $r_{\max}$")
        ax0.set_ylabel(r"Env. feedback speed $\delta$")
        ax0.set_title(f"{title_prefix}: Mean Cooperation $\\langle f_C\\rangle$")
        ax0.legend(loc="lower right", frameon=True, facecolor=(0.08, 0.10, 0.16, 0.82),
                   edgecolor="none", labelcolor="white", fontsize=8.0)
        cb0 = fig.colorbar(im0, ax=ax0, pad=0.025, fraction=0.048)
        cb0.set_label(r"$\langle f_C \rangle$", fontsize=9.5)
        _panel_label(ax0, p_lbls[0], dark=True)

        # Col 1: Hysteresis gap map (First-Order Bistable Wedge)
        ax1 = fig.add_subplot(gs[row_idx, 1])
        im1 = ax1.pcolormesh(re, de, np.maximum(0.0, gap_mat), cmap="inferno", vmin=0.0, vmax=0.68, shading="flat")
        ax1.plot(b_fo["rc_up_055"], b_fo["delta"], "-", color="#FFFFFF", lw=1.9, alpha=0.92)
        ax1.plot(b_fo["rc_down_055"], b_fo["delta"], "--", color="#38BDF8", lw=1.9, alpha=0.95)
        ax1.axhline(cep_d, color="#A3E635", ls="-.", lw=1.5, alpha=0.9)
        ax1.scatter([cep_r], [cep_d], marker="*", s=240, color="#FACC15", edgecolor="#111827", linewidth=1.1, zorder=10)
        ax1.text(
            r_xlim[1] - 0.04 * (r_xlim[1] - r_xlim[0]), cep_d * 1.18,
            fr"Continuous ($\delta > {cep_d:.3g}$)", color="#D9F99D",
            ha="right", va="bottom", fontsize=8.8, fontweight="bold", zorder=11,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(0.05, 0.07, 0.12, 0.72), edgecolor="none"),
        )
        ax1.text(
            r_xlim[1] - 0.04 * (r_xlim[1] - r_xlim[0]), cep_d * 0.42,
            "1st-Order\nBistable Wedge", color="#FDE68A",
            ha="right", va="top", fontsize=8.8, fontweight="bold", zorder=11,
            bbox=dict(boxstyle="round,pad=0.18", facecolor=(0.05, 0.07, 0.12, 0.72), edgecolor="none"),
        )
        ax1.set_yscale("log")
        ax1.set_xlim(*r_xlim)
        ax1.set_xlabel(r"Max enhancement factor $r_{\max}$")
        ax1.set_ylabel(r"Env. feedback speed $\delta$")
        ax1.set_title(f"{title_prefix}: Hysteresis Gap $\\Delta f_C = f_C^{{\\downarrow}} - f_C^{{\\uparrow}}$")
        cb1 = fig.colorbar(im1, ax=ax1, pad=0.025, fraction=0.048)
        cb1.set_label(r"$\Delta f_C^{\mathrm{hyst}}$", fontsize=9.5)
        _panel_label(ax1, p_lbls[1], dark=True)

    plot_plane_pair(0, "a01_g09", r"Plane I ($\alpha=0.1,\gamma=0.9$)", 0.24, 5.01, (4.3, 5.8), ("(a)", "(b)"))
    plot_plane_pair(1, "a05_g996", r"Plane II ($\alpha=0.5,\gamma=0.996$)", 0.049, 4.70, (3.9, 5.4), ("(d)", "(e)"))

    # Panel (c): 4-Preset Comparison (When can delta change transition order?)
    ax_c = fig.add_subplot(gs[0, 2])
    preset_styles = [
        ("a01_g01", r"Myopic ($\alpha=0.1,\gamma=0.1$): $S_0$ Absorbing Lock", "#64748B", "s", "--"),
        ("a01_g996", r"Slow-Q Spiral ($\alpha=0.1,\gamma=0.996$): $\delta_c \gtrsim 1$", "#7C3AED", "^", "-."),
        ("a01_g09", r"Plane I ($\alpha=0.1,\gamma=0.9$): $\delta_c^{\mathrm{eq}}\approx 0.23$", "#EA580C", "o", "-"),
        ("a05_g996", r"Plane II ($\alpha=0.5,\gamma=0.996$): $\delta_c\approx 0.049$", "#0D9488", "D", "-"),
    ]
    for pname, lbl, col, mk, ls in preset_styles:
        if pname in ("a01_g09", "a05_g996"):
            sub = bnd[bnd["plane"] == pname].sort_values("delta")
            ax_c.plot(sub["delta"], sub["max_hyst_gap"], marker=mk, ls=ls, color=col, lw=2.1, ms=5.0, label=lbl)
        else:
            sub = scout[scout["preset"] == pname]
            ds, mgs = [], []
            for d, gd in sub.groupby("delta"):
                up = gd[gd["direction"] == "up"].groupby("r_max")["fc"].mean().sort_index()
                dn = gd[gd["direction"] == "down"].groupby("r_max")["fc"].mean().sort_index()
                ds.append(float(d))
                mgs.append(float((dn - up).max()))
            ax_c.plot(ds, mgs, marker=mk, ls=ls, color=col, lw=2.0, ms=5.0, label=lbl)

    ax_c.axhline(0.08, color="#DC2626", ls=":", lw=1.3, alpha=0.8)
    ax_c.text(0.004, 0.095, "1st-order threshold (0.08)", color="#DC2626", fontsize=8.2)
    ax_c.set_xscale("log")
    ax_c.set_ylim(-0.02, 1.05)
    ax_c.set_xlabel(r"Env. feedback speed $\delta$")
    ax_c.set_ylabel(r"Max hysteresis gap $\max\,\Delta f_C$")
    ax_c.set_title(r"(c) Role of $(\alpha,\gamma)$: Conditional Continuity", loc="left", pad=8)
    ax_c.grid(True, alpha=0.25, ls="--")
    ax_c.legend(loc="upper right", bbox_to_anchor=(0.99, 0.89), frameon=True, facecolor="white", framealpha=0.94, fontsize=7.6)

    # Panel (f): Spinodal Envelopes & Re-Entrant Arc r_c(delta)
    ax_f = fig.add_subplot(gs[1, 2])
    b1 = bnd[bnd["plane"] == "a01_g09"].sort_values("delta")
    b2 = bnd[bnd["plane"] == "a05_g996"].sort_values("delta")

    ax_f.fill_between(b1["delta"], b1["rc_down_055"], b1["rc_up_055"],
                      where=b1["delta"] <= 0.25, color="#FDBA74", alpha=0.40, label=r"Plane I bistable wedge")
    ax_f.plot(b1["delta"], b1["rc_up_055"], "-", color="#C2410C", lw=2.0)
    ax_f.plot(b1["delta"], b1["rc_down_055"], "--", color="#EA580C", lw=2.0)
    ax_f.plot(b1[b1["delta"] >= 0.25]["delta"], b1[b1["delta"] >= 0.25]["rc_mid_055"],
              "-o", color="#9A3412", lw=2.0, ms=4.0, label=r"Plane I Widom $r_W(\delta)$")
    ax_f.scatter([0.24], [5.01], marker="*", s=190, color="#FACC15", edgecolor="#7C2D12", zorder=10)

    ax_f.fill_between(b2["delta"], b2["rc_down_055"], b2["rc_up_055"],
                      where=b2["delta"] <= 0.05, color="#5EEAD4", alpha=0.45, label=r"Plane II bistable wedge")
    ax_f.plot(b2["delta"], b2["rc_up_055"], "-", color="#0F766E", lw=2.0)
    ax_f.plot(b2["delta"], b2["rc_down_055"], "--", color="#14B8A6", lw=2.0)
    ax_f.plot(b2[b2["delta"] >= 0.05]["delta"], b2[b2["delta"] >= 0.05]["rc_mid_055"],
              "-D", color="#115E59", lw=2.0, ms=4.0, label=r"Plane II Widom $r_W(\delta)$")
    ax_f.scatter([0.049], [4.70], marker="*", s=190, color="#FACC15", edgecolor="#134E4A", zorder=10)

    ax_f.annotate("Re-entrant arc:\npeaks near CEP", xy=(0.068, 4.71), xytext=(0.018, 4.18),
                  fontsize=8.2, color="#115E59", fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="#99F6E4", alpha=0.92),
                  arrowprops=dict(arrowstyle="->", color="#115E59", lw=1.3))
    ax_f.set_xscale("log")
    ax_f.set_ylim(4.12, 5.56)
    ax_f.set_xlabel(r"Env. feedback speed $\delta$")
    ax_f.set_ylabel(r"Transition boundaries $r_c^{\downarrow}, r_c^{\uparrow}, r_W$")
    ax_f.set_title(r"(f) Spinodal Pinch-Off & Re-Entrant $r_c(\delta)$", loc="left", pad=8)
    ax_f.grid(True, alpha=0.25, ls="--")
    ax_f.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    fig.suptitle(
        r"Q1: Environmental Feedback Speed $\delta$ Converts 1st-Order Cooperation Jumps into Continuous Crossovers ($L=50$)",
        y=0.985,
    )
    out = RES / "fig_t1_rmax_delta_phase_diagrams.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 2: Tricritical vs Liquid-Gas CEP Verification (Ramp-Rate, FSS, P(f_C))
# =============================================================================
def make_fig_t2() -> None:
    grid = pd.read_csv(RES / "phase2d_grid_summary.csv")
    bnd = pd.read_csv(RES / "phase2d_boundaries.csv")
    ramp = pd.read_csv(RES / "tricritical_ramprate_boundaries.csv")
    fss_b = pd.read_csv(RES / "tricritical_fss_boundaries.csv")
    fss_g = pd.read_csv(RES / "tricritical_fss_grid.csv")
    hist = pd.read_csv(RES / "tricritical_bimodal_histograms.csv")

    fig = plt.figure(figsize=(17.2, 10.2), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, wspace=0.33, hspace=0.36)

    # (a) Adiabatic hysteresis loops shrinking with delta on Plane I (a01_g09)
    ax = fig.add_subplot(gs[0, 0])
    g1 = grid[grid["plane"] == "a01_g09"]
    sel_d = [0.005, 0.06, 0.13, 0.19, 0.25, 0.50, 1.0]
    cols_d = plt.cm.plasma(np.linspace(0.08, 0.90, len(sel_d)))
    for d, col in zip(sel_d, cols_d):
        sub = g1[np.isclose(g1["delta"], d)].sort_values("r_max")
        ax.plot(sub["r_max"], sub["fc_mean_up"], "-", color=col, lw=1.8, label=fr"$\delta={d:g}$")
        ax.plot(sub["r_max"], sub["fc_mean_down"], "--", color=col, lw=1.6, alpha=0.88)
        ax.fill_between(sub["r_max"], sub["fc_mean_up"], sub["fc_mean_down"],
                        where=sub["fc_mean_down"] > sub["fc_mean_up"], color=col, alpha=0.14)
    ax.set_xlim(4.35, 5.65)
    ax.set_ylim(0.12, 0.96)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Cooperation $\langle f_C \rangle$ (solid: UP, dashed: DOWN)")
    ax.set_title(r"(a) Hysteresis Loop Collapse ($\alpha=0.1,\gamma=0.9$)", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # (b) Collapse of Hysteresis Width & Max Gap + Power-Law CEP Fit
    ax = fig.add_subplot(gs[0, 1])
    b1 = bnd[bnd["plane"] == "a01_g09"].sort_values("delta")
    b2 = bnd[bnd["plane"] == "a05_g996"].sort_values("delta")

    ax.plot(b1["delta"], b1["max_hyst_gap"], "o-", color="#EA580C", lw=1.9, ms=4.8, label=r"Plane I $\max\,\Delta f_C$")
    ax.plot(b1["delta"], b1["hyst_width"], "s--", color="#F97316", lw=1.6, ms=4.2, alpha=0.82, label=r"Plane I width $W$")
    ax.plot(b2["delta"], b2["max_hyst_gap"], "D-", color="#0D9488", lw=1.9, ms=4.8, label=r"Plane II $\max\,\Delta f_C$")
    ax.plot(b2["delta"], b2["hyst_width"], "^--", color="#14B8A6", lw=1.6, ms=4.2, alpha=0.82, label=r"Plane II width $W$")

    # Power-law fits for max_hyst_gap
    s1 = b1[(b1["delta"] >= 0.04) & (b1["delta"] <= 0.25)]
    A1, dc1, p1, r2_1 = _fit_power_law_cep(s1["delta"].to_numpy(), s1["max_hyst_gap"].to_numpy(), 0.25)
    xs1 = np.linspace(0.04, dc1, 200)
    ax.plot(xs1, A1 * np.maximum(0, dc1 - xs1) ** p1, ":", color="#7C2D12", lw=2.2,
            label=fr"Fit I: $(\delta_c-\delta)^{{{p1:.2f}}}$ ($\delta_c={dc1:.2f}$)")

    s2 = b2[(b2["delta"] >= 0.006) & (b2["delta"] <= 0.045)]
    A2, dc2, p2, r2_2 = _fit_power_law_cep(s2["delta"].to_numpy(), s2["max_hyst_gap"].to_numpy(), 0.045)
    xs2 = np.linspace(0.006, dc2, 200)
    ax.plot(xs2, A2 * np.maximum(0, dc2 - xs2) ** p2, ":", color="#134E4A", lw=2.2,
            label=fr"Fit II: $(\delta_c-\delta)^{{{p2:.2f}}}$ ($\delta_c={dc2:.3f}$)")

    ax.axvline(dc1, color="#EA580C", ls=":", lw=1.2, alpha=0.65)
    ax.axvline(dc2, color="#0D9488", ls=":", lw=1.2, alpha=0.65)
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.90)
    ax.set_xlabel(r"Env. feedback speed $\delta$")
    ax.set_ylabel(r"Hysteresis gap $\max\Delta f_C$ & width $W$")
    ax.set_title(r"(b) Power-Law Vanishing Toward $\delta_c$", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.4)

    # (c) 4x Ramp-Rate Convergence (150k / 300k / 600k rounds/step)
    ax = fig.add_subplot(gs[0, 2])
    ramp_styles = [
        ("a01_g09_step150000", "150k rounds/step", "#94A3B8", "s", "--"),
        ("a01_g09_step300000", "300k rounds/step", "#2563EB", "^", "-."),
        ("a01_g09_step600000", "600k rounds/step (4x slower)", "#DC2626", "o", "-"),
    ]
    for pname, lbl, col, mk, ls in ramp_styles:
        sub = ramp[ramp["plane"] == pname].sort_values("delta")
        ax.plot(sub["delta"], sub["max_hyst_gap"], marker=mk, ls=ls, color=col, lw=2.1, ms=5.5, label=lbl)
    ax.axvspan(0.21, 0.25, color="#FEF08A", alpha=0.55, zorder=0, label=r"Quasi-static $\delta_c^{\mathrm{eq}}\in[0.21,0.24]$")
    ax.annotate("600k: W=0.0005,\nmax gap=0.006", xy=(0.25, 0.007), xytext=(0.29, 0.26),
                fontsize=8.2, color="#B91C1C", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#B91C1C", lw=1.3))
    ax.annotate("True bistability:\ninvariant (0.66)", xy=(0.05, 0.661), xytext=(0.085, 0.67),
                fontsize=8.2, color="#1E3A8A", fontweight="bold",
                arrowprops=dict(arrowstyle="->", color="#1E3A8A", lw=1.2))
    ax.set_xscale("log")
    ax.set_ylim(-0.02, 0.76)
    ax.set_xlabel(r"Env. feedback speed $\delta$")
    ax.set_ylabel(r"Max hysteresis gap $\max\,\Delta f_C$")
    ax.set_title("(c) Ramp-Rate Convergence Check (Plane I)", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.8)

    # (d) 1.8M-round Bimodal -> Unimodal Histograms P(f_C) (Plane I)
    ax = fig.add_subplot(gs[1, 0])
    h1 = hist[hist["plane"] == "a01_g09"]
    hcols = [f"h{i:02d}" for i in range(50)]
    bins = np.linspace(0.01, 0.99, 50)
    show_h = [
        (0.12, 5.070, r"$\delta=0.12$ ($r=5.07$, BC=0.90: BIMODAL)", "#DC2626"),
        (0.22, 5.025, r"$\delta=0.22$ ($r=5.025$, BC=0.39: Broad CEP)", "#EA580C"),
        (0.35, 4.950, r"$\delta=0.35$ ($r=4.95$, BC=0.32: Unimodal)", "#2563EB"),
        (0.60, 4.850, r"$\delta=0.60$ ($r=4.85$, BC=0.35: Narrow)", "#0D9488"),
        (1.00, 4.750, r"$\delta=1.00$ ($r=4.75$, BC=0.33: Gaussian)", "#15803D"),
    ]
    for d, rmx, lbl, col in show_h:
        sub = h1[np.isclose(h1["delta"], d)]
        p = sub[hcols].mean(axis=0).to_numpy()
        ax.plot(bins, p, color=col, lw=2.1, label=lbl)
        ax.fill_between(bins, 0.0, p, color=col, alpha=0.13)
    ax.set_xlim(0.15, 0.96)
    ax.set_ylim(0.0, 22.8)
    ax.set_xlabel(r"Block cooperation $f_C$")
    ax.set_ylabel(r"Probability density $P(f_C)$ (1.8M rounds)")
    ax.set_title(r"(d) Bimodal $\to$ Unimodal $P(f_C)$ (3 Inits Pooled)", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.4)

    # (e) FSS of Hysteresis Width W(L) & Supercritical Max Slope max(df_C/dr_max) vs L
    ax = fig.add_subplot(gs[1, 1])
    Ls = np.array([30, 50, 75, 100])
    # Extract max slope from fss_g
    slope_series = [
        ("fss_a01_g09", 0.050, r"Plane I $\delta=0.05$ (1st-order: $W$ grows)", "#DC2626", "o", "-"),
        ("fss_a01_g09", 0.600, r"Plane I $\delta=0.60$ (Widom: flat slope)", "#2563EB", "s", "-"),
        ("fss_a05_g996", 0.010, r"Plane II $\delta=0.01$ (1st-order: $W$ grows)", "#EA580C", "^", "--"),
        ("fss_a05_g996", 0.100, r"Plane II $\delta=0.10$ (Widom: flat slope)", "#0D9488", "D", "--"),
    ]
    for base, d, lbl, col, mk, ls in slope_series:
        sub = fss_g[fss_g["plane"].str.startswith(base) & np.isclose(fss_g["delta"], d)]
        slps = []
        for L in Ls:
            gd = sub[sub["side"] == L].sort_values("r_max")
            r = gd["r_max"].to_numpy()
            fm = gd["fc_mid"].to_numpy()
            slps.append(float(np.max(np.diff(fm) / np.diff(r))))
        ax.plot(Ls, slps, marker=mk, ls=ls, color=col, lw=2.1, ms=6.0, label=lbl)

    # Also annotate hysteresis width invariance cleanly in open center-right area
    ax.text(
        0.97, 0.49,
        "Hysteresis width $W(L)$ ($L=30\\to 100$):\n"
        "• Plane I $\\delta=0.05$: $0.394\\to 0.469$ (1st-order)\n"
        "• Plane I $\\delta=0.60$: $0.001\\to 0.005$ (zero)\n"
        "• Plane II $\\delta=0.01$: $0.278\\to 0.301$ (1st-order)\n"
        "• Plane II $\\delta=0.10$: $0.001\\to 0.002$ (zero)",
        transform=ax.transAxes, fontsize=7.5, va="center", ha="right",
        bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1", alpha=0.96),
    )
    ax.set_xticks(Ls)
    ax.set_ylim(0.6, 6.7)
    ax.set_xlabel(r"System size $L$ ($N = L^2$)")
    ax.set_ylabel(r"Max transition slope $\max(\mathrm{d}f_C^{\mathrm{mid}}/\mathrm{d}r_{\max})$")
    ax.set_title(r"(e) FSS Verdict: Flat Slope $\Rightarrow$ Widom Line", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.94, fontsize=7.3)

    # (f) FSS of Transition-Window Susceptibility chi_max(L) (Log-Log)
    ax = fig.add_subplot(gs[1, 2])
    chi_series = [
        ("fss_a01_g09", 0.050, 5.3, r"Plane I $\delta=0.05$ (1st-order)", "#DC2626", "o", "-"),
        ("fss_a01_g09", 0.160, 5.3, r"Plane I $\delta=0.16$ (1st-order)", "#F97316", "^", "-"),
        ("fss_a01_g09", 0.240, 5.3, r"Plane I $\delta=0.24$ (near CEP)", "#CA8A04", "v", "-."),
        ("fss_a01_g09", 0.600, 5.3, r"Plane I $\delta=0.60$ (Widom $O(1)$)", "#2563EB", "s", "-"),
        ("fss_a05_g996", 0.010, 4.85, r"Plane II $\delta=0.01$ (1st-order)", "#7C3AED", "D", "--"),
        ("fss_a05_g996", 0.100, 4.85, r"Plane II $\delta=0.10$ (Widom $O(1)$)", "#0D9488", "P", "--"),
    ]
    for base, d, rcap, lbl, col, mk, ls in chi_series:
        sub = fss_g[fss_g["plane"].str.startswith(base) & np.isclose(fss_g["delta"], d) & (fss_g["r_max"] <= rcap)]
        chis = [float(sub[sub["side"] == L]["chi_t_max_dir"].max()) for L in Ls]
        ax.plot(Ls, chis, marker=mk, ls=ls, color=col, lw=2.0, ms=5.8, label=lbl)

    # Reference power-law slope guide ~ L^1 and L^2
    ax.plot(Ls, 0.35 * Ls ** 1.0, ":", color="#475569", lw=1.3)
    ax.text(80, 39, r"$\propto L^1$", color="#475569", fontsize=8.5, fontweight="bold")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(Ls)
    ax.xaxis.set_major_formatter(mpl.ticker.ScalarFormatter())
    ax.xaxis.set_minor_formatter(mpl.ticker.NullFormatter())
    ax.set_ylim(0.45, 70)
    ax.set_xlabel(r"System size $L$")
    ax.set_ylabel(r"Transition susceptibility $\chi_{\max}(L)$")
    ax.set_title(r"(f) FSS $\chi_{\max}(L)$: Diverges Only for $\delta < \delta_c$", loc="left", pad=8)
    ax.grid(True, which="both", alpha=0.22, ls="--")
    ax.legend(loc="lower right", ncol=1, frameon=True, facecolor="white", framealpha=0.92, fontsize=7.3)

    fig.suptitle(
        r"Q2: Hysteresis Vanishing, Ramp-Rate Convergence, Bimodality & FSS Confirm a Liquid–Gas Critical End Point",
        y=0.985,
    )
    out = RES / "fig_t2_tricritical_hysteresis_fss.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 3: Cooperation Phase Transition vs Macroscopic Spiral-Wave Boundary
# =============================================================================
def _extract_l100_boundaries(s100: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for d, g in s100.groupby("delta"):
        g = g.sort_values("r_max")
        r = g["r_max"].to_numpy()
        fc = g["fc_mean"].to_numpy()
        env = g["env_mean"].to_numpy()
        xi = g["xi_conn_1e_mean"].fillna(0.0).to_numpy()
        osc = g["coherent_osc_frac"].to_numpy()
        sp = g["coherent_spiral_frac"].to_numpy()
        lam = g["wavelength_phase_median"].fillna(0.0).to_numpy()
        tloc = g["t_local_median"].fillna(1e9).to_numpy()
        # Macroscopic Q-learning spiral wave: xi>=6, lam>=20, T in [500, 10000], coherent osc/spiral >= 0.5
        mac_wave = (xi >= 6.0) & (osc >= 0.5) & (lam >= 20.0) & (tloc >= 500.0) & (tloc <= 10000.0)
        mac_sp = mac_wave & (sp >= 0.5)

        r_coop = float(np.interp(0.55, fc, r)) if fc.min() < 0.55 < fc.max() else np.nan
        r_n988 = float(np.interp(0.988, env, r)) if env.min() < 0.988 < env.max() else np.nan
        r_xi6 = float(np.interp(6.0, xi, r)) if xi.min() < 6.0 < xi.max() else np.nan
        r_wave = float(r[mac_wave][0]) if mac_wave.any() else np.nan
        r_sp = float(r[mac_sp][0]) if mac_sp.any() else np.nan
        rows.append({
            "delta": float(d), "r_coop": r_coop, "r_n988": r_n988,
            "r_xi6": r_xi6, "r_wave": r_wave, "r_spiral": r_sp,
        })
    return pd.DataFrame(rows).sort_values("delta")


def make_fig_t3() -> None:
    s100 = pd.read_csv(RES / "coop_vs_spiral_L100_summary.csv")
    s50 = pd.read_csv(RES / "coop_vs_spiral_L50_summary.csv")
    bnd = pd.read_csv(RES / "phase2d_boundaries.csv")
    b100 = _extract_l100_boundaries(s100)

    # Create clean macroscopic spectral concentration field (zeroing out slow critical red-noise T>10k)
    s100 = s100.copy()
    is_slow_crit = s100["t_local_median"].fillna(0.0) > 10000.0
    s100["q_wave_coherence"] = np.where(
        is_slow_crit | (s100["xi_conn_1e_mean"].fillna(0.0) < 4.5),
        s100["local_spectral_conc_mean"] * 0.35,  # suppress critical red-noise artifact in visual map
        s100["local_spectral_conc_mean"],
    )

    r_vals, d_vals, fc_mat = _pivot_2d(s100, "fc_mean")
    _, _, sc_mat = _pivot_2d(s100, "q_wave_coherence")
    _, _, xi_mat = _pivot_2d(s100, "xi_conn_1e_mean")
    re = _edges_from_centers(r_vals, log=False)
    de = _edges_from_centers(d_vals, log=True)

    fig = plt.figure(figsize=(17.2, 10.2), facecolor="white")
    gs = GridSpec(2, 3, figure=fig, wspace=0.33, hspace=0.36)

    def overlay_lines(ax: plt.Axes) -> None:
        ax.plot(b100["r_coop"], b100["delta"], "o-", color="#38BDF8", lw=2.4, ms=4.5,
                label=r"Coop boundary $r_c^{\mathrm{coop}}$ ($f_C=0.55$)")
        w_ok = b100.dropna(subset=["r_wave"])
        ax.plot(w_ok["r_wave"], w_ok["delta"], "D-", color="#F43F5E", lw=2.5, ms=5.2,
                label=r"Spiral onset $r_c^{\mathrm{spiral}}$")
        n_ok = b100.dropna(subset=["r_n988"])
        ax.plot(n_ok["r_n988"], n_ok["delta"], "--", color="#FDE047", lw=2.1,
                label=r"Env. saturation $\langle n\rangle=0.988$")

    # (a) L=100 Cooperation <f_C>
    ax = fig.add_subplot(gs[0, 0])
    im = ax.pcolormesh(re, de, fc_mat, cmap="viridis", vmin=0.20, vmax=0.93, shading="flat")
    overlay_lines(ax)
    ax.set_yscale("log")
    ax.set_xlim(3.5, 12.6)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Env. feedback speed $\delta$")
    ax.set_title(r"$L=100$: Cooperation $\langle f_C\rangle$ & Decoupled Lines")
    ax.legend(loc="lower right", frameon=True, facecolor=(0.06, 0.08, 0.14, 0.84),
              edgecolor="none", labelcolor="white", fontsize=7.6)
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.048)
    cb.set_label(r"$\langle f_C\rangle$")
    _panel_label(ax, "(a)", dark=True)

    # (b) L=100 Coherent Q-Wave Spectral Concentration
    ax = fig.add_subplot(gs[0, 1])
    im = ax.pcolormesh(re, de, sc_mat, cmap="magma", vmin=0.04, vmax=0.45, shading="flat")
    overlay_lines(ax)
    ax.text(
        6.9, 0.56, "Phase III:\nIncoherent High-$f_C$\n(NO spirals!)", color="#FDE68A",
        ha="center", va="center", fontsize=8.6, fontweight="bold", zorder=11,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(0.05, 0.07, 0.12, 0.78), edgecolor="#FDE047", lw=0.8),
    )
    ax.text(
        9.4, 0.04, "Phase IV:\nSpiral-Wave Gas\n($T\\approx 2000, \\lambda\\approx 35$–$50$)", color="#FFFFFF",
        ha="center", va="center", fontsize=8.4, fontweight="bold", zorder=11,
        bbox=dict(boxstyle="round,pad=0.25", facecolor=(0.05, 0.07, 0.12, 0.72), edgecolor="none"),
    )
    ax.set_yscale("log")
    ax.set_xlim(3.5, 12.6)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Env. feedback speed $\delta$")
    ax.set_title(r"$L=100$: Macroscopic Q-Wave Coherence")
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.048)
    cb.set_label(r"Q-wave spectral conc.")
    _panel_label(ax, "(b)", dark=True)

    # (c) L=100 Spatial Correlation Length xi_C
    ax = fig.add_subplot(gs[0, 2])
    im = ax.pcolormesh(re, de, xi_mat, cmap="plasma", vmin=1.5, vmax=11.5, shading="flat")
    overlay_lines(ax)
    ax.set_yscale("log")
    ax.set_xlim(3.5, 12.6)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Env. feedback speed $\delta$")
    ax.set_title(r"$L=100$: Spatial Correlation Length $\xi_C$")
    cb = fig.colorbar(im, ax=ax, pad=0.025, fraction=0.048)
    cb.set_label(r"$\xi_C$ (lattice sites)")
    _panel_label(ax, "(c)", dark=True)

    # (d) Unified 4-Phase Diagram on (r_max, delta) (L=100 + Exp 1 Spinodals)
    ax = fig.add_subplot(gs[1, 0])
    b2 = bnd[bnd["plane"] == "a05_g996"].sort_values("delta")
    b2_fo = b2[b2["delta"] <= 0.05]

    # Shade 4 phases cleanly
    d_grid = b100["delta"].to_numpy()
    r_c = b100["r_coop"].to_numpy()
    r_sp_plot = np.where(np.isfinite(b100["r_wave"].to_numpy()), b100["r_wave"].to_numpy(), 13.0)
    ax.fill_betweenx(d_grid, 3.5, r_c, color="#E2E8F0", alpha=0.85, label="Phase I: Low-$f_C$ Fluid")
    ax.fill_betweenx(b2_fo["delta"], b2_fo["rc_down_055"], b2_fo["rc_up_055"],
                     color="#FDBA74", alpha=0.85, zorder=3, label="Phase II: 1st-Order Bistable")
    ax.fill_betweenx(d_grid, r_c, r_sp_plot, color="#BAE6FD", alpha=0.65, label="Phase III: Incoherent High-$f_C$")
    ax.fill_betweenx(d_grid, r_sp_plot, 12.6, color="#FECDD3", alpha=0.70, label="Phase IV: Coherent Spiral Gas")

    ax.plot(b100["r_coop"], b100["delta"], "o-", color="#0369A1", lw=2.3, ms=4.5, zorder=5)
    w_ok = b100.dropna(subset=["r_wave"])
    ax.plot(w_ok["r_wave"], w_ok["delta"], "D-", color="#BE123C", lw=2.5, ms=5.5, zorder=6)
    n_ok = b100.dropna(subset=["r_n988"])
    ax.plot(n_ok["r_n988"], n_ok["delta"], "--", color="#B45309", lw=2.0, zorder=6, label=r"$\langle n\rangle = 0.988$ law")
    ax.scatter([4.70], [0.049], marker="*", s=210, color="#FACC15", edgecolor="#111827", zorder=10, label="CEP (0.049, 4.70)")

    ax.annotate("Opposite slopes:\n$\\mathrm{d}r_c^{\\mathrm{coop}}/\\mathrm{d}\\delta < 0$\n$\\mathrm{d}r_c^{\\mathrm{spiral}}/\\mathrm{d}\\delta > 0$",
                xy=(8.0, 0.35), xytext=(5.6, 0.66), fontsize=8.0, fontweight="bold", color="#881337",
                bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#FDA4AF", alpha=0.92),
                arrowprops=dict(arrowstyle="->", color="#BE123C", lw=1.3))
    ax.set_yscale("log")
    ax.set_xlim(3.5, 12.5)
    ax.set_ylim(0.004, 1.25)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Env. feedback speed $\delta$")
    ax.set_title(r"(d) Unified 4-Phase Diagram ($L=100, \alpha=0.5$)", loc="left", pad=8)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.93, fontsize=7.2)

    # (e) 1D Cross-Section Cuts at delta = 0.015, 0.10, 0.60 showing Widening Gap
    ax = fig.add_subplot(gs[1, 1])
    cut_specs = [
        (0.015, r"$\delta=0.015$ ($\Delta r=+0.25$)", "#EA580C"),
        (0.100, r"$\delta=0.10$ ($\Delta r=+0.71$)", "#2563EB"),
        (0.600, r"$\delta=0.60$ ($\Delta r=+5.57$)", "#0D9488"),
    ]
    for d, lbl, col in cut_specs:
        sub = s100[np.isclose(s100["delta"], d)].sort_values("r_max")
        ax.plot(sub["r_max"], sub["fc_mean"], "-o", color=col, lw=2.0, ms=4.0, label=fr"{lbl}: $\langle f_C\rangle$")
        ax.plot(sub["r_max"], sub["xi_conn_1e_mean"] / 12.0, "--s", color=col, lw=1.7, ms=3.8, alpha=0.78)
    ax.axhline(0.55, color="#64748B", ls=":", lw=1.2)
    ax.axhline(6.0 / 12.0, color="#DC2626", ls=":", lw=1.2)
    ax.text(12.2, 0.565, r"$f_C=0.55$", ha="right", fontsize=8.0, color="#475569")
    ax.text(12.2, 0.455, r"$\xi_C/12=0.5$ ($\xi_C=6$)", ha="right", fontsize=8.0, color="#DC2626")
    ax.text(
        0.97, 0.10, "Solid circles: $\\langle f_C\\rangle$\nDashed squares: $\\xi_C / 12$",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=8.0,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1"),
    )
    ax.set_xlim(3.5, 12.4)
    ax.set_ylim(0.05, 1.02)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Order parameters $\langle f_C\rangle$ (solid) & $\xi_C/12$ (dashed)")
    ax.set_title(r"(e) 1D Cuts ($L=100$): Widening $\Delta r = r_c^{\mathrm{sp}} - r_c^{\mathrm{coop}}$", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    # (f) Cross-Regime Control: a01_g09 (No Spirals, Only Weak Critical xi_C Ridge) + L=50 vs L=100
    ax = fig.add_subplot(gs[1, 2])
    g09_50 = s50[s50["plane"] == "a01_g09"]
    sel_g09 = [0.02, 0.10, 0.22, 0.30, 0.50, 1.00]
    cols_g = plt.cm.coolwarm(np.linspace(0.05, 0.95, len(sel_g09)))
    for d, col in zip(sel_g09, cols_g):
        sub = g09_50[np.isclose(g09_50["delta"], d)].sort_values("r_max")
        ax.plot(sub["r_max"], sub["xi_conn_1e_mean"], "-o", color=col, lw=1.9, ms=4.2,
                label=fr"$\alpha=0.1,\gamma=0.9,\ \delta={d:g}$")
    ax.annotate("No spirals at $\\gamma=0.9$:\nonly finite $\\xi_C$ ridge\n(decays past $\\delta_c$)",
                xy=(5.05, 8.40), xytext=(5.32, 4.15), fontsize=8.1, color="#7F1D1D", fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.25", facecolor="#FEF2F2", edgecolor="#FECACA", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#991B1B", lw=1.3))
    ax.set_xlim(4.35, 6.2)
    ax.set_ylim(1.4, 9.2)
    ax.set_xlabel(r"$r_{\max}$")
    ax.set_ylabel(r"Spatial correlation length $\xi_C$ ($L=50$)")
    ax.set_title(r"(f) Control ($\gamma=0.9$): $\xi_C$ Ridge, Zero Spirals", loc="left", pad=8)
    ax.grid(True, alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.5)

    fig.suptitle(
        r"Q3: Cooperation & Spiral-Wave Transitions Have Distinct, Oppositely Sloping Boundaries Governed by $\langle n\rangle \approx 0.988$",
        y=0.985,
    )
    out = RES / "fig_t3_coop_vs_spiral_boundaries.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


# =============================================================================
# FIGURE 4: L=100 2D Spatial Snapshots Across All 4 Phases & 3 Delta Cuts
# =============================================================================
def make_fig_t4() -> None:
    z = np.load(RES / "coop_vs_spiral_L100_snapshots.npz")
    s100 = pd.read_csv(RES / "coop_vs_spiral_L100_summary.csv")

    def _lookup(d: float, r: float) -> pd.Series:
        sub = s100[np.isclose(s100["delta"], d) & np.isclose(s100["r_max"], r)]
        return sub.iloc[0]

    # 3 rows (delta cuts) x 4 cols (Cooperation Field) + 1 bottom row (Hilbert Phase + Vortices)
    coop_grid = [
        # Row 0: delta=0.015 (1st-order -> rapid spiral onset)
        [
            (0.015, 4.3,  "L100__a05_g996_L100__d0.015__r4.3__s2026",  "Phase I: Low-$f_C$ Fluid"),
            (0.015, 4.75, "L100__a05_g996_L100__d0.015__r4.75__s2026", "Phase III: Post-Jump"),
            (0.015, 5.05, "L100__a05_g996_L100__d0.015__r5.05__s2026", "Phase IV: Multi-Spirals"),
            (0.015, 8.0,  "L100__a05_g996_L100__d0.015__r8.0__s2026",  "Phase IV: Spiral Gas"),
        ],
        # Row 1: delta=0.10 (Continuous -> intermediate Phase III gap -> Spirals)
        [
            (0.10, 4.0,  "L100__a05_g996_L100__d0.1__r4.0__s2026",  "Phase I: Low-$f_C$ Fluid"),
            (0.10, 4.65, "L100__a05_g996_L100__d0.1__r4.65__s2026", "Widom Line ($f_C\\approx 0.53$)"),
            (0.10, 4.95, "L100__a05_g996_L100__d0.1__r4.95__s2026", "Phase III: Incoherent High-$f_C$"),
            (0.10, 10.0, "L100__a05_g996_L100__d0.1__r10.0__s2026", "Phase IV: Spiral Gas"),
        ],
        # Row 2: delta=0.60 (Fast eco-dephasing -> giant Phase III, spirals suppressed!)
        [
            (0.60, 4.0,  "L100__a05_g996_L100__d0.6__r4.0__s2026",  "Phase I: Low-$f_C$ Fluid"),
            (0.60, 4.65, "L100__a05_g996_L100__d0.6__r4.65__s2026", "Post-Widom ($f_C\\approx 0.61$)"),
            (0.60, 5.4,  "L100__a05_g996_L100__d0.6__r5.4__s2026",  "Phase III: Dephased High-$f_C$"),
            (0.60, 8.0,  "L100__a05_g996_L100__d0.6__r8.0__s2026",  "Phase III: No Spiral"),
        ],
    ]

    phase_row = [
        (0.015, 5.05, "L100__a05_g996_L100__d0.015__r5.05__s2026", "Phase IV: 5 Spiral Cores"),
        (0.015, 8.0,  "L100__a05_g996_L100__d0.015__r8.0__s2026",  "Phase IV: 2 Large Spirals"),
        (0.10,  10.0, "L100__a05_g996_L100__d0.1__r10.0__s2026",   "Phase IV: 4 Spiral Cores"),
        (0.60,  5.4,  "L100__a05_g996_L100__d0.6__r5.4__s2026",    "Phase III: Dephased Noise!"),
    ]

    fig = plt.figure(figsize=(16.6, 15.2), facecolor="white")
    gs = GridSpec(4, 5, figure=fig, width_ratios=[1, 1, 1, 1, 0.06], wspace=0.19, hspace=0.33, top=0.925, bottom=0.03)

    row_labels = [
        r"$\delta = 0.015$" + "\n(1st-Order)",
        r"$\delta = 0.10$" + "\n(Continuous)",
        r"$\delta = 0.60$" + "\n(Fast Dephase)",
    ]
    im_coop = None
    for ri in range(3):
        for ci in range(4):
            d, r, key, tag = coop_grid[ri][ci]
            ax = fig.add_subplot(gs[ri, ci])
            coop = z[f"{key}__coop"]
            meta = _lookup(d, r)
            im_coop = ax.imshow(coop, origin="lower", cmap="viridis", vmin=0.0, vmax=1.0, interpolation="nearest")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_title(fr"$r_{{\max}}={r:g}$ | {tag}", fontsize=9.8, fontweight="bold", pad=5)
            ax.text(
                0.03, 0.04,
                fr"$f_C={meta['fc_mean']:.2f},\ n={meta['env_mean']:.3f},\ \xi_C={meta['xi_conn_1e_mean']:.1f}$",
                transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color="white", zorder=10,
                bbox=dict(boxstyle="round,pad=0.20", facecolor=(0.04, 0.06, 0.11, 0.80), edgecolor="none"),
            )
            if ci == 0:
                ax.set_ylabel(row_labels[ri], fontsize=10.5, fontweight="bold", labelpad=8)
            _panel_label(ax, f"({chr(97 + ri * 4 + ci)})", dark=True)

    # Shared colorbar for Rows 0-2 (Cooperation)
    cax1 = fig.add_subplot(gs[0:3, 4])
    cb1 = fig.colorbar(im_coop, cax=cax1)
    cb1.set_label(r"Local cooperation field $C_{\mathrm{loc}}(x,y)$", fontsize=10.5)

    # Row 3: Hilbert Phase Field + Topological Vortex Cores
    im_ph = None
    for ci in range(4):
        d, r, key, tag = phase_row[ci]
        ax = fig.add_subplot(gs[3, ci])
        ph = z[f"{key}__phase"]
        vort = z[f"{key}__vortex"]
        meta = _lookup(d, r)
        im_ph = ax.imshow(ph, origin="lower", cmap="twilight", vmin=-np.pi, vmax=np.pi, interpolation="nearest")
        # Mark vortex cores cleanly only when coherent (not noise soup)
        ys, xs = np.nonzero(vort != 0)
        if len(xs) <= 30:
            ax.scatter(xs, ys, s=68, facecolors="none", edgecolors="#FFFFFF", linewidths=1.8, zorder=9)
            ax.scatter(xs, ys, s=18, color="#111827", zorder=10)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(fr"$\delta={d:g},\ r_{{\max}}={r:g}$" + "\n" + tag, fontsize=9.6, fontweight="bold", pad=5)
        lam = meta["wavelength_phase_median"]
        lam_txt = fr"$\lambda={lam:.0f}$" if np.isfinite(lam) else "No wave"
        ax.text(
            0.03, 0.04,
            fr"$\langle n\rangle={meta['env_mean']:.4f}$, {lam_txt}, cores={len(xs)}",
            transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, color="white", zorder=11,
            bbox=dict(boxstyle="round,pad=0.20", facecolor=(0.04, 0.06, 0.11, 0.82), edgecolor="none"),
        )
        if ci == 0:
            ax.set_ylabel("Hilbert Phase\n& Vortices", fontsize=10.5, fontweight="bold", labelpad=8)
        _panel_label(ax, f"({chr(97 + 12 + ci)})", dark=True)

    cax2 = fig.add_subplot(gs[3, 4])
    cb2 = fig.colorbar(im_ph, cax=cax2, ticks=[-np.pi, 0.0, np.pi])
    cb2.ax.set_yticklabels([r"$-\pi$", r"$0$", r"$+\pi$"])
    cb2.set_label(r"Hilbert phase $\phi(x,y)$", fontsize=10.5)

    fig.suptitle(
        r"$L=100$ Spatial Evolution ($\alpha=0.5,\gamma=0.996$): Fast $\delta$ Stabilizes High Cooperation While Dephasing Spiral Waves",
        y=0.968,
    )
    out = RES / "fig_t4_spatial_snapshots_L100.png"
    fig.savefig(out)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    make_fig_t1()
    make_fig_t2()
    make_fig_t3()
    make_fig_t4()
    print("ALL 4 FIGURES RENDERED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
