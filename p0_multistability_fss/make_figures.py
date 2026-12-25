"""Generate publication-grade figures for P0-2: High-gamma Multistability & Finite-Size Scaling."""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_eco_pgg import (
    BLOCK,
    SIDE,
    local_field,
    narrow_band,
    one_cycle_phase,
    phase_metrics,
)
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
RESULTS_DIR = HERE / "results"
REF_SUMMARY = ROOT / "reference" / "parameter_summary.csv"

CLASS_STYLE = {
    "global_sync":          (BLUE,   "Global sync"),
    "planar_wave":          (TEAL,   "Planar traveling wave"),
    "spiral_subharmonic":   (CORAL,  "Spiral (subharmonic)"),
    "spiral_or_defect_wave":(CORAL,  "Spiral / defect wave"),
    "antiphase_domains":    (PURPLE, "Antiphase domains"),
    "mixed_multidomain":    (OCHRE,  "Multi-domain / mixed"),
    "desync_turbulence":    (SLATE,  "Desync turbulence"),
}


def fig_multistability_ensembles() -> None:
    apply_style()
    per_seed = pd.read_csv(RESULTS_DIR / "multistability_per_seed.csv")
    corrected = pd.read_csv(RESULTS_DIR / "multistability_corrected_summary.csv")
    ref = pd.read_csv(REF_SUMMARY)

    fig = plt.figure(figsize=(14.0, 8.8), facecolor="white")
    gs = fig.add_gridspec(2, 2, left=0.115, right=0.965, bottom=0.110, top=0.810, wspace=0.25, hspace=0.38)

    # Panel a: Stacked bar chart of attractor fractions across 15 seeds
    ax_a = fig.add_subplot(gs[0, 0])
    groups = (
        per_seed.groupby(["delta", "alpha", "gamma"], sort=True)
        .size()
        .reset_index()[["delta", "alpha", "gamma"]]
    )
    # Put baseline (delta=0.1) first, then fixed_env (delta=0.0)
    groups = groups.sort_values(["delta", "gamma", "alpha"], ascending=[False, True, True]).reset_index(drop=True)
    y_labels = [
        f"({r.alpha:g}, {r.gamma:g})" + (" [δ=0]" if r.delta == 0.0 else "")
        for r in groups.itertuples()
    ]
    present_classes = [c for c in CLASS_STYLE if c in set(per_seed["attractor_class"])]
    left_acc = np.zeros(len(groups))
    for cls in present_classes:
        col, lbl = CLASS_STYLE[cls]
        counts = []
        for r in groups.itertuples():
            sub = per_seed[(per_seed["delta"] == r.delta) & (per_seed["alpha"] == r.alpha) & (per_seed["gamma"] == r.gamma)]
            counts.append(int((sub["attractor_class"] == cls).sum()))
        arr = np.asarray(counts, dtype=float)
        ax_a.barh(np.arange(len(groups)), arr, left=left_acc, height=0.68, color=col, edgecolor="white", linewidth=0.5, label=lbl)
        left_acc += arr
    ax_a.set_yticks(np.arange(len(groups)), y_labels, fontsize=8.3)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0, 15.5)
    ax_a.set_xticks([0, 3, 6, 9, 12, 15])
    ax_a.set_xlabel("Number of seeds (out of 15)")
    ax_a.set_title("a  Attractor distribution across 15 seeds", loc="left", fontsize=10.4, weight="bold", pad=32)
    ax_a.xaxis.grid(True, color=GRID, linewidth=0.6)
    ax_a.set_axisbelow(True)
    ax_a.legend(loc="lower left", bbox_to_anchor=(-0.02, 1.005), ncols=2, fontsize=7.6, columnspacing=1.0, handlelength=1.2)

    # Panel b: All 105 baseline seeds in (coherence R, span pp)
    ax_b = fig.add_subplot(gs[0, 1])
    base = per_seed[per_seed["delta"] > 0.0].copy()
    for cls in present_classes:
        sub = base[base["attractor_class"] == cls]
        if len(sub):
            col, lbl = CLASS_STYLE[cls]
            ax_b.scatter(
                sub["coherence_median"], 100.0 * sub["cooperation_span"],
                s=34, color=col, alpha=0.85, edgecolors="white", linewidths=0.4, label=f"{lbl} (n={len(sub)})",
            )
    ax_b.axvline(0.75, color=MUTED, linestyle="--", linewidth=0.85)
    ax_b.set_xlim(-0.02, 1.03)
    ax_b.set_ylim(-1, 48)
    ax_b.set_xlabel("Median Kuramoto phase coherence R")
    ax_b.set_ylabel("Global fluctuation span P95 − P5 (pp)")
    ax_b.set_title("b  Attractor separation in (R, span) space", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_b.grid(True, color=GRID, linewidth=0.6)
    ax_b.legend(loc="upper left", fontsize=7.6)

    # Panel c: Global vs local single-site periods at gamma = 0.999
    ax_c = fig.add_subplot(gs[1, 0])
    g999 = base[base["gamma"] == 0.999]
    sync_g = g999[g999["attractor_class"] == "global_sync"].groupby("alpha")["median_gap_rounds"].median()
    non_g_glob = g999[g999["attractor_class"] != "global_sync"].groupby("alpha")["median_gap_rounds"].median()
    non_g_loc = g999[g999["attractor_class"] != "global_sync"].groupby("alpha")["t_local_rounds"].median()

    ax_c.plot(sync_g.index, sync_g.values, marker="o", markersize=5.5, color=BLUE, linewidth=1.5,
              label=r"Global-sync branch ($T_{\mathrm{global}} \approx T_{\mathrm{local}}$)")
    if len(non_g_glob):
        ax_c.plot(non_g_glob.index, non_g_glob.values, marker="s", markersize=5.5, color=CORAL, linewidth=1.4,
                  label=r"Non-sync branch: global $T_{\mathrm{global}}$")
    if len(non_g_loc):
        ax_c.plot(non_g_loc.index, non_g_loc.values, marker="^", markersize=5.5, color=TEAL, linestyle="--", linewidth=1.4,
                  label=r"Non-sync branch: local site $T_{\mathrm{local}}$")
    ax_c.set_xscale("log")
    ax_c.set_yscale("log")
    ax_c.set_xticks(sorted(g999["alpha"].unique()), [f"{a:g}" for a in sorted(g999["alpha"].unique())])
    ax_c.set_xlabel("Learning rate α (at γ = 0.999)")
    ax_c.set_ylabel("Median period (rounds)")
    ax_c.set_title("c  Global vs local period across coexisting branches", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_c.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_c.legend(loc="upper right", fontsize=7.6)

    # Panel d: Corrected (unmixed) vs naive span along gamma
    ax_d = fig.add_subplot(gs[1, 1])
    g_show = [0.95, 0.975, 0.99, 0.996, 0.999]
    x_show = -np.log10(1.0 - np.array(g_show))
    corr_idx = corrected.set_index(["alpha", "gamma"])
    for a_v, col in ((0.05, PURPLE), (0.1, BLUE), (0.2, TEAL), (0.5, CORAL)):
        sub = ref[(ref["alpha"] == a_v) & (ref["gamma"].isin(g_show))].sort_values("gamma")
        xs = -np.log10(1.0 - sub["gamma"].to_numpy())
        naive_y = 100.0 * sub["span_mean"].to_numpy()
        sync_y = naive_y.copy()
        non_x, non_y = [], []
        for idx_g, g_v in enumerate(sub["gamma"]):
            if (a_v, g_v) in corr_idx.index:
                row = corr_idx.loc[(a_v, g_v)]
                if np.isfinite(row["sync_mean_span"]):
                    sync_y[idx_g] = 100.0 * float(row["sync_mean_span"])
                if np.isfinite(row["nonsync_mean_span"]):
                    non_x.append(xs[idx_g])
                    non_y.append(100.0 * float(row["nonsync_mean_span"]))
        ax_d.plot(xs, naive_y, color=col, linestyle=":", linewidth=1.1, alpha=0.65)
        ax_d.plot(xs, sync_y, color=col, marker="o", markersize=4.5, linewidth=1.5, label=f"α = {a_v:g} (sync)")
        if non_x:
            ax_d.scatter(non_x, non_y, s=42, facecolors="white", edgecolors=col, linewidths=1.4, zorder=5)
    ax_d.set_xticks(x_show, [f"{g:g}" for g in g_show], fontsize=8.3)
    ax_d.set_ylim(-1, 49)
    ax_d.set_xlabel("Discount factor γ")
    ax_d.set_ylabel("Fluctuation span P95 − P5 (pp)")
    ax_d.set_title("d  Branch-decomposed span removes γ=0.999 mixing artifact", loc="left", fontsize=10.4, weight="bold", pad=6)
    ax_d.grid(True, color=GRID, linewidth=0.6)
    h, l = ax_d.get_legend_handles_labels()
    h.extend([
        Line2D([], [], color=INK, linestyle=":", linewidth=1.2, label="Naive 3-seed mean"),
        Line2D([], [], marker="o", linestyle="none", markerfacecolor="white", markeredgecolor=INK, markersize=5.5, label="Non-sync branch"),
    ])
    ax_d.legend(handles=h, loc="upper left", fontsize=7.4, ncols=2)

    add_header(
        fig,
        "High-γ multistability splits trajectories into synchronized and spatial-wave attractors",
        r"15 independent random seeds (2026–2040) per setting at $L=50,\ \varepsilon=0.01,\ r_{\min}=4,\ r_{\max}=8$",
        left=0.075,
    )
    add_footer(fig, [
        "Panel a includes δ = 0, n ≡ 1 fixed-environment controls at (0.1, 0.999) and (0.5, 0.999), confirming multistability is intrinsic to Q-learning.",
        "Panel d resolves the apparent dip in reference/fig01 panel b at γ = 0.999: separating branches shows global-sync span saturates monotonically at ~43–44 pp.",
    ], left=0.075)
    save_figure(fig, RESULTS_DIR, "fig_p0_4_multistability_ensembles")


def fig_multistability_spatial_patterns() -> None:
    apply_style()
    per_seed = pd.read_csv(RESULTS_DIR / "multistability_per_seed.csv")
    ex = np.load(HERE / "multistability_exemplars.npz", allow_pickle=False)

    # Pick up to 4 informative exemplars across distinct attractor classes
    avail_tags = sorted({k.split("__", 1)[1] for k in ex.files if k.startswith("counts__")})
    preferred_patterns = [
        ("a0.1_g0.999_", "global_sync"),
        ("a0.1_g0.999_", None),  # any non-sync at (0.1, 0.999)
        ("a0.5_g0.999_", None),  # any non-sync at (0.5, 0.999)
        ("a0.7_g0.996_", None),  # any non-sync at (0.7, 0.996)
    ]
    chosen_tags = []
    for prefix, wanted_cls in preferred_patterns:
        matches = [t for t in avail_tags if t.startswith(prefix)]
        if wanted_cls is not None:
            cand = [t for t in matches if t.endswith(wanted_cls)]
        else:
            cand = [t for t in matches if not t.endswith("global_sync")]
        if cand:
            chosen_tags.append(cand[0])
    # Fallback to fill up to 4 if fewer found
    for t in avail_tags:
        if len(chosen_tags) >= 4:
            break
        if t not in chosen_tags:
            chosen_tags.append(t)

    n_rows = len(chosen_tags)
    fig, axes = plt.subplots(n_rows, 4, figsize=(14.0, 2.75 * n_rows + 1.85), facecolor="white")
    if n_rows == 1:
        axes = axes[None, :]
    fig.subplots_adjust(left=0.075, right=0.965, bottom=0.145, top=0.865, wspace=0.22, hspace=0.45)

    col_titles = ("Late cooperation trajectory", "Local cooperation snapshot", "Spatial phase φ(x, y)", "Space-time kymograph (1D slice)")
    c_im = p_im = None

    for row, tag in enumerate(chosen_tags):
        # Parse tag: a{alpha}_g{gamma}_s{seed}_{cls}
        parts = tag.split("_")
        a_val = float(parts[0][1:])
        g_val = float(parts[1][1:])
        s_val = int(parts[2][1:])
        cls_name = "_".join(parts[3:])
        meta = per_seed[
            (per_seed["delta"] > 0.0) & (per_seed["alpha"] == a_val)
            & (per_seed["gamma"] == g_val) & (per_seed["seed"] == s_val)
        ].iloc[0]

        counts = ex[f"counts__{tag}"]
        fc_win = ex[f"fc__{tag}"]
        stride = int(ex[f"stride__{tag}"][0])
        dt_rounds = stride * BLOCK
        field = local_field(counts, SIDE, BLOCK, sigma=1.0)

        # Col 0: Global cooperation time series
        ax0 = axes[row, 0]
        t_k = np.arange(len(fc_win)) * dt_rounds / 1_000.0
        col_line = CLASS_STYLE.get(cls_name, (BLUE, cls_name))[0]
        ax0.plot(t_k, 100.0 * fc_win, color=col_line, linewidth=1.0)
        ax0.set_xlim(0, t_k[-1])
        ax0.set_ylim(50, 102)
        ax0.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax0.set_ylabel("f_C (%)", fontsize=8.3)
        if row == n_rows - 1:
            ax0.set_xlabel("Window time (k rounds)", fontsize=8.3)
        lbl_nice = CLASS_STYLE.get(cls_name, (BLUE, cls_name))[1]
        tg_str = "flat" if float(meta["cooperation_span"]) < 0.05 else f"{meta['median_gap_rounds']/1e3:.1f}k"
        ax0.set_title(
            f"α={a_val:g}, γ={g_val:g} (s{s_val}) · {lbl_nice}\n"
            f"span={100*meta['cooperation_span']:.1f}pp, T_g={tg_str}, T_loc={meta['t_local_rounds']/1e3:.1f}k",
            loc="left", fontsize=7.9, weight="bold", pad=4,
        )

        # Col 1: 2D local cooperation snapshot at deepest trough in window
        ax1 = axes[row, 1]
        trough_i = int(np.argmin(fc_win))
        c_im = ax1.imshow(field[trough_i], origin="lower", interpolation="nearest", cmap=COOP_CMAP, vmin=0.0, vmax=1.0)
        ax1.set(xticks=[], yticks=[])
        ax1.set_title(f"Snapshot at min f_C = {100*fc_win[trough_i]:.1f}%", fontsize=8.1, pad=4)

        # Col 2: Spatial phase map over one local cycle around midpoint
        ax2 = axes[row, 2]
        t_loc = float(meta["t_local_rounds"]) if np.isfinite(meta["t_local_rounds"]) else float(meta["median_gap_rounds"])
        cyc_frames = max(6, min(len(field), int(round(t_loc / dt_rounds))))
        mid = len(field) // 2
        lo = max(0, mid - cyc_frames // 2)
        hi = min(len(field), lo + cyc_frames)
        cmap_val = one_cycle_phase(field[lo:hi])
        phase, rel_phase, charged, good_cells, reliable = phase_metrics(cmap_val)
        p_im = ax2.imshow(np.rad2deg(rel_phase), origin="lower", interpolation="nearest", cmap="twilight", vmin=-180, vmax=180)
        # Overlay detected plaquette phase singularities (vortex/spiral tips)
        v_mask = (charged & good_cells) if (charged & good_cells).any() else (charged & (float(meta["qualified_windings_median"]) >= 1.0))
        vy, vx = np.nonzero(v_mask)
        if len(vx):
            ax2.scatter(vx, vy, s=34, facecolors="none", edgecolors="#ffe135", linewidths=1.35, zorder=5)
        ax2.set(xticks=[], yticks=[])
        ax2.set_title(
            f"R={meta['coherence_median']:.2f} · cores={meta['qualified_windings_median']:.1f} · "
            f"W=({int(meta['cycle_torus_wx'])},{int(meta['cycle_torus_wy'])})",
            fontsize=8.0, pad=4,
        )

        # Col 3: Space-time kymograph along wave propagation axis
        ax3 = axes[row, 3]
        wy_abs = abs(int(meta["cycle_torus_wy"]))
        wx_abs = abs(int(meta["cycle_torus_wx"]))
        if wy_abs > wx_abs:
            kymo = field[:, :, SIDE // 2].T  # shape (y, time)
            slice_lbl, y_lbl = f"x={SIDE//2}", "y (site)"
        else:
            kymo = field[:, SIDE // 2, :].T  # shape (x, time)
            slice_lbl, y_lbl = f"y={SIDE//2}", "x (site)"
        ax3.imshow(
            kymo, origin="lower", aspect="auto", interpolation="nearest",
            cmap=COOP_CMAP, vmin=0.0, vmax=1.0, extent=[0, t_k[-1], 0, SIDE],
        )
        ax3.set_ylabel(y_lbl, fontsize=8.2)
        if row == n_rows - 1:
            ax3.set_xlabel("Window time (k rounds)", fontsize=8.3)
        ax3.set_title(f"1D slice ({slice_lbl}) · ξ={meta['xi_1e']:.1f} sites", fontsize=8.0, pad=4)

    for col, title in enumerate(col_titles):
        box = axes[0, col].get_position()
        fig.text((box.x0 + box.x1) / 2.0, 0.900, title, ha="center", fontsize=10.0, weight="bold", color=INK)

    if c_im is not None and p_im is not None:
        b1 = axes[-1, 1].get_position()
        cax1 = fig.add_axes([b1.x0, 0.082, b1.width, 0.012])
        cb1 = fig.colorbar(c_im, cax=cax1, orientation="horizontal", ticks=[0, 0.5, 1])
        cb1.set_label("Local cooperation", fontsize=7.8, labelpad=1)
        cb1.ax.tick_params(labelsize=7.5)
        b2 = axes[-1, 2].get_position()
        cax2 = fig.add_axes([b2.x0, 0.082, b2.width, 0.012])
        cb2 = fig.colorbar(p_im, cax=cax2, orientation="horizontal", ticks=[-180, -90, 0, 90, 180])
        cb2.set_label("Relative phase (deg)", fontsize=7.8, labelpad=1)
        cb2.ax.tick_params(labelsize=7.5)

    add_header(
        fig,
        "2D spatial structure of coexisting high-γ attractors",
        r"Directly replayed 50-round local cooperation fields ($\sigma=1$ Gaussian smoothing, $L=50$, $\delta=0.1$)",
        left=0.075,
    )
    add_footer(fig, [
        "Yellow circles in phase maps mark plaquette phase singularities (|w|=1 vortex/spiral cores); W=(W_x, W_y) gives torus winding numbers.",
        "Kymographs along a 1D cross-section (y=25 or x=25) directly distinguish flat global flashes, spiral arms, and diagonal traveling waves.",
    ], left=0.075)
    save_figure(fig, RESULTS_DIR, "fig_p0_5_multistability_spatial_patterns")


def fig_finite_size_scaling() -> None:
    apply_style()
    summary = pd.read_csv(RESULTS_DIR / "fss_summary.csv")
    corr = pd.read_csv(RESULTS_DIR / "fss_spatial_autocorrelation.csv")
    snaps = np.load(HERE / "fss_snapshots.npz", allow_pickle=False)

    styles = [
        ((0.1, 0.996, 0.1), BLUE,   "o", "-",  "α=0.1, γ=0.996 (δ=0.1)"),
        ((0.5, 0.996, 0.1), CORAL,  "s", "-",  "α=0.5, γ=0.996 (δ=0.1)"),
        ((0.1, 0.99,  0.1), PURPLE, "^", "-",  "α=0.1, γ=0.99  (δ=0.1)"),
        ((0.3, 0.0,   0.1), TEAL,   "D", "-",  "α=0.3, γ=0.0   (δ=0.1)"),
        ((0.5, 0.996, 0.0), OCHRE,  "x", "--", "α=0.5, γ=0.996 (δ=0, n≡1)"),
    ]

    fig = plt.figure(figsize=(14.4, 8.7), facecolor="white")
    gs_top = fig.add_gridspec(1, 3, left=0.065, right=0.970, bottom=0.535, top=0.855, wspace=0.25)
    gs_bot = fig.add_gridspec(1, 4, left=0.065, right=0.925, bottom=0.115, top=0.425, wspace=0.14)

    # Panel a: Global sigma_global vs L (log-log) with exact L^-1 reference slope
    ax_a = fig.add_subplot(gs_top[0, 0])
    for (a_v, g_v, d_v), col, mk, ls, lbl in styles:
        sub = summary[(summary["alpha"] == a_v) & (summary["gamma"] == g_v) & (np.isclose(summary["delta"], d_v))].sort_values("L")
        if len(sub):
            y_val = 100.0 * sub["sigma_global_mean"].to_numpy()
            y_sd = 100.0 * sub["sigma_global_sd"].fillna(0.0).to_numpy()
            y_lo = np.minimum(y_sd, 0.65 * y_val)
            ax_a.errorbar(
                sub["L"], y_val, yerr=[y_lo, y_sd],
                color=col, marker=mk, linestyle=ls, markersize=5.0, linewidth=1.35, capsize=2.5, label=lbl,
            )
    # 1/L reference slope in the asymptotic L >= 100 spiral-gas regime
    l_ref = np.array([95.0, 210.0])
    ax_a.plot(l_ref, 220.0 / l_ref, color=INK, linestyle=":", linewidth=1.2)
    ax_a.text(145.0, 220.0 / 145.0 * 1.18, r"$\propto L^{-1}$", fontsize=8.6, color=INK, weight="bold")
    ax_a.set_xscale("log")
    ax_a.set_yscale("log")
    ax_a.set_xticks([25, 50, 75, 100, 150, 200], ["25", "50", "75", "100", "150", "200"])
    ax_a.xaxis.set_minor_locator(NullLocator())
    ax_a.set_ylim(0.32, 22.0)
    ax_a.set_xlabel("Lattice side L")
    ax_a.set_ylabel(r"Global cooperation SD $\sigma_{\mathrm{global}}$ (pp)")
    ax_a.set_title("a  Macroscopic oscillation amplitude vs L", loc="left", fontsize=10.3, weight="bold", pad=6)
    ax_a.grid(True, which="major", color=GRID, linewidth=0.6)
    ax_a.legend(loc="lower left", fontsize=7.2)

    # Panel b: Synchronization ratio sigma_global / sigma_local AND Kuramoto R(L)
    ax_b = fig.add_subplot(gs_top[0, 1])
    for (a_v, g_v, d_v), col, mk, ls, lbl in styles[:4]:
        sub = summary[(summary["alpha"] == a_v) & (summary["gamma"] == g_v) & (np.isclose(summary["delta"], d_v))].sort_values("L")
        if len(sub):
            ax_b.plot(sub["L"], sub["sync_ratio_mean"], color=col, marker=mk, linestyle="-",
                      markersize=5.0, linewidth=1.4, label=lbl)
            ax_b.plot(sub["L"], sub["coherence_mean"], color=col, marker=mk, linestyle="--",
                      markersize=4.0, linewidth=1.0, alpha=0.65)
    ax_b.set_xscale("log")
    ax_b.set_xticks([25, 50, 75, 100, 150, 200], ["25", "50", "75", "100", "150", "200"])
    ax_b.xaxis.set_minor_locator(NullLocator())
    ax_b.set_ylim(-0.02, 1.05)
    ax_b.set_xlabel("Lattice side L")
    ax_b.set_ylabel(r"Sync ratio $\sigma_{\mathrm{glob}}/\sigma_{\mathrm{loc}}$ (solid) & $R$ (dashed)")
    ax_b.set_title("b  Loss of global phase coherence as L grows", loc="left", fontsize=10.3, weight="bold", pad=6)
    ax_b.grid(True, which="major", color=GRID, linewidth=0.6)

    # Panel c: Spatial autocorrelation C(r) at L = 200
    ax_c = fig.add_subplot(gs_top[0, 2])
    c200 = corr[(corr["L"] == 200) & (corr["delta"] > 0.0)]
    for (a_v, g_v, d_v), col, mk, ls, lbl in styles[:4]:
        sub = c200[(c200["alpha"] == a_v) & (c200["gamma"] == g_v)].sort_values("r")
        s200 = summary[(summary["L"] == 200) & (summary["alpha"] == a_v) & (summary["gamma"] == g_v) & (summary["delta"] > 0.0)]
        xi_v = float(s200["xi_1e_mean"].iloc[0]) if len(s200) else np.nan
        if len(sub):
            ax_c.plot(sub["r"], sub["c_mean"], color=col, linewidth=1.45,
                      label=f"α={a_v:g}, γ={g_v:g} (ξ={xi_v:.1f})")
            ax_c.fill_between(sub["r"], sub["c_mean"] - sub["c_sd"], sub["c_mean"] + sub["c_sd"],
                              color=col, alpha=0.14, linewidth=0)
    ax_c.axhline(np.exp(-1.0), color=INK, linestyle="--", linewidth=0.85)
    ax_c.axhline(0.0, color=MUTED, linestyle=":", linewidth=0.75)
    ax_c.text(97, np.exp(-1.0) + 0.03, "1/e", ha="right", fontsize=8.0, color=INK)
    ax_c.set_xlim(0, 100)
    ax_c.set_ylim(-0.25, 1.05)
    ax_c.set_xlabel("Spatial separation r (lattice sites)")
    ax_c.set_ylabel("Spatial autocorrelation C(r)")
    ax_c.set_title("c  Correlation decay C(r) at L = 200", loc="left", fontsize=10.3, weight="bold", pad=6)
    ax_c.grid(True, color=GRID, linewidth=0.6)
    ax_c.legend(loc="upper right", fontsize=7.6)

    # Bottom row (panels d-g): Direct 200x200 spatial snapshots for the 4 baseline points
    snap_pts = [
        (0.1, 0.996, "d  α = 0.1, γ = 0.996"),
        (0.5, 0.996, "e  α = 0.5, γ = 0.996"),
        (0.1, 0.99,  "f  α = 0.1, γ = 0.99"),
        (0.3, 0.0,   "g  α = 0.3, γ = 0.0"),
    ]
    im_ref = None
    for idx, (a_v, g_v, title) in enumerate(snap_pts):
        ax = fig.add_subplot(gs_bot[0, idx])
        key = f"trough__L200_a{a_v:g}_g{g_v:g}"
        srow = summary[(summary["L"] == 200) & (summary["alpha"] == a_v) & (summary["gamma"] == g_v) & (summary["delta"] > 0.0)].iloc[0]
        if key in snaps:
            img = local_field(snaps[key].reshape(1, -1), 200, BLOCK, sigma=1.0)[0]
            im_ref = ax.imshow(img, origin="lower", interpolation="nearest", cmap=COOP_CMAP, vmin=0.0, vmax=1.0)
        ax.set(xticks=[], yticks=[])
        ax.set_title(
            f"{title}\nξ={srow['xi_1e_mean']:.1f}, R={srow['coherence_mean']:.2f}, "
            f"span={100*srow['span_mean']:.1f}pp",
            loc="left", fontsize=8.4, weight="bold", pad=5,
        )
    if im_ref is not None:
        cax = fig.add_axes([0.938, 0.115, 0.012, 0.310])
        cb = fig.colorbar(im_ref, cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1.0])
        cb.outline.set_visible(False)
        cb.set_label("Local cooperation (50-round)", fontsize=8.3)
        cb.ax.tick_params(labelsize=8.0)

    add_header(
        fig,
        "Finite-size scaling (L = 25–200): macroscopic oscillations decay as " + r"$\xi/L$" + " in the thermodynamic limit",
        r"4–6 random seeds per $(L, \alpha, \gamma)$ up to $N=40{,}000$ agents ($\varepsilon=0.01,\ r_{\min}=4,\ r_{\max}=8$); bottom row shows $200\times 200$ snapshots",
        left=0.065,
    )
    add_footer(fig, [
        "Local oscillation amplitude σ_local stays constant for all L (0.13–0.16 at high γ), while global synchronization decays as L⁻¹ once L exceeds ξ(α, γ).",
        "At L = 200, all high-γ regimes (d–f) converge to an extensive spiral-wave gas (ξ ≈ 6.4–8.0 sites, defect density ρ ≈ 1.6–3.5 per 10⁴ sites), whereas myopic γ = 0 (g) keeps ξ ≈ 29 sites and R = 0.82.",
    ], left=0.065)
    save_figure(fig, RESULTS_DIR, "fig_p0_6_finite_size_scaling")


def main() -> None:
    fig_multistability_ensembles()
    fig_multistability_spatial_patterns()
    fig_finite_size_scaling()
    print("Generated all P0-2 figures in", RESULTS_DIR, flush=True)


if __name__ == "__main__":
    main()
