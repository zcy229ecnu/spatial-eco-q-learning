"""P0-1 Analysis: Analytical scaling fits & minimal 3-variable effective stochastic model validation.

Combines:
- reference/parameter_summary.csv & reference/per_seed_results.csv (128 baseline cells)
- p0_causal_scaling/results/fixed_env_summary.csv (80 fixed-env control cells)
- p0_causal_scaling/results/epsilon_scan_summary.csv (30 epsilon-scan cells)

Produces:
1. Instability-boundary scaling analysis against eta = sigma(Q_C) / Delta_pi and alpha/(1-gamma).
2. Period scaling fits in:
   - High-gamma synchronized branch: T vs tau_C = 1 / ((1-eps/2)*alpha*(1-gamma)) with log correction.
   - Low-gamma myopic branch: T vs tau_D = 2 / (eps * alpha).
   - Full (alpha, gamma, eps) two-timescale master collapse across the crossover 1-gamma* = (eps/2)/(1-eps/2).
3. Validation of the minimal 3-variable stochastic effective dynamical system (Q_C, Q_D, p_g)
   across the (alpha, gamma) phase map and representative epsilon sweeps.
"""

from __future__ import annotations

from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import linregress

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
    measure_trace,
    payoff_gap,
    simulate_effective_model,
    timescales,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
REF_SUMMARY = ROOT / "reference" / "parameter_summary.csv"
REF_PER_SEED = ROOT / "reference" / "per_seed_results.csv"


def extract_sync_periods(per_seed: pd.DataFrame) -> pd.DataFrame:
    """Extract the synchronized global-collapse branch period for each periodic cell.

    In multistable high-gamma cells (where individual seeds split into a global sync branch
    with span >= 0.30 and a subharmonic branch with span < 0.25), keep the sync branch so
    period scaling compares the same dynamical attractor across all parameters.
    """
    sub = per_seed[per_seed["near_periodic"] & per_seed["window_check"]].copy()
    # Identify cells that contain a global-sync branch (span >= 0.28) alongside subharmonic seeds
    cell_max_span = sub.groupby(["alpha", "gamma"])["cooperation_span"].transform("max")
    keep = (cell_max_span < 0.28) | (sub["cooperation_span"] >= 0.25)
    sub = sub[keep]
    agg = (
        sub.groupby(["alpha", "gamma"], sort=True)
        .agg(
            sync_seeds=("seed", "size"),
            period_sync=("median_gap_rounds", "median"),
            span_sync=("cooperation_span", "mean"),
            gap_cv_sync=("gap_cv", "median"),
        )
        .reset_index()
    )
    return agg


def extract_sync_periods_eps(eps_per_seed: pd.DataFrame) -> pd.DataFrame:
    """Extract global-sync periods from the epsilon scan, excluding spiral-wave realizations."""
    sub = eps_per_seed[eps_per_seed["near_periodic"] & eps_per_seed["window_check"]].copy()
    # A genuine global-sync plateau reaches f_C,max close to 1 - eps/2 (within 1.5 pp)
    plateau = 1.0 - 0.5 * sub["epsilon"]
    is_sync_plateau = sub["cooperation_max"] >= (plateau - 0.015)
    # Keep sync-plateau seeds (this removes spiral-wave realizations where f_C,max stays at ~0.95)
    sub = sub[is_sync_plateau]
    agg = (
        sub.groupby(["alpha", "gamma", "epsilon"], sort=True)
        .agg(
            sync_seeds=("seed", "size"),
            period=("median_gap_rounds", "median"),
            span=("cooperation_span", "mean"),
            tau_c=("tau_c", "first"),
            tau_d=("tau_d", "first"),
        )
        .reset_index()
    )
    return agg


def fit_scaling_laws(
    ref_summary: pd.DataFrame,
    ref_per_seed: pd.DataFrame,
    eps_per_seed: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit instability boundary and period scaling laws across all datasets."""
    # 1. Instability boundary on all 128 baseline cells
    df = ref_summary.copy()
    df["eta"] = instability_parameter(df["alpha"], df["gamma"], EPSILON, R_MAX, COST)
    df["alpha_over_1mg"] = df["alpha"] / (1.0 - df["gamma"])
    df["unstable"] = df["drops_per_100k"] > 0.05

    # Find exact transition eta_c in the small/moderate alpha bootstrapping regime (alpha <= 0.1)
    boot_sub = df[df["alpha"] <= 0.1]
    max_stable_eta = float(boot_sub.loc[~boot_sub["unstable"], "eta"].max())
    min_unstable_eta = float(boot_sub.loc[boot_sub["unstable"], "eta"].min())
    max_stable_ratio = float(boot_sub.loc[~boot_sub["unstable"], "alpha_over_1mg"].max())
    min_unstable_ratio = float(boot_sub.loc[boot_sub["unstable"], "alpha_over_1mg"].min())

    # 2. High-gamma synchronized branch period scaling (gamma >= 0.99, eps = 0.01)
    sync = extract_sync_periods(ref_per_seed)
    sync["epsilon"] = EPSILON
    ts_s = timescales(sync["alpha"], sync["gamma"], sync["epsilon"])
    sync["tau_c"] = ts_s["tau_c"]
    sync["tau_d"] = ts_s["tau_d"]
    sync["tau_slow"] = ts_s["tau_slow"]
    sync["eta"] = instability_parameter(sync["alpha"], sync["gamma"], sync["epsilon"], R_MAX, COST)

    high_g = sync[(sync["gamma"] >= 0.99) & (sync["alpha"] <= 0.7)].copy()
    # Log-log linear regression: log T = b0 + b_a * log(alpha) + b_g * log(1 - gamma)
    X_high = np.column_stack([
        np.ones(len(high_g)),
        np.log(high_g["alpha"].to_numpy()),
        np.log(1.0 - high_g["gamma"].to_numpy()),
    ])
    y_high = np.log(high_g["period_sync"].to_numpy())
    beta_high, *_ = np.linalg.lstsq(X_high, y_high, rcond=None)
    yhat_high = X_high @ beta_high
    r2_high = float(1.0 - np.sum((y_high - yhat_high) ** 2) / np.sum((y_high - y_high.mean()) ** 2))

    # Direct single-parameter regression log T vs log tau_C for gamma >= 0.996 (strict tau_C > tau_D)
    strict_high = sync[(sync["gamma"] >= 0.996) & (sync["alpha"] <= 0.7)].copy()
    lr_tau_c = linregress(np.log(strict_high["tau_c"]), np.log(strict_high["period_sync"]))

    # 3. Low-gamma period scaling vs tau_D = 2 / (eps * alpha) combining baseline gamma <= 0.75 & eps scan
    eps_sync = extract_sync_periods_eps(eps_per_seed)
    low_g_base = sync[sync["gamma"] <= 0.75][["alpha", "gamma", "epsilon", "period_sync", "tau_c", "tau_d"]].rename(
        columns={"period_sync": "period"}
    )
    low_g_eps = eps_sync[eps_sync["gamma"] <= 0.75][["alpha", "gamma", "epsilon", "period", "tau_c", "tau_d"]]
    low_all = pd.concat([low_g_base, low_g_eps], ignore_index=True).drop_duplicates(
        subset=["alpha", "gamma", "epsilon"]
    )
    X_low = np.column_stack([
        np.ones(len(low_all)),
        np.log(low_all["alpha"].to_numpy()),
        np.log(low_all["epsilon"].to_numpy()),
    ])
    y_low = np.log(low_all["period"].to_numpy())
    beta_low, *_ = np.linalg.lstsq(X_low, y_low, rcond=None)
    yhat_low = X_low @ beta_low
    r2_low = float(1.0 - np.sum((y_low - yhat_low) ** 2) / np.sum((y_low - y_low.mean()) ** 2))
    lr_tau_d = linregress(np.log(low_all["tau_d"]), np.log(low_all["period"]))

    # 4. Unified two-timescale master law across ALL global-sync periodic (alpha, gamma, eps) points!
    eps_periodic = eps_sync[["alpha", "gamma", "epsilon", "period", "span", "tau_c", "tau_d"]]
    base_periodic = sync[["alpha", "gamma", "epsilon", "period_sync", "span_sync", "tau_c", "tau_d"]].rename(
        columns={"period_sync": "period", "span_sync": "span"}
    )
    all_per = pd.concat([base_periodic, eps_periodic], ignore_index=True).drop_duplicates(
        subset=["alpha", "gamma", "epsilon"], keep="first"
    )
    all_per = all_per[all_per["alpha"] <= 0.7].reset_index(drop=True)
    all_per["eta"] = instability_parameter(all_per["alpha"], all_per["gamma"], all_per["epsilon"], R_MAX, COST)
    all_per["tau_slow"] = np.maximum(all_per["tau_c"], all_per["tau_d"])
    all_per["rate_ratio"] = all_per["tau_d"] / all_per["tau_c"]  # = lambda_C / lambda_D

    # Clean 4-parameter physical two-timescale master law:
    #   T_pred(a, g, eps) = c_d * tau_D * (eps / 0.01)^(-p_e) ... wait:
    # Even cleaner & physically grounded: during recovery, the Q-gap decays at the two rates
    # lambda_C and lambda_D, reaching the triggering threshold Delta_Q_trig = Delta_pi + k_s * sigma(Q_C)
    # from initial post-avalanche gap A ~ q0 / (1 - gamma) (for bootstrapping) + q_d0 (for myopic drop).
    # Hence T = c_d * tau_D * (1 + eta)^(-p_n) + c_c * tau_C * log(1 + q0 / ((1-g) * (Delta_pi + k_s * sigma(Q_C))))
    # Keep 4 clean physical parameters (c_d, c_c, q0, k_s) with generous interior bounds!
    def master_log_model(xdata, c_d, c_c, q0, k_s):
        a_v, g_v, eps_v = xdata
        ts_v = timescales(a_v, g_v, eps_v)
        sig_q = bootstrapping_q_std(a_v, g_v, eps_v, R_MAX, COST)
        d_pi = payoff_gap(R_MAX, COST)
        # In the tau_D regime, the gap also decays toward the triggering threshold Delta_pi + k_s*sigma_Q;
        # stronger noise reduces both waiting times logarithmically!
        log_c = np.log(1.0 + q0 / ((1.0 - g_v) * (d_pi + k_s * sig_q)))
        log_d = np.log(1.0 + (4.0 * d_pi) / (d_pi + k_s * sig_q))
        t_pred = c_d * ts_v["tau_d"] * log_d + c_c * ts_v["tau_c"] * log_c
        return np.log(np.maximum(1.0, t_pred))

    xdata = (
        all_per["alpha"].to_numpy(),
        all_per["gamma"].to_numpy(),
        all_per["epsilon"].to_numpy(),
    )
    ydata = np.log(all_per["period"].to_numpy())
    popt, pcov = curve_fit(
        master_log_model,
        xdata,
        ydata,
        p0=[3.0, 2.0, 0.5, 2.0],
        bounds=([0.05, 0.05, 1e-3, 0.05], [30.0, 30.0, 100.0, 40.0]),
        maxfev=30_000,
    )
    pred_log = master_log_model(xdata, *popt)
    all_per["period_theory"] = np.exp(pred_log)
    all_per["rel_error"] = (all_per["period_theory"] - all_per["period"]) / all_per["period"]
    r2_master = float(1.0 - np.sum((ydata - pred_log) ** 2) / np.sum((ydata - ydata.mean()) ** 2))
    mape_master = float(np.mean(np.abs(all_per["rel_error"])))
    med_ape_master = float(np.median(np.abs(all_per["rel_error"])))

    # Pure high-gamma epsilon=0.01 check for T / tau_C vs log(1 / (alpha/(1-gamma)))
    summary_rows = [
        dict(
            analysis="instability_onset_bootstrapping_alpha_le_0.1",
            n_points=int(len(boot_sub)),
            param_1_name="max_stable_eta",
            param_1_value=max_stable_eta,
            param_2_name="min_unstable_eta",
            param_2_value=min_unstable_eta,
            param_3_name="max_stable_alpha_over_1mg",
            param_3_value=max_stable_ratio,
            param_4_name="min_unstable_alpha_over_1mg",
            param_4_value=min_unstable_ratio,
            r2_log=np.nan,
            mape=np.nan,
        ),
        dict(
            analysis="high_gamma_powerlaw_gamma_ge_0.99",
            n_points=int(len(high_g)),
            param_1_name="prefactor",
            param_1_value=float(np.exp(beta_high[0])),
            param_2_name="exponent_alpha",
            param_2_value=float(beta_high[1]),
            param_3_name="exponent_1_minus_gamma",
            param_3_value=float(beta_high[2]),
            param_4_name="slope_vs_tau_c_gamma_ge_0.996",
            param_4_value=float(lr_tau_c.slope),
            r2_log=r2_high,
            mape=float(np.mean(np.abs(np.exp(yhat_high) / high_g["period_sync"] - 1.0))),
        ),
        dict(
            analysis="low_gamma_powerlaw_gamma_le_0.75",
            n_points=int(len(low_all)),
            param_1_name="prefactor",
            param_1_value=float(np.exp(beta_low[0])),
            param_2_name="exponent_alpha",
            param_2_value=float(beta_low[1]),
            param_3_name="exponent_epsilon",
            param_3_value=float(beta_low[2]),
            param_4_name="slope_vs_tau_d",
            param_4_value=float(lr_tau_d.slope),
            r2_log=r2_low,
            mape=float(np.mean(np.abs(np.exp(yhat_low) / low_all["period"] - 1.0))),
        ),
        dict(
            analysis="unified_two_timescale_master_law",
            n_points=int(len(all_per)),
            param_1_name="c_d",
            param_1_value=float(popt[0]),
            param_2_name="c_c",
            param_2_value=float(popt[1]),
            param_3_name="q0",
            param_3_value=float(popt[2]),
            param_4_name="k_sigma",
            param_4_value=float(popt[3]),
            r2_log=r2_master,
            mape=mape_master,
        ),
    ]
    print(f"Instability onset (alpha<=0.1): eta_stable <= {max_stable_eta:.3f}, eta_unstable >= {min_unstable_eta:.3f}", flush=True)
    print(f"  (alpha/(1-gamma): stable <= {max_stable_ratio:.3f}, unstable >= {min_unstable_ratio:.3f})", flush=True)
    print(
        f"High-gamma power law (n={len(high_g)}): T ~ alpha^{beta_high[1]:.3f} * (1-gamma)^{beta_high[2]:.3f}, R^2={r2_high:.4f}",
        flush=True,
    )
    print(
        f"Strict high-gamma (gamma>=0.996, n={len(strict_high)}): T ~ tau_C^{lr_tau_c.slope:.3f}, R^2={lr_tau_c.rvalue**2:.4f}",
        flush=True,
    )
    print(
        f"Low-gamma power law (n={len(low_all)}): T ~ alpha^{beta_low[1]:.3f} * eps^{beta_low[2]:.3f}, "
        f"T ~ tau_D^{lr_tau_d.slope:.3f} (R^2={r2_low:.4f})",
        flush=True,
    )
    print(
        f"Unified 2-timescale master law (n={len(all_per)}): c_d={popt[0]:.3f}, c_c={popt[1]:.3f}, "
        f"q0={popt[2]:.3f}, k_s={popt[3]:.3f} | R^2_log={r2_master:.4f}, MAPE={100*mape_master:.1f}%, "
        f"MedAPE={100*med_ape_master:.1f}%",
        flush=True,
    )
    return pd.DataFrame(summary_rows), all_per


def run_effective_model_comparison(ref_summary: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Run the 3-variable effective stochastic model across the (alpha, gamma) grid."""
    t0 = perf_counter()
    rows = []
    saved_eff: dict[str, np.ndarray] = {}
    for alpha in ALPHAS:
        for gamma in GAMMAS:
            rounds = 900_000 if (gamma >= 0.996 and alpha <= 0.1) else 360_000
            fc, qc, qd = simulate_effective_model(
                alpha, gamma, EPSILON, rounds=rounds, n_eff=100, spatial_gain=4.5,
                r_max=R_MAX, cost=COST, block=BLOCK, seed=2026,
            )
            trace = np.column_stack([fc, np.ones_like(fc)])
            m = measure_trace(trace, block=BLOCK)
            late_i = m["late_start"] // BLOCK
            gap = qc[late_i:] - qd[late_i:]
            rows.append(dict(
                alpha=alpha, gamma=gamma,
                eff_fc_mean=m["cooperation_mean"],
                eff_span=m["cooperation_span"],
                eff_drops_per_100k=m["drops_per_100k"],
                eff_period=m["median_gap_rounds"],
                eff_near_periodic=m["near_periodic"],
                eff_qgap_min=float(gap.min()),
                eff_qgap_max=float(gap.max()),
                eff_qgap_median=float(np.median(gap)),
            ))
            if (alpha, gamma) in ((0.1, 0.996), (0.5, 0.996), (0.1, 0.1), (0.3, 0.0)):
                saved_eff[f"fc_a{alpha:g}_g{gamma:g}"] = fc[-3_000:].astype(np.float32)
                saved_eff[f"qc_a{alpha:g}_g{gamma:g}"] = qc[-3_000:].astype(np.float32)
                saved_eff[f"qd_a{alpha:g}_g{gamma:g}"] = qd[-3_000:].astype(np.float32)

    eff_df = pd.DataFrame(rows)
    merged = ref_summary[["alpha", "gamma", "cooperation_mean", "span_mean", "drops_per_100k",
                          "period_median", "checked_periodic_seeds"]].merge(eff_df, on=["alpha", "gamma"])
    print(f"Effective 3-variable model ran across all 128 cells in {perf_counter() - t0:.1f}s.", flush=True)
    return merged, saved_eff


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ref_summary = pd.read_csv(REF_SUMMARY)
    ref_per_seed = pd.read_csv(REF_PER_SEED)
    eps_per_seed = pd.read_csv(RESULTS_DIR / "epsilon_scan_per_seed.csv")

    fit_summary, master_table = fit_scaling_laws(ref_summary, ref_per_seed, eps_per_seed)
    fit_summary.to_csv(RESULTS_DIR / "scaling_fit_summary.csv", index=False, encoding="utf-8-sig")
    master_table.to_csv(RESULTS_DIR / "period_scaling_master_table.csv", index=False, encoding="utf-8-sig")

    eff_merged, saved_eff = run_effective_model_comparison(ref_summary)
    eff_merged.to_csv(RESULTS_DIR / "effective_model_phase_map.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "effective_model_traces.npz", **saved_eff)

    # Check qualitative phase agreement (unstable vs stable)
    base_unstable = eff_merged["drops_per_100k"] > 0.05
    eff_unstable = eff_merged["eff_drops_per_100k"] > 0.05
    agree = float((base_unstable == eff_unstable).mean())
    print(f"Effective 3-var model instability agreement across 128 cells: {100*agree:.1f}%", flush=True)
    print(f"Crossover gamma*(eps=0.01) = {float(crossover_gamma(0.01)):.5f}", flush=True)


if __name__ == "__main__":
    main()
