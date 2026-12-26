"""P1 Exp 4C: Global-pool (D -> infinity, Weitz et al. 2016 limit) reverse-feedback benchmark.

Contrasts global-resource Weitz oscillations (both standard Q and counterfactual full-action Q)
directly against positive-feedback learning oscillations across gamma in [0.0, 0.996] and
delta in {0.01, 0.05, 0.1}, recording exact round-by-round (block=1) limit cycles in (f_C, n).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from spatial_eco_pgg import (
    COST,
    EPSILON,
    R_MAX,
    SIDE,
    advance_global_pool_eco_batch,
    init_neighbor,
    initialize_regime_state,
)


HERE = Path(__file__).resolve().parent
OUT_DIR = HERE / "results"


def measure_raw_cycle(trace: np.ndarray, burn: int) -> dict[str, float]:
    """Measure exact round-by-round oscillation amplitude, period, phase lag, and signed loop area."""
    late = trace[burn:]
    fc = late[:, 0]
    env = late[:, 1]
    s0 = late[:, 2]
    s1 = late[:, 3]
    s2 = late[:, 4]
    sw = late[:, 5]

    fc_p05, fc_p95 = np.quantile(fc, [0.05, 0.95])
    env_p05, env_p95 = np.quantile(env, [0.05, 0.95])
    fc_c = fc - fc.mean()
    env_c = env - env.mean()

    # Dominant period of cooperation and environment via Hann-windowed FFT
    n = len(fc)
    win = np.hanning(n)
    nfft = max(4 * n, 4096)

    def _dom_period(sig_c: np.ndarray) -> tuple[float, float]:
        if float(np.dot(sig_c, sig_c)) < 1e-14:
            return float("nan"), 0.0
        pw = np.abs(np.fft.rfft(sig_c * win, n=nfft)) ** 2
        pw[0] = 0.0
        min_bin = max(2, int(np.ceil(2.0 * nfft / n)))
        pk = min_bin + int(np.argmax(pw[min_bin:]))
        lo = max(1, pk - 4)
        hi = min(len(pw), pk + 5)
        return float(nfft / pk), float(pw[lo:hi].sum() / max(1e-30, pw[1:].sum()))

    t_fc, c_fc = _dom_period(fc_c)
    t_env, c_env = _dom_period(env_c)
    denom = float(np.sqrt(np.dot(fc_c, fc_c) * np.dot(env_c, env_c)))
    corr = float(np.dot(fc_c, env_c) / denom) if denom > 1e-12 else 0.0

    # Signed Green's-theorem area in (f_C, n): positive = counter-clockwise
    area_tot = float(
        0.5
        * np.sum(
            0.5 * (fc_c[:-1] + fc_c[1:]) * np.diff(env_c)
            - 0.5 * (env_c[:-1] + env_c[1:]) * np.diff(fc_c)
        )
    )
    t_ref = t_env if np.isfinite(t_env) and c_env >= c_fc else t_fc
    area_cyc = area_tot * (t_ref / float(n)) if np.isfinite(t_ref) and t_ref > 0 else float("nan")

    return {
        "cooperation_mean": float(fc.mean()),
        "cooperation_span": float(fc_p95 - fc_p05),
        "cooperation_min": float(fc.min()),
        "cooperation_max": float(fc.max()),
        "environment_mean": float(env.mean()),
        "env_span": float(env_p95 - env_p05),
        "env_min": float(env.min()),
        "env_max": float(env.max()),
        "p_s0_mean": float(s0.mean()),
        "p_s1_mean": float(s1.mean()),
        "p_s2_mean": float(s2.mean()),
        "switch_rate_mean": float(sw.mean()),
        "fc_period_rounds": t_fc,
        "fc_spec_conc": c_fc,
        "env_period_rounds": t_env,
        "env_spec_conc": c_env,
        "fc_env_corr": corr,
        "loop_area_per_1k": area_tot * 1000.0 / float(n),
        "loop_area_per_cycle": area_cyc,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=60_000)
    parser.add_argument("--burn", type=int, default=20_000)
    parser.add_argument("--side", type=int, default=SIDE)
    parser.add_argument("--seeds", type=int, nargs="+", default=[2026, 2027, 2028, 2029])
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.rounds = 6_000
        args.burn = 2_000
        args.side = 20
        args.seeds = [2026]
        gammas = (0.0, 0.9, 0.996)
        deltas = (0.05,)
    else:
        gammas = (0.0, 0.1, 0.5, 0.9, 0.99, 0.996)
        deltas = (0.01, 0.05, 0.1)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    neighbors = init_neighbor(args.side * args.side, args.side)

    specs: list[dict] = []
    for gam in gammas:
        for delta in deltas:
            for cf, upd in ((False, "standard"), (True, "counterfactual")):
                for seed in args.seeds:
                    specs.append(dict(
                        mechanism="weitz_global_pool",
                        update=upd,
                        alpha=0.1,
                        gamma=gam,
                        theta=1.0,
                        delta=delta,
                        r_min=2.0,
                        r_max=R_MAX,
                        reverse_feedback=True,
                        counterfactual=cf,
                        seed=seed,
                    ))

    n_runs = len(specs)
    print(f"[Exp 4C] Running {n_runs} global-pool Weitz trajectories (L={args.side}, rounds={args.rounds:,})...", flush=True)
    inits = [
        initialize_regime_state(
            neighbors, int(sp["seed"]), mode="random",
            r_min=2.0, r_max=R_MAX, gamma=float(sp["gamma"]),
            epsilon=EPSILON, cost=COST, reverse_feedback=True,
        )
        for sp in specs
    ]
    traces = advance_global_pool_eco_batch(
        np.stack([x[0] for x in inits]),
        np.stack([x[1] for x in inits]),
        neighbors,
        np.array([sp["alpha"] for sp in specs], dtype=np.float64),
        np.array([sp["gamma"] for sp in specs], dtype=np.float64),
        np.full(n_runs, EPSILON, dtype=np.float64),
        np.array([sp["theta"] for sp in specs], dtype=np.float64),
        np.array([sp["delta"] for sp in specs], dtype=np.float64),
        np.full(n_runs, 2.0, dtype=np.float64),
        np.full(n_runs, R_MAX, dtype=np.float64),
        np.ones(n_runs, dtype=np.bool_),
        np.array([sp["counterfactual"] for sp in specs], dtype=np.bool_),
        np.array([int(sp["seed"]) + 600_000 for sp in specs], dtype=np.int64),
        args.rounds, COST, 0.5,
    )

    rows = []
    exemplars: dict[str, np.ndarray] = {}
    for k, sp in enumerate(specs):
        m = measure_raw_cycle(traces[k], burn=args.burn)
        rows.append({**sp, **m})
        # Save last 6000 raw rounds of seed=2026 exemplars for crisp phase-portrait figures
        if sp["seed"] == args.seeds[0] and sp["gamma"] in (0.0, 0.9, 0.996):
            tag = f"gp_g{str(sp['gamma']).replace('.', '')}_d{str(sp['delta']).replace('.', '')}_{sp['update']}"
            exemplars[tag] = traces[k, -min(6000, args.rounds):].astype(np.float32)

    df = pd.DataFrame(rows)
    df.to_csv(OUT_DIR / "weitz_global_pool_per_seed.csv", index=False)
    grp_cols = ["mechanism", "update", "alpha", "gamma", "delta"]
    num_cols = [
        "cooperation_mean", "cooperation_span", "environment_mean", "env_span",
        "p_s0_mean", "p_s1_mean", "p_s2_mean", "switch_rate_mean",
        "fc_period_rounds", "env_period_rounds", "fc_env_corr",
        "loop_area_per_1k", "loop_area_per_cycle",
    ]
    summary = df.groupby(grp_cols, as_index=False)[num_cols].mean()
    summary.to_csv(OUT_DIR / "weitz_global_pool_summary.csv", index=False)
    np.savez_compressed(OUT_DIR / "weitz_global_pool_exemplars.npz", **exemplars)
    print(f"[Exp 4C] Completed in {time.perf_counter() - t0:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
