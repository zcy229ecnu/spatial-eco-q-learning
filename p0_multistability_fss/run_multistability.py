"""P0-2 Experiment A: High-gamma multistability ensemble (15 seeds) and 2D spatial attractor diagnostics.

Expands the 7 multistable high-gamma parameter points identified in Issue #1 to 15 independent seeds
(2026..2040), records late 50-round 2D local cooperation fields for EVERY trajectory, and classifies
each trajectory using:
- Global vs local single-site oscillation period ratio (T_local / T_global)
- Kuramoto phase coherence R(t) and multipole phase moments R_1..R_4
- Plaquette topological winding number (spiral/vortex cores) AND torus winding numbers (W_x, W_y)
- 2D spatial structure factor S(k_x, k_y), correlation length xi, and wavefront speed v

Also tests fixed-env (delta=0, n=1) multistability at (0.1, 0.999) and (0.5, 0.999) across 15 seeds
to verify that multistability is intrinsic to single-state Q-learning dynamics.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from numba import config, set_num_threads

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from spatial_eco_pgg import (
    BLOCK,
    COST,
    DELTA,
    EPSILON,
    R_MAX,
    R_MIN,
    SIDE,
    THETA,
    advance_blocks_batch,
    classify_spatial_attractor,
    init_neighbor,
    initialize_legacy,
    local_field,
    measure_trace,
    record_spatial_fields_batch,
)


HERE = Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
ENSEMBLE_SEEDS = np.arange(2026, 2041, dtype=np.int64)  # 15 independent seeds

# (alpha, gamma, stage_rounds_list, record_window_rounds)
# Matching exact stage schedule (900k -> 1.8M) preserves bitwise identity on seeds 2026..2028!
MULTISTABLE_SPECS = (
    (0.05, 0.999, (900_000, 1_800_000), 600_000),
    (0.1,  0.999, (900_000, 1_800_000), 300_000),
    (0.2,  0.999, (900_000,),           150_000),
    (0.3,  0.996, (900_000, 1_800_000),  60_000),
    (0.5,  0.999, (900_000,),            60_000),
    (0.7,  0.996, (900_000, 1_800_000),  35_000),
    (0.7,  0.999, (900_000,),            45_000),
)

FIXED_ENV_CHECK_SPECS = (
    (0.1, 0.999, (900_000, 1_800_000), 300_000),
    (0.5, 0.999, (900_000,),            60_000),
)


def run_point_ensemble(
    neighbors: np.ndarray,
    alpha: float,
    gamma: float,
    stages: tuple[int, ...],
    record_window: int,
    delta: float,
    env_init: str,
) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Evolve 15 seeds through stage schedule and record late 2D spatial fields on final stage."""
    n = len(ENSEMBLE_SEEDS)
    states = [initialize_legacy(neighbors, int(s), fc0=0.5, env_init=env_init) for s in ENSEMBLE_SEEDS]
    q_arr, a_arr, s_arr, e_arr = [np.stack(c) for c in zip(*states)]
    alphas = np.full(n, alpha, dtype=np.float64)
    gammas = np.full(n, gamma, dtype=np.float64)
    epsilons = np.full(n, EPSILON, dtype=np.float64)
    deltas = np.full(n, delta, dtype=np.float64)

    trace_parts = []
    prev = 0
    counts = None
    for idx, target in enumerate(stages):
        seg_rounds = target - prev
        rng_seeds = ENSEMBLE_SEEDS + 50_000 + prev
        if idx < len(stages) - 1:
            tr = advance_blocks_batch(
                q_arr, a_arr, s_arr, e_arr, neighbors,
                alphas, gammas, epsilons, deltas, rng_seeds,
                seg_rounds, BLOCK, THETA, 0.0, R_MIN, R_MAX, COST,
            )
            trace_parts.append(tr)
        else:
            rec_start = max(0, seg_rounds - record_window)
            tr, counts = record_spatial_fields_batch(
                q_arr, a_arr, s_arr, e_arr, neighbors,
                alphas, gammas, epsilons, deltas, rng_seeds,
                seg_rounds, rec_start, BLOCK, THETA, R_MIN, R_MAX, COST,
            )
            trace_parts.append(tr)
        prev = target

    full_traces = np.concatenate(trace_parts, axis=1)
    assert counts is not None
    rec_blocks = counts.shape[1]

    rows = []
    saved_examples: dict[str, np.ndarray] = {}
    seen_classes: set[str] = set()

    for i, seed in enumerate(ENSEMBLE_SEEDS):
        trace = full_traces[i]
        m = measure_trace(trace, block=BLOCK)
        field = local_field(counts[i], SIDE, BLOCK, sigma=1.0)
        global_win = trace[-rec_blocks:, 0]
        sp = classify_spatial_attractor(field, global_win, block=BLOCK)

        row = dict(
            alpha=alpha,
            gamma=gamma,
            delta=delta,
            env_init=env_init,
            seed=int(seed),
            record_window_rounds=int(rec_blocks * BLOCK),
            **m,
            **sp,
        )
        rows.append(row)

        # Save one clean exemplar field + trace per distinct attractor class (and always seeds 2026..2028
        # for flagship (0.1, 0.999), (0.5, 0.999), (0.7, 0.996))
        cls = str(sp["attractor_class"])
        save_flag = (
            delta > 0.0
            and (
                cls not in seen_classes
                or (
                    (alpha, gamma) in ((0.1, 0.999), (0.5, 0.999), (0.7, 0.996))
                    and int(seed) in (2026, 2027, 2028)
                )
            )
        )
        if save_flag:
            seen_classes.add(cls)
            tag = f"a{alpha:g}_g{gamma:g}_s{int(seed)}_{cls}"
            # Keep last <= 1200 blocks (up to 60k-300k rounds strided if needed) so file stays compact
            stride = max(1, rec_blocks // 600)
            saved_examples[f"counts__{tag}"] = counts[i, ::stride]
            saved_examples[f"fc__{tag}"] = global_win[::stride].astype(np.float32)
            saved_examples[f"stride__{tag}"] = np.array([stride], dtype=np.int32)
            saved_examples[f"full_fc__{tag}"] = trace[-4_000:, 0].astype(np.float32)

    return rows, saved_examples


def summarize_by_attractor(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize each (alpha, gamma, delta, attractor_class) cluster separately (no branch mixing)."""
    total_seeds = df.groupby(["alpha", "gamma", "delta"])["seed"].transform("size")
    df = df.copy()
    df["total_seeds"] = total_seeds
    summary = (
        df.groupby(["alpha", "gamma", "delta", "attractor_class"], sort=True)
        .agg(
            n_seeds=("seed", "size"),
            total_seeds=("total_seeds", "first"),
            cooperation_mean=("cooperation_mean", "mean"),
            span_mean=("cooperation_span", "mean"),
            span_min=("cooperation_span", "min"),
            span_max=("cooperation_span", "max"),
            fc_min_median=("cooperation_min", "median"),
            fc_max_median=("cooperation_max", "median"),
            global_period_median=("median_gap_rounds", "median"),
            local_period_median=("t_local_rounds", "median"),
            period_ratio_median=("period_ratio_local_over_global", "median"),
            gap_cv_median=("gap_cv", "median"),
            coherence_median=("coherence_median", "median"),
            qualified_windings_median=("qualified_windings_median", "median"),
            torus_winding_frac=("torus_winding_nonzero_frac", "mean"),
            xi_1e_median=("xi_1e", "median"),
            sync_ratio_median=("sync_ratio", "median"),
            k_peak_mag_median=("k_peak_mag", "median"),
            wave_speed_median=("wave_speed_sites_per_round", "median"),
            stationary_seeds=("window_check", "sum"),
        )
        .reset_index()
    )
    summary["branch_fraction"] = summary["n_seeds"] / summary["total_seeds"]
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_threads = min(
        int(os.environ.get("SLURM_CPUS_PER_TASK", "32")),
        config.NUMBA_NUM_THREADS,
    )
    parser.add_argument("--threads", type=int, default=default_threads)
    args = parser.parse_args()
    set_num_threads(args.threads)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    neighbors = init_neighbor(SIDE * SIDE, SIDE)
    started = perf_counter()
    all_rows = []
    all_examples: dict[str, np.ndarray] = {}

    for alpha, gamma, stages, rec_win in MULTISTABLE_SPECS:
        t0 = perf_counter()
        rows, examples = run_point_ensemble(
            neighbors, alpha, gamma, stages, rec_win, delta=DELTA, env_init="uniform",
        )
        all_rows.extend(rows)
        all_examples.update(examples)
        classes = pd.Series([r["attractor_class"] for r in rows]).value_counts().to_dict()
        print(
            f"[multistability baseline] ({alpha:g}, {gamma:g}) 15 seeds x {stages[-1]:,} rounds "
            f"in {perf_counter() - t0:.1f}s | classes={classes}",
            flush=True,
        )

    for alpha, gamma, stages, rec_win in FIXED_ENV_CHECK_SPECS:
        t0 = perf_counter()
        rows, _ = run_point_ensemble(
            neighbors, alpha, gamma, stages, rec_win, delta=0.0, env_init="healthy",
        )
        all_rows.extend(rows)
        classes = pd.Series([r["attractor_class"] for r in rows]).value_counts().to_dict()
        print(
            f"[multistability fixed_env] ({alpha:g}, {gamma:g}) 15 seeds x {stages[-1]:,} rounds "
            f"in {perf_counter() - t0:.1f}s | classes={classes}",
            flush=True,
        )

    per_seed_df = pd.DataFrame(all_rows).sort_values(["delta", "alpha", "gamma", "seed"]).reset_index(drop=True)
    attractor_df = summarize_by_attractor(per_seed_df)

    # Also produce a corrected (unmixed) summary comparing naive mean vs dominant-branch & branch-split stats
    base_only = per_seed_df[per_seed_df["delta"] > 0.0]
    naive = base_only.groupby(["alpha", "gamma"], sort=True).agg(
        naive_mean_fc=("cooperation_mean", "mean"),
        naive_mean_span=("cooperation_span", "mean"),
        naive_period_median=("median_gap_rounds", "median"),
    ).reset_index()
    sync_only = base_only[base_only["attractor_class"] == "global_sync"].groupby(["alpha", "gamma"], sort=True).agg(
        sync_seeds=("seed", "size"),
        sync_mean_fc=("cooperation_mean", "mean"),
        sync_mean_span=("cooperation_span", "mean"),
        sync_period_median=("median_gap_rounds", "median"),
    ).reset_index()
    nonsync_only = base_only[base_only["attractor_class"] != "global_sync"].groupby(["alpha", "gamma"], sort=True).agg(
        nonsync_seeds=("seed", "size"),
        nonsync_mean_fc=("cooperation_mean", "mean"),
        nonsync_mean_span=("cooperation_span", "mean"),
        nonsync_period_median=("median_gap_rounds", "median"),
        nonsync_local_period_median=("t_local_rounds", "median"),
    ).reset_index()
    corrected = naive.merge(sync_only, on=["alpha", "gamma"], how="left").merge(
        nonsync_only, on=["alpha", "gamma"], how="left"
    )
    corrected["sync_seeds"] = corrected["sync_seeds"].fillna(0).astype(int)
    corrected["nonsync_seeds"] = corrected["nonsync_seeds"].fillna(0).astype(int)

    per_seed_df.to_csv(RESULTS_DIR / "multistability_per_seed.csv", index=False, encoding="utf-8-sig")
    attractor_df.to_csv(RESULTS_DIR / "multistability_attractor_summary.csv", index=False, encoding="utf-8-sig")
    corrected.to_csv(RESULTS_DIR / "multistability_corrected_summary.csv", index=False, encoding="utf-8-sig")
    np.savez_compressed(HERE / "multistability_exemplars.npz", **all_examples)

    print("\n=== Attractor-Decomposed Summary ===", flush=True)
    cols = [
        "alpha", "gamma", "delta", "attractor_class", "n_seeds", "span_mean",
        "global_period_median", "local_period_median", "period_ratio_median",
        "coherence_median", "qualified_windings_median", "torus_winding_frac", "xi_1e_median",
    ]
    print(attractor_df[cols].round(3).to_string(index=False), flush=True)
    print(f"\nMultistability study complete in {perf_counter() - started:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
