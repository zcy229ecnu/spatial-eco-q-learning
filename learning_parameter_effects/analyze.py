"""Measure late cooperation, recurrent drops and near-periodic motion."""

import argparse
from itertools import product

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

from scan import (
    ALPHAS, BASE_ROUNDS, BLOCK, COST, DELTA, DIFFUSION, EPSILON, GAMMAS, HERE,
    R_MAX, R_MIN, SEEDS, SIDE, THETA, path_for,
)


MIN_PROMINENCE = 0.05
MIN_DROPS_FOR_PERIOD = 6
MAX_GAP_CV = 0.20
MAX_MEAN_DRIFT = 0.015
MAX_SD_DRIFT = 0.020
MAX_ENV_DRIFT = 0.015
MIN_GAP_ROUNDS = 500


def late_start(rounds):
    # Observe the final two thirds, in three equally long diagnostic windows.
    return rounds - (rounds // (9 * BLOCK)) * (6 * BLOCK)


def troughs(cooperation):
    return find_peaks(
        -cooperation, prominence=MIN_PROMINENCE, distance=MIN_GAP_ROUNDS // BLOCK
    )[0]


def measure(trace):
    rounds = len(trace) * BLOCK
    start = late_start(rounds)
    late = trace[start // BLOCK:]
    fc, env = late.T
    blocks = fc.reshape(3, -1)
    env_blocks = env.reshape(3, -1)
    mean_drift = np.ptp(blocks.mean(axis=1))
    sd_drift = np.ptp(blocks.std(axis=1))
    env_drift = np.ptp(env_blocks.mean(axis=1))
    checked = mean_drift <= MAX_MEAN_DRIFT and sd_drift <= MAX_SD_DRIFT and env_drift <= MAX_ENV_DRIFT
    low, high = np.quantile(fc, [0.05, 0.95])

    peaks = troughs(fc)
    counts = np.bincount(peaks // blocks.shape[1], minlength=3)
    gaps = np.diff(peaks) * BLOCK
    gap_median = np.median(gaps) if len(gaps) else np.nan
    gap_cv = np.std(gaps, ddof=1) / np.mean(gaps) if len(gaps) >= 2 else np.nan
    recurring = len(peaks) >= 3 and np.count_nonzero(counts) >= 2
    near_periodic = len(peaks) >= MIN_DROPS_FOR_PERIOD and np.all(counts > 0) and gap_cv <= MAX_GAP_CV
    if near_periodic:
        regime = "near-periodic"
    elif recurring:
        regime = "irregular recurrence"
    elif len(peaks):
        regime = "rare dips"
    else:
        regime = "no large dips"

    return {
        "rounds": rounds,
        "late_start": start,
        "observed_rounds": rounds - start,
        "bin_rounds": BLOCK,
        "cooperation_mean": fc.mean(),
        "cooperation_sd": fc.std(),
        "cooperation_p05": low,
        "cooperation_p95": high,
        "cooperation_span": high - low,
        "cooperation_min": fc.min(),
        "cooperation_max": fc.max(),
        "environment_mean": env.mean(),
        "drops": len(peaks),
        "drops_per_100k": len(peaks) * 100_000 / (rounds - start),
        "drops_w1": counts[0],
        "drops_w2": counts[1],
        "drops_w3": counts[2],
        "median_gap_rounds": gap_median,
        "gap_cv": gap_cv,
        "fc_mean_drift": mean_drift,
        "fc_sd_drift": sd_drift,
        "env_mean_drift": env_drift,
        "window_check": checked,
        "recurring": recurring,
        "near_periodic": near_periodic,
        "regime": regime,
    }


def read_runs():
    rows = []
    for alpha, gamma in product(ALPHAS, GAMMAS):
        path = path_for(alpha, gamma)
        if not path.exists():
            continue
        with np.load(path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["seeds"], SEEDS)
            assert float(data["alpha"]) == alpha and float(data["gamma"]) == gamma
            assert int(data["block"]) == BLOCK
            traces = data["trace"]
            assert traces.shape == (len(SEEDS), int(data["rounds"]) // BLOCK, 2)
        for seed, trace in zip(SEEDS, traces):
            if not np.isfinite(trace).all() or not ((trace >= 0) & (trace <= 1)).all():
                raise ValueError(f"Invalid trace at alpha={alpha:g}, gamma={gamma:g}, seed={seed}.")
            rows.append(dict(alpha=alpha, gamma=gamma, seed=int(seed), **measure(trace)))
    return pd.DataFrame(rows)


def aggregate_runs(runs):
    grouped = runs.groupby(["alpha", "gamma"], sort=True)
    cells = grouped.agg(
        seeds=("seed", "size"),
        rounds=("rounds", "min"),
        observed_rounds=("observed_rounds", "min"),
        cooperation_mean=("cooperation_mean", "mean"),
        cooperation_seed_min=("cooperation_mean", "min"),
        cooperation_seed_max=("cooperation_mean", "max"),
        span_mean=("cooperation_span", "mean"),
        span_seed_min=("cooperation_span", "min"),
        span_seed_max=("cooperation_span", "max"),
        drops_per_100k=("drops_per_100k", "mean"),
        environment_mean=("environment_mean", "mean"),
        stationary_seeds=("window_check", "sum"),
        recurring_seeds=("recurring", "sum"),
        near_periodic_seeds=("near_periodic", "sum"),
    )

    periodic = runs[runs["near_periodic"] & runs["window_check"]]
    periods = periodic.groupby(["alpha", "gamma"])["median_gap_rounds"].agg(
        period_median="median", period_seed_min="min", period_seed_max="max", checked_periodic_seeds="size"
    )
    cells = cells.join(periods)
    cells["checked_periodic_seeds"] = cells["checked_periodic_seeds"].fillna(0).astype(int)
    return cells.reset_index()


def care_points(runs, target):
    """Identify poorly settled, sparsely sampled or particularly slow cases."""
    selected = []
    for (alpha, gamma), group in runs.groupby(["alpha", "gamma"], sort=True):
        length = group["rounds"].min()
        if length >= target:
            continue
        unsteady = not group["window_check"].all()
        some_drops = (group["drops"] > 0) & (group["drops"] < 8)
        slow = (group["median_gap_rounds"] * 8 > group["observed_rounds"]).any()
        near_boundary = (gamma >= 0.996 and alpha <= 0.05
                         and length <= BASE_ROUNDS)
        sparse = some_drops.any() and length <= BASE_ROUNDS
        if unsteady or slow or sparse or near_boundary:
            selected.append((alpha, gamma))
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extension", type=int, help="Print a list of points worth continuing.")
    parser.add_argument("--partial", action="store_true", help="Summarize current progress without exporting.")
    args = parser.parse_args()
    runs = read_runs()
    if runs.empty:
        print("No completed parameter combinations.")
        return
    cells = aggregate_runs(runs)
    print(f"Completed {len(cells)}/{len(ALPHAS) * len(GAMMAS)} combinations, {len(runs)} runs.")
    print(f"Window check passed for {runs['window_check'].sum()}/{len(runs)} runs.")
    if args.extension:
        worthwhile = care_points(runs, args.extension)
        print(f"{len(worthwhile)} cells to check through {args.extension:,} rounds.")
        print(" ".join(f"--point {alpha:g} {gamma:g}" for alpha, gamma in worthwhile))
    if args.partial or args.extension:
        return
    if len(runs) != len(ALPHAS) * len(GAMMAS) * len(SEEDS):
        raise ValueError("Complete the scan before exporting its summaries.")
    fixed = {
        "theta": THETA, "delta": DELTA, "r_min": R_MIN, "r_max": R_MAX,
        "L": SIDE, "N": SIDE * SIDE, "epsilon": EPSILON, "D": DIFFUSION, "c": COST,
        "fc_initial": 0.5, "environment_initial": "uniform [0,1)",
    }
    runs.assign(**fixed).to_csv(HERE / "per_seed_results.csv", index=False, encoding="utf-8-sig")
    cells.assign(**fixed).to_csv(HERE / "parameter_summary.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()
