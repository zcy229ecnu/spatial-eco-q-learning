"""Merge Week 3 account partitions and recompute paired reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = tuple(range(5101, 5121))
THETAS = (0.60, 1.0, 0.35)
CONDITIONS = ("baseline_11", "shared_q", "branch_single", "external_state",
              "fixed_mean", "boundary_055", "boundary_080")
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2_026_1228


def read(parts, name):
    frames = [pd.read_csv(part / name) for part in parts if (part / name).exists()]
    if not frames:
        raise FileNotFoundError(name)
    return pd.concat(frames, ignore_index=True)


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, .025)), float(np.quantile(means, .975))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    trajectory = read(args.part, "week3_trajectory.csv")
    calibration = read(args.part, "week3_calibration.csv")
    trajectory.to_csv(args.output / "week3_trajectory.csv", index=False, encoding="utf-8-sig")
    calibration.to_csv(args.output / "week3_calibration.csv", index=False, encoding="utf-8-sig")

    for condition in CONDITIONS:
        frames = [pd.read_csv(part / f"{condition}.csv") for part in args.part if (part / f"{condition}.csv").exists()]
        if frames:
            pd.concat(frames, ignore_index=True).sort_values(["theta", "seed"]).to_csv(
                args.output / f"{condition}.csv", index=False, encoding="utf-8-sig")
    summary = trajectory.groupby(["theta", "condition"], as_index=False).agg(
        cooperation_mean=("cooperation_mean", "mean"), environment_mean=("environment_mean", "mean"),
        cooperation_span=("cooperation_span", "mean"), window_check_passed=("window_check", "sum"),
        seeds=("seed", "nunique"))
    summary.to_csv(args.output / "week3_summary.csv", index=False, encoding="utf-8-sig")

    values = {(int(row.seed), float(row.theta), row.condition): float(row.cooperation_mean)
              for row in trajectory.itertuples()}
    comparisons = []
    by_seed = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    alternatives = [condition for condition in CONDITIONS if condition != "baseline_11"]
    for theta in THETAS:
        for condition in alternatives:
            sample = np.array([values[(seed, theta, condition)] - values[(seed, theta, "baseline_11")] for seed in SEEDS])
            mean, low, high = bootstrap(sample, rng)
            comparisons.append({"theta": theta, "condition": condition, "mean_difference": mean,
                                "ci95_low": low, "ci95_high": high, "seeds": len(sample)})
            for seed, difference in zip(SEEDS, sample):
                by_seed.append({"seed": seed, "theta": theta, "condition": condition, "difference": difference})
    pd.DataFrame(comparisons).to_csv(args.output / "week3_bootstrap.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_seed).to_csv(args.output / "week3_comparison_by_seed.csv", index=False, encoding="utf-8-sig")
    metadata = {"seeds": list(SEEDS), "theta_values": list(THETAS), "conditions": list(CONDITIONS),
                "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
                "parts": [str(part) for part in args.part]}
    (args.output / "week3_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(pd.DataFrame(comparisons).to_string(index=False))


if __name__ == "__main__":
    main()
