"""Merge the two Week 2 account partitions and recompute paired reports."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import pandas as pd


SEEDS = tuple(range(5101, 5121))
THETAS = (0.60, 1.0, 0.35)
GROUPS = ((0, 0), (0, 1), (1, 0), (1, 1))
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2_026_1227


def read_parts(parts, name):
    frames = []
    for part in parts:
        path = part / name
        if path.exists():
            frames.append(pd.read_csv(path))
    if not frames:
        raise FileNotFoundError(name)
    return pd.concat(frames, ignore_index=True)


def merge_condition_files(parts, output):
    pattern = "theta_*_R[01]S[01]_0900k.csv"
    names = sorted({path.name for part in parts for path in part.glob(pattern)})
    for name in names:
        rows = pd.concat([pd.read_csv(part / name) for part in parts if (part / name).exists()], ignore_index=True)
        rows.sort_values("seed").to_csv(output / name, index=False, encoding="utf-8-sig")
        json_rows = []
        for part in parts:
            path = part / name.replace(".csv", ".json")
            if path.exists():
                json_rows.extend(json.loads(path.read_text(encoding="utf-8")))
        json_rows.sort(key=lambda row: row["seed"])
        (output / name.replace(".csv", ".json")).write_text(
            json.dumps(json_rows, indent=2, ensure_ascii=False, allow_nan=True), encoding="utf-8"
        )


def bootstrap(values, rng):
    values = np.asarray(values, dtype=float)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[draws].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def reports(fixed, extended, output, parts):
    fixed.to_csv(output / "week2_fixed_trajectory.csv", index=False, encoding="utf-8-sig")
    extended.to_csv(output / "week2_extended_trajectory.csv", index=False, encoding="utf-8-sig")
    summary_rows = []
    for theta in THETAS:
        for R, S in GROUPS:
            subset = fixed[(fixed.theta == theta) & (fixed.R == R) & (fixed.S == S)]
            summary_rows.append({
                "theta": theta, "R": R, "S": S,
                "cooperation_mean": subset.cooperation_mean.mean(),
                "environment_mean": subset.environment_mean.mean(),
                "cooperation_span": subset.cooperation_span.mean(),
                "window_check_passed": int(subset.window_check.sum()),
                "seeds": int(len(subset)),
            })
    pd.DataFrame(summary_rows).to_csv(output / "week2_fixed_summary.csv", index=False, encoding="utf-8-sig")

    values = {(int(row.seed), float(row.theta), int(row.R), int(row.S)): float(row.cooperation_mean)
              for row in fixed.itertuples()}
    interaction = []
    for theta in THETAS:
        for seed in SEEDS:
            y = {(R, S): values[(seed, theta, R, S)] for R, S in GROUPS}
            interaction.append({"seed": seed, "theta": theta,
                                "I_cooperation": (y[1, 1] - y[1, 0]) - (y[0, 1] - y[0, 0])})
    interaction_df = pd.DataFrame(interaction)
    interaction_df.to_csv(output / "week2_interaction_by_seed.csv", index=False, encoding="utf-8-sig")

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rows = []
    for theta in THETAS:
        sample = interaction_df.loc[interaction_df.theta == theta, "I_cooperation"].to_numpy()
        mean, low, high = bootstrap(sample, rng)
        bootstrap_rows.append({"theta": theta, "quantity": "I", "mean": mean,
                               "ci95_low": low, "ci95_high": high, "seeds": len(sample)})
    for left, right in ((0.60, 1.0), (0.60, 0.35), (1.0, 0.35)):
        sample = np.array([
            interaction_df[(interaction_df.seed == seed) & (interaction_df.theta == left)].I_cooperation.iloc[0]
            - interaction_df[(interaction_df.seed == seed) & (interaction_df.theta == right)].I_cooperation.iloc[0]
            for seed in SEEDS
        ])
        mean, low, high = bootstrap(sample, rng)
        bootstrap_rows.append({"theta": left, "quantity": f"I({left:g})-I({right:g})", "mean": mean,
                               "ci95_low": low, "ci95_high": high, "seeds": len(sample)})
    pd.DataFrame(bootstrap_rows).to_csv(output / "week2_bootstrap.csv", index=False, encoding="utf-8-sig")

    pair_rows = []
    for left, right in ((0.60, 1.0), (0.60, 0.35), (1.0, 0.35)):
        for R, S in GROUPS:
            sample = np.array([values[(seed, left, R, S)] - values[(seed, right, R, S)] for seed in SEEDS])
            mean, low, high = bootstrap(sample, rng)
            pair_rows.append({"theta_left": left, "theta_right": right, "R": R, "S": S,
                              "mean_difference": mean, "ci95_low": low, "ci95_high": high,
                              "seeds": len(sample)})
    pd.DataFrame(pair_rows).to_csv(output / "week2_theta_pair_differences.csv", index=False, encoding="utf-8-sig")

    extension_keys = []
    for part in parts:
        path = part / "week2_extension_seeds.json"
        if path.exists():
            extension_keys.extend(json.loads(path.read_text(encoding="utf-8"))["seed_theta"])
    extension_keys.sort(key=lambda row: (row["seed"], row["theta"]))
    (output / "week2_extension_seeds.json").write_text(json.dumps({
        "seed_theta": extension_keys,
        "rule": "extend all four R/S groups if any fixed group fails at that seed and theta",
    }, indent=2), encoding="utf-8")
    metadata = {
        "seeds": list(SEEDS), "theta_values": list(THETAS),
        "fixed_rounds": 900_000, "fixed_late_rounds": 600_000,
        "extended_rounds": 1_800_000,
        "extension_seed_theta": extension_keys,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "seed_policy": "direct seed = seed + 50000; extension = seed + 50000 + 900000",
        "group_order_seed_policy": "np.random.default_rng(seed + 700000)",
        "array_parts": [str(part) for part in parts],
    }
    (output / "week2_run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    print(pd.DataFrame(bootstrap_rows).to_string(index=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    merge_condition_files(args.part, args.output)
    fixed = read_parts(args.part, "week2_fixed_trajectory.csv")
    extended = read_parts(args.part, "week2_extended_trajectory.csv")
    reports(fixed, extended, args.output, args.part)


if __name__ == "__main__":
    main()
