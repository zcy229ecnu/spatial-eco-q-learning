"""Aggregate the per-trajectory Week 1 artifacts and calculate interaction I."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


HERE = Path(__file__).resolve().parent
RESULTS = HERE / "week1_results"


def read_trajectory_rows(results: Path) -> pd.DataFrame:
    files = sorted(results.glob("theta_*_R[01]S[01]_*.csv"))
    if not files:
        raise FileNotFoundError(f"no Week 1 CSV files under {results}")
    return pd.concat((pd.read_csv(path) for path in files), ignore_index=True)


def summarize(runs: pd.DataFrame):
    metrics = ["cooperation_mean", "environment_mean", "cooperation_span"]
    grouped = runs.groupby(["rounds", "theta", "R", "S"], as_index=False)
    summary = grouped.agg(
        cooperation_mean=("cooperation_mean", "mean"),
        environment_mean=("environment_mean", "mean"),
        cooperation_span=("cooperation_span", "mean"),
        seeds=("seed", "nunique"),
        window_check_passed=("window_check", "sum"),
    ).reset_index(drop=True)

    rows = []
    for (rounds, theta, seed), group in runs.groupby(["rounds", "theta", "seed"]):
        values = {(int(row.R), int(row.S)): float(row.cooperation_mean)
                  for row in group.itertuples()}
        if set(values) != {(0, 0), (0, 1), (1, 0), (1, 1)}:
            raise ValueError(f"incomplete R/S quartet at rounds={rounds}, theta={theta}, seed={seed}")
        rows.append({
            "rounds": rounds,
            "theta": theta,
            "seed": seed,
            "I_cooperation": (values[1, 1] - values[1, 0]) - (values[0, 1] - values[0, 0]),
        })
    interaction = pd.DataFrame(rows).sort_values(["rounds", "theta", "seed"])
    interaction_summary = interaction.groupby(["rounds", "theta"], as_index=False).agg(
        I_mean=("I_cooperation", "mean"),
        I_sd=("I_cooperation", "std"),
        seeds=("seed", "size"),
    )
    return summary, interaction, interaction_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=RESULTS)
    args = parser.parse_args()
    runs = read_trajectory_rows(args.results)
    summary, interaction, interaction_summary = summarize(runs)
    summary.to_csv(args.results / "week1_summary.csv", index=False, encoding="utf-8-sig")
    interaction.to_csv(args.results / "week1_interaction_by_seed.csv", index=False, encoding="utf-8-sig")
    interaction_summary.to_csv(args.results / "week1_interaction_summary.csv", index=False, encoding="utf-8-sig")
    print(summary.to_string(index=False))
    print("\nInteraction by seed")
    print(interaction.to_string(index=False))
    print("\nInteraction summary")
    print(interaction_summary.to_string(index=False))


if __name__ == "__main__":
    main()
