"""Issue #5 Week 2 confirmation experiment.

The fixed-duration analysis uses seeds 5101--5120, four paired R/S groups,
theta values 0.60, 1.0, and 0.35, and the last 600,000 of 900,000 rounds.
If any one of the four groups fails the window check for a seed, all four
groups for that seed are continued to 1,800,000 rounds.  The fixed estimate
remains in the report and the extended estimate is reported separately.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

import analyze
import scan


SEEDS = tuple(range(5101, 5121))
THETAS = (0.60, 1.0, 0.35)
ALPHA = 0.5
GAMMA = 0.996
BLOCK = scan.BLOCK
FIXED_ROUNDS = 900_000
EXTENDED_ROUNDS = 1_800_000
LATE_ROUNDS = 600_000
OUT = Path(__file__).resolve().parent / "week2_results"
GROUPS = ((0, 0), (0, 1), (1, 0), (1, 1))
RUN_SEEDS = SEEDS
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2_026_1227


@dataclass
class Result:
    seed: int
    theta: float
    R: int
    S: int
    rounds: int
    previous_rounds: int
    trace: np.ndarray
    action_digest: np.ndarray
    q: np.ndarray
    action: np.ndarray
    state: np.ndarray
    env: np.ndarray
    rng_seed: int
    run_order: str


def digest_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def initialize(neighbors: np.ndarray, seed: int):
    return tuple(np.array(value, copy=True) for value in scan.initial(neighbors, seed))


def order_for_seed(seed: int):
    # The order is a recorded execution order. Each paired trajectory keeps
    # its own stream seed, so scheduling order cannot change the stochastic
    # comparison.
    rng = np.random.default_rng(seed + 700_000)
    order = [GROUPS[index] for index in rng.permutation(len(GROUPS))]
    return order, ";".join(f"{R}{S}" for R, S in order)


def run_result(item):
    (seed, theta, R, S, previous_rounds, rounds, arrays, run_order) = item
    q, action, state, env = arrays
    rng_seed = seed + 50_000 + previous_rounds
    trace, action_digest = scan.advance_switches(
        q, action, state, env, NEIGHBORS, ALPHA, GAMMA,
        rounds - previous_rounds, theta, bool(R), bool(S), rng_seed,
    )
    return Result(seed, theta, R, S, rounds, previous_rounds, trace,
                  action_digest, q, action, state, env, rng_seed, run_order)


def late_stats(result: Result):
    measured = analyze.measure(result.trace)
    start = measured["late_start"] // BLOCK
    late_trace = result.trace[start:]
    return {
        "cooperation_mean": float(measured["cooperation_mean"]),
        "environment_mean": float(measured["environment_mean"]),
        "cooperation_span": float(measured["cooperation_span"]),
        "cooperation_min": float(measured["cooperation_min"]),
        "cooperation_max": float(measured["cooperation_max"]),
        "environment_min": float(late_trace[:, 1].min()),
        "environment_max": float(late_trace[:, 1].max()),
        "late_start": int(measured["late_start"]),
        "observed_rounds": int(measured["observed_rounds"]),
        "window_check": bool(measured["window_check"]),
        "drops": int(measured["drops"]),
        "gap_cv": float(measured["gap_cv"]) if np.isfinite(measured["gap_cv"]) else np.nan,
        "regime": measured["regime"],
    }


def row_for(result: Result, extended: bool):
    return {
        "seed": result.seed,
        "theta": result.theta,
        "R": result.R,
        "S": result.S,
        "rounds": result.rounds,
        "previous_rounds": result.previous_rounds,
        "new_rounds": result.rounds - result.previous_rounds,
        "extended": extended,
        "rng_seed": result.rng_seed,
        "run_order": result.run_order,
        "seed_policy": "direct seed = seed + 50000; extension seed = seed + 50000 + previous_rounds",
        "q_shape": list(result.q.shape),
        "q_sha256": digest_array(result.q),
        "q_min": float(result.q.min()),
        "q_max": float(result.q.max()),
        "q_mean": float(result.q.mean()),
        "env_shape": list(result.env.shape),
        "env_sha256": digest_array(result.env),
        "env_min": float(result.env.min()),
        "env_max": float(result.env.max()),
        "env_mean": float(result.env.mean()),
        "action_shape": list(result.action.shape),
        "action_sha256": digest_array(result.action),
        "action_cooperation_count": int(result.action.sum()),
        "action_digest_sha256": digest_array(result.action_digest),
        "action_digest_first": [int(x) for x in result.action_digest[:3]],
        "action_digest_last": [int(x) for x in result.action_digest[-3:]],
        **late_stats(result),
    }


def save_condition(theta, R, S, results, rows, suffix):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"theta_{theta:g}_R{R}S{S}_{suffix}"
    results = sorted(results, key=lambda item: item.seed)
    np.savez_compressed(
        OUT / f"{tag}.npz",
        trace=np.stack([item.trace for item in results]),
        action_digest=np.stack([item.action_digest for item in results]),
        q=np.stack([item.q for item in results]),
        action=np.stack([item.action for item in results]),
        state=np.stack([item.state for item in results]),
        env=np.stack([item.env for item in results]),
        seed=np.asarray([item.seed for item in results], dtype=np.int64),
        theta=theta, alpha=ALPHA, gamma=GAMMA, block=BLOCK,
        rounds=results[0].rounds, previous_rounds=results[0].previous_rounds,
    )
    with (OUT / f"{tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False, allow_nan=True)
    with (OUT / f"{tag}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run_fixed(neighbors, workers):
    jobs = []
    order_by_seed = {}
    for seed in RUN_SEEDS:
        order, order_text = order_for_seed(seed)
        order_by_seed[seed] = order_text
        initial_arrays = initialize(neighbors, seed)
        for theta in THETAS:
            for R, S in order:
                arrays = tuple(value.copy() for value in initial_arrays)
                if not S:
                    arrays[2].fill(2)
                jobs.append((seed, theta, R, S, 0, FIXED_ROUNDS,
                             arrays, order_text))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_result, jobs))
    by_condition = {}
    for result in results:
        by_condition.setdefault((result.theta, result.R, result.S), []).append(result)
    rows = []
    for (theta, R, S), condition_results in sorted(by_condition.items()):
        condition_rows = [row_for(result, False) for result in condition_results]
        rows.extend(condition_rows)
        save_condition(theta, R, S, condition_results, condition_rows, "0900k")
    with (OUT / "week2_fixed_trajectory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return results, order_by_seed


def run_extensions(fixed_results, workers):
    by_seed_theta = {}
    for result in fixed_results:
        by_seed_theta.setdefault((result.seed, result.theta), []).append(result)
    extend_keys = sorted(
        key for key, results in by_seed_theta.items()
        if not all(late_stats(result)["window_check"] for result in results)
    )
    extension_jobs = []
    extension_bases = []
    for seed, theta in extend_keys:
        seed_results = by_seed_theta[(seed, theta)]
        order_text = seed_results[0].run_order
        for result in sorted(seed_results, key=lambda item: (item.theta, item.R, item.S)):
            arrays = tuple(value.copy() for value in
                           (result.q, result.action, result.state, result.env))
            extension_jobs.append((seed, result.theta, result.R, result.S,
                                   FIXED_ROUNDS, EXTENDED_ROUNDS, arrays, order_text))
            extension_bases.append(result)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        extended = list(pool.map(run_result, extension_jobs))
    for result, base in zip(extended, extension_bases):
        result.trace = np.concatenate([base.trace, result.trace], axis=0)
        result.action_digest = np.concatenate([base.action_digest, result.action_digest], axis=0)
    rows = [row_for(result, True) for result in extended]
    with (OUT / "week2_extended_trajectory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        if rows:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for result, row in zip(extended, rows):
        tag = f"seed_{result.seed}_theta_{result.theta:g}_R{result.R}S{result.S}_1800k"
        np.savez_compressed(
            OUT / f"{tag}.npz", trace=result.trace, action_digest=result.action_digest,
            q=result.q, action=result.action, state=result.state, env=result.env,
            seed=result.seed, theta=result.theta, R=result.R, S=result.S,
            rounds=result.rounds, previous_rounds=result.previous_rounds,
        )
        with (OUT / f"{tag}.json").open("w", encoding="utf-8") as handle:
            json.dump(row, handle, indent=2, ensure_ascii=False, allow_nan=True)
    with (OUT / "week2_extension_seeds.json").open("w", encoding="utf-8") as handle:
        json.dump({"seed_theta": [{"seed": seed, "theta": theta} for seed, theta in extend_keys],
                   "rule": "extend all four R/S groups if any fixed group fails at that seed and theta"},
                  handle, indent=2)
    return extended, extend_keys


def paired_tables(rows):
    # Rows are fixed-duration rows. Extended rows are analyzed separately.
    grouped = {}
    for row in rows:
        grouped[(int(row["seed"]), float(row["theta"]), int(row["R"]), int(row["S"]))] = float(row["cooperation_mean"])
    interaction = []
    for theta in THETAS:
        for seed in RUN_SEEDS:
            values = {(R, S): grouped[(seed, theta, R, S)] for R, S in GROUPS}
            interaction.append({
                "seed": seed,
                "theta": theta,
                "I_cooperation": (values[1, 1] - values[1, 0]) - (values[0, 1] - values[0, 0]),
            })
    return interaction


def bootstrap(values, rng):
    values = np.asarray(values, dtype=np.float64)
    draws = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[draws].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(fixed_results, extended_results, extension_seeds):
    fixed_rows = [row_for(result, False) for result in fixed_results]
    with (OUT / "week2_fixed_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["theta", "R", "S", "cooperation_mean", "environment_mean",
                  "cooperation_span", "window_check_passed", "seeds"]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for theta in THETAS:
            for R, S in GROUPS:
                subset = [row for row in fixed_rows if row["theta"] == theta and row["R"] == R and row["S"] == S]
                writer.writerow({
                    "theta": theta, "R": R, "S": S,
                    "cooperation_mean": np.mean([r["cooperation_mean"] for r in subset]),
                    "environment_mean": np.mean([r["environment_mean"] for r in subset]),
                    "cooperation_span": np.mean([r["cooperation_span"] for r in subset]),
                    "window_check_passed": sum(r["window_check"] for r in subset),
                    "seeds": len(subset),
                })
    interaction = paired_tables(fixed_rows)
    with (OUT / "week2_interaction_by_seed.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(interaction[0]))
        writer.writeheader()
        writer.writerows(interaction)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    bootstrap_rows = []
    for theta in THETAS:
        values = [row["I_cooperation"] for row in interaction if row["theta"] == theta]
        mean, low, high = bootstrap(values, rng)
        bootstrap_rows.append({"theta": theta, "quantity": "I", "mean": mean,
                               "ci95_low": low, "ci95_high": high, "seeds": len(values)})
    for left, right in ((0.60, 1.0), (0.60, 0.35), (1.0, 0.35)):
        values = []
        for seed in RUN_SEEDS:
            left_i = next(row["I_cooperation"] for row in interaction if row["seed"] == seed and row["theta"] == left)
            right_i = next(row["I_cooperation"] for row in interaction if row["seed"] == seed and row["theta"] == right)
            values.append(left_i - right_i)
        mean, low, high = bootstrap(values, rng)
        bootstrap_rows.append({"theta": left, "quantity": f"I({left:g})-I({right:g})",
                               "mean": mean, "ci95_low": low, "ci95_high": high, "seeds": len(values)})
    with (OUT / "week2_bootstrap.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(bootstrap_rows[0]))
        writer.writeheader()
        writer.writerows(bootstrap_rows)
    pair_rows = []
    fixed_by_key = {(row["seed"], row["theta"], row["R"], row["S"]): row["cooperation_mean"] for row in fixed_rows}
    for left, right in ((0.60, 1.0), (0.60, 0.35), (1.0, 0.35)):
        for R, S in GROUPS:
            values = [fixed_by_key[(seed, left, R, S)] - fixed_by_key[(seed, right, R, S)] for seed in RUN_SEEDS]
            mean, low, high = bootstrap(values, rng)
            pair_rows.append({"theta_left": left, "theta_right": right, "R": R, "S": S,
                              "mean_difference": mean, "ci95_low": low, "ci95_high": high,
                              "seeds": len(values)})
    with (OUT / "week2_theta_pair_differences.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    report = {
        "seeds": list(RUN_SEEDS), "theta_values": list(THETAS),
        "fixed_rounds": FIXED_ROUNDS, "fixed_late_rounds": LATE_ROUNDS,
        "extended_rounds": EXTENDED_ROUNDS, "extension_seeds": extension_seeds,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "seed_policy": "direct seed = seed + 50000; extension = seed + 50000 + 900000",
        "group_order_seed_policy": "np.random.default_rng(seed + 700000)",
    }
    with (OUT / "week2_run_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
    print(json.dumps(report, indent=2))
    print("\nBootstrap")
    for row in bootstrap_rows:
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=SEEDS[0])
    parser.add_argument("--seed-end", type=int, default=SEEDS[-1])
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if not (SEEDS[0] <= args.seed_start <= args.seed_end <= SEEDS[-1]):
        parser.error(f"seed range must lie in [{SEEDS[0]}, {SEEDS[-1]}]")
    global RUN_SEEDS
    RUN_SEEDS = tuple(range(args.seed_start, args.seed_end + 1))
    neighbors = scan.init_neighbor(scan.SIDE * scan.SIDE, scan.SIDE)
    # The Week 1 verification is the kernel contract used by Week 2.
    if args.verify_only:
        from week1_reproduce import verify_kernel
        verify_kernel(neighbors)
        return
    global NEIGHBORS
    NEIGHBORS = neighbors
    OUT.mkdir(parents=True, exist_ok=True)
    fixed, _ = run_fixed(neighbors, args.workers)
    extended, extension_seeds = run_extensions(fixed, args.workers)
    summarize(fixed, extended, extension_seeds)
    print(f"saved {len(fixed)} fixed trajectories and {len(extended)} extended trajectories")


if __name__ == "__main__":
    main()
