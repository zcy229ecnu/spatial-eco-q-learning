"""Issue #5 Week 3 alternative-explanation experiments.

The primary point is theta=0.60, with theta=1.0 and 0.35 retained as
specified controls.  All conditions use the same seed-specific initial
arrays.  ``baseline_11`` is the original dynamic-reward, local-state model.
The alternatives test shared three-row Q initialization, a learned single-row
branch, an exogenous state process, a calibrated fixed mean multiplier, and
two upper state boundaries.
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
import pandas as pd

import analyze
import scan


SEEDS = tuple(range(5101, 5121))
RUN_SEEDS = SEEDS
THETAS = (0.60, 1.0, 0.35)
CONDITIONS = ("baseline_11", "shared_q", "branch_single", "external_state",
              "fixed_mean", "boundary_055", "boundary_080")
ALPHA = 0.5
GAMMA = 0.996
BLOCK = scan.BLOCK
ROUNDS = 900_000
CALIBRATION_ROUNDS = 180_000
OUT = Path(__file__).resolve().parent / "week3_results"
BOOTSTRAP_REPLICATES = 10_000
BOOTSTRAP_SEED = 2_026_1228


@dataclass
class Calibration:
    seed: int
    theta: float
    occupancy: np.ndarray
    transition_counts: np.ndarray
    transition_cdf: np.ndarray
    environment_mean: float


@dataclass
class Result:
    seed: int
    theta: float
    condition: str
    rounds: int
    pretrain_rounds: int
    trace: np.ndarray
    action_digest: np.ndarray
    q: np.ndarray
    action: np.ndarray
    state: np.ndarray
    env: np.ndarray
    rng_seed: int
    run_order: str
    calibration: Calibration
    state_counts: np.ndarray
    transition_counts: np.ndarray


def digest_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def initialize(neighbors, seed):
    return tuple(np.array(value, copy=True) for value in scan.initial(neighbors, seed))


def order_for_seed_theta(seed, theta):
    theta_key = int(round(theta * 100))
    rng = np.random.default_rng(seed + 710_000 + theta_key)
    order = list(CONDITIONS)
    rng.shuffle(order)
    return ";".join(order)


def calibrate_one(item):
    seed, theta = item
    q, action, state, env = initialize(NEIGHBORS, seed)
    trace, _, state_counts, transition_counts = scan.advance_week3(
        q, action, state, env, NEIGHBORS, ALPHA, GAMMA, CALIBRATION_ROUNDS,
        theta, 0, 0, 2.0 / 3.0, 0.0, np.zeros((3, 3)), seed + 40_000,
    )
    smoothed = transition_counts.astype(np.float64) + 1.0
    probabilities = smoothed / smoothed.sum(axis=1, keepdims=True)
    cdf = np.cumsum(probabilities, axis=1)
    occupancy = (state_counts.astype(np.float64) + 1.0)
    occupancy /= occupancy.sum()
    return Calibration(seed, theta, occupancy, transition_counts, cdf,
                       float(trace[:, 1].mean()))


def sample_external_state(calibration, seed, theta):
    rng = np.random.default_rng(seed + 900_000 + int(round(theta * 100)))
    state = np.empty(len(NEIGHBORS), dtype=np.int32)
    cuts = np.cumsum(calibration.occupancy)
    for i, value in enumerate(rng.random(len(state))):
        state[i] = 0 if value < cuts[0] else (1 if value < cuts[1] else 2)
    return state


def prepare_branch(seed, theta, calibration, order_text):
    q, action, state, env = initialize(NEIGHBORS, seed)
    # Single-row pretraining uses the same explicit kernel as Week 1.
    scan.advance_switches(q, action, state, env, NEIGHBORS, ALPHA, GAMMA,
                          ROUNDS, theta, True, False, seed + 60_000)
    q[:, 0, :] = q[:, 2, :]
    q[:, 1, :] = q[:, 2, :]
    state[:] = ((env >= (1.0 / 3.0)).astype(np.int32)
                + (env >= (2.0 / 3.0)).astype(np.int32))
    return (q, action, state, env, seed + 50_000 + ROUNDS, order_text)


def build_specs(calibrations):
    specs = []
    branch_inputs = []
    for calibration in calibrations:
        seed, theta = calibration.seed, calibration.theta
        order_text = order_for_seed_theta(seed, theta)
        base = initialize(NEIGHBORS, seed)
        for condition in CONDITIONS:
            if condition == "branch_single":
                branch_inputs.append((seed, theta, calibration, order_text))
                continue
            arrays = tuple(value.copy() for value in base)
            payoff_mode, state_mode, upper, fixed_r = 0, 0, 2.0 / 3.0, 0.0
            if condition == "shared_q":
                arrays[0][:, 0, :] = arrays[0][:, 2, :]
                arrays[0][:, 1, :] = arrays[0][:, 2, :]
            elif condition == "external_state":
                arrays[2][:] = sample_external_state(calibration, seed, theta)
                state_mode = 1
            elif condition == "fixed_mean":
                payoff_mode, fixed_r = 1, calibration.environment_mean * 4.0 + 4.0
            elif condition == "boundary_055":
                upper = 0.55
            elif condition == "boundary_080":
                upper = 0.80
            specs.append((seed, theta, condition, ROUNDS, 0, arrays, seed + 50_000,
                          order_text, calibration, payoff_mode, state_mode, upper, fixed_r))
    return specs, branch_inputs


def run_spec(spec):
    (seed, theta, condition, rounds, pretrain_rounds, arrays, rng_seed,
     order_text, calibration, payoff_mode, state_mode, upper, fixed_r) = spec
    q, action, state, env = arrays
    trace, digest, state_counts, transition_counts = scan.advance_week3(
        q, action, state, env, NEIGHBORS, ALPHA, GAMMA, rounds, theta,
        payoff_mode, state_mode, upper, fixed_r,
        calibration.transition_cdf, rng_seed,
    )
    return Result(seed, theta, condition, rounds, pretrain_rounds, trace, digest,
                  q, action, state, env, rng_seed, order_text, calibration,
                  state_counts, transition_counts)


def run_branch(item):
    seed, theta, calibration, order_text = item
    q, action, state, env, rng_seed, order_text = prepare_branch(seed, theta, calibration, order_text)
    trace, digest, state_counts, transition_counts = scan.advance_week3(
        q, action, state, env, NEIGHBORS, ALPHA, GAMMA, ROUNDS, theta,
        0, 0, 2.0 / 3.0, 0.0, calibration.transition_cdf, rng_seed,
    )
    return Result(seed, theta, "branch_single", ROUNDS, ROUNDS, trace, digest,
                  q, action, state, env, rng_seed, order_text, calibration,
                  state_counts, transition_counts)


def stats(result):
    measured = analyze.measure(result.trace)
    late = result.trace[measured["late_start"] // BLOCK:]
    return {
        "cooperation_mean": float(measured["cooperation_mean"]),
        "environment_mean": float(measured["environment_mean"]),
        "cooperation_span": float(measured["cooperation_span"]),
        "cooperation_min": float(measured["cooperation_min"]),
        "cooperation_max": float(measured["cooperation_max"]),
        "environment_min": float(late[:, 1].min()),
        "environment_max": float(late[:, 1].max()),
        "late_start": int(measured["late_start"]),
        "observed_rounds": int(measured["observed_rounds"]),
        "window_check": bool(measured["window_check"]),
        "drops": int(measured["drops"]),
        "gap_cv": float(measured["gap_cv"]) if np.isfinite(measured["gap_cv"]) else np.nan,
        "regime": measured["regime"],
    }


def row_for(result):
    return {
        "seed": result.seed, "theta": result.theta, "condition": result.condition,
        "rounds": result.rounds, "pretrain_rounds": result.pretrain_rounds,
        "rng_seed": result.rng_seed, "run_order": result.run_order,
        "seed_policy": "direct seed = seed + 50000; calibration = seed + 40000; single-row pretrain = seed + 60000",
        "q_shape": list(result.q.shape), "q_sha256": digest_array(result.q),
        "q_min": float(result.q.min()), "q_max": float(result.q.max()), "q_mean": float(result.q.mean()),
        "env_shape": list(result.env.shape), "env_sha256": digest_array(result.env),
        "env_min": float(result.env.min()), "env_max": float(result.env.max()), "env_mean": float(result.env.mean()),
        "action_shape": list(result.action.shape), "action_sha256": digest_array(result.action),
        "action_cooperation_count": int(result.action.sum()),
        "action_digest_sha256": digest_array(result.action_digest),
        "action_digest_first": [int(x) for x in result.action_digest[:3]],
        "action_digest_last": [int(x) for x in result.action_digest[-3:]],
        "calibration_occupancy": [float(x) for x in result.calibration.occupancy],
        "calibration_transition_counts": result.calibration.transition_counts.tolist(),
        "state_counts": result.state_counts.tolist(),
        "transition_counts": result.transition_counts.tolist(),
        **stats(result),
    }


def save_condition(condition, results, rows):
    tag = condition
    results = sorted(results, key=lambda item: (item.theta, item.seed))
    np.savez_compressed(
        OUT / f"{tag}.npz", trace=np.stack([r.trace for r in results]),
        action_digest=np.stack([r.action_digest for r in results]),
        q=np.stack([r.q for r in results]), action=np.stack([r.action for r in results]),
        state=np.stack([r.state for r in results]), env=np.stack([r.env for r in results]),
        seed=np.asarray([r.seed for r in results], dtype=np.int64),
        theta=np.asarray([r.theta for r in results]), rounds=ROUNDS, block=BLOCK,
    )
    with (OUT / f"{tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False, allow_nan=True)
    with (OUT / f"{tag}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def bootstrap(values, rng):
    values = np.asarray(values, dtype=np.float64)
    indices = rng.integers(0, len(values), size=(BOOTSTRAP_REPLICATES, len(values)))
    means = values[indices].mean(axis=1)
    return float(values.mean()), float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def summarize(results, calibrations):
    rows = [row_for(result) for result in results]
    with (OUT / "week3_trajectory.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    for condition in CONDITIONS:
        condition_rows = [row for row in rows if row["condition"] == condition]
        save_condition(condition, [r for r in results if r.condition == condition], condition_rows)

    cal_rows = []
    for cal in calibrations:
        dwell = cal.transition_counts.sum(axis=1)
        mean_dwell = [float(dwell[i] / max(1, np.count_nonzero(cal.transition_counts[i]))) for i in range(3)]
        cal_rows.append({"seed": cal.seed, "theta": cal.theta,
                         "environment_mean": cal.environment_mean,
                         "occupancy_0": cal.occupancy[0], "occupancy_1": cal.occupancy[1], "occupancy_2": cal.occupancy[2],
                         "mean_dwell_proxy_0": mean_dwell[0], "mean_dwell_proxy_1": mean_dwell[1], "mean_dwell_proxy_2": mean_dwell[2],
                         "transition_counts": cal.transition_counts.tolist()})
    with (OUT / "week3_calibration.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cal_rows[0])); writer.writeheader(); writer.writerows(cal_rows)

    values = {(r.seed, r.theta, r.condition): stats(r)["cooperation_mean"] for r in results}
    alternatives = [c for c in CONDITIONS if c != "baseline_11"]
    comparisons = []
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for theta in THETAS:
        for condition in alternatives:
            sample = np.array([values[(seed, theta, condition)] - values[(seed, theta, "baseline_11")] for seed in RUN_SEEDS])
            mean, low, high = bootstrap(sample, rng)
            comparisons.append({"theta": theta, "condition": condition, "quantity": "alternative_minus_baseline",
                                "mean_difference": mean, "ci95_low": low, "ci95_high": high, "seeds": len(sample)})
    with (OUT / "week3_bootstrap.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0])); writer.writeheader(); writer.writerows(comparisons)
    with (OUT / "week3_comparison_by_seed.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        fields = ["seed", "theta", "condition", "difference"]
        writer = csv.DictWriter(handle, fieldnames=fields); writer.writeheader()
        for theta in THETAS:
            for condition in alternatives:
                for seed in RUN_SEEDS:
                    writer.writerow({"seed": seed, "theta": theta, "condition": condition,
                                     "difference": values[(seed, theta, condition)] - values[(seed, theta, "baseline_11")]})
    summary = []
    for theta in THETAS:
        for condition in CONDITIONS:
            subset = [row for row in rows if row["theta"] == theta and row["condition"] == condition]
            summary.append({"theta": theta, "condition": condition,
                            "cooperation_mean": np.mean([row["cooperation_mean"] for row in subset]),
                            "environment_mean": np.mean([row["environment_mean"] for row in subset]),
                            "cooperation_span": np.mean([row["cooperation_span"] for row in subset]),
                            "window_check_passed": sum(row["window_check"] for row in subset), "seeds": len(subset)})
    with (OUT / "week3_summary.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    metadata = {"seeds": list(RUN_SEEDS), "theta_values": list(THETAS), "conditions": list(CONDITIONS),
                "rounds": ROUNDS, "calibration_rounds": CALIBRATION_ROUNDS,
                "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
                "stream_policy": "calibration seed+40000; direct seed+50000; single-row pretrain seed+60000; branch seed+950000",
                "group_order_policy": "np.random.default_rng(seed + 710000 + round(theta*100))"}
    with (OUT / "week3_metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)
    print(pd.DataFrame(comparisons).to_string(index=False))


def main():
    global RUN_SEEDS, NEIGHBORS, OUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=SEEDS[0])
    parser.add_argument("--seed-end", type=int, default=SEEDS[-1])
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.workers < 1 or not (SEEDS[0] <= args.seed_start <= args.seed_end <= SEEDS[-1]):
        parser.error("invalid workers or seed range")
    RUN_SEEDS = tuple(range(args.seed_start, args.seed_end + 1))
    OUT = args.output
    NEIGHBORS = scan.init_neighbor(scan.SIDE * scan.SIDE, scan.SIDE)
    OUT.mkdir(parents=True, exist_ok=True)
    calibration_inputs = [(seed, theta) for seed in RUN_SEEDS for theta in THETAS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        calibrations = list(pool.map(calibrate_one, calibration_inputs))
    specs, branch_inputs = build_specs(calibrations)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        direct_results = list(pool.map(run_spec, specs))
        branch_results = list(pool.map(run_branch, branch_inputs))
    results = direct_results + branch_results
    summarize(results, calibrations)
    print(f"saved {len(results)} trajectories and {len(calibrations)} calibrations")


if __name__ == "__main__":
    main()
