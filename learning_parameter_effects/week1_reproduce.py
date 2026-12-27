"""Independent Week 1 reproduction for Issue #5.

The script keeps the original scan kernel available as a reference and uses
``scan.advance_switches`` for the four R/S conditions.  A trajectory is
initialized once, then its Q table, state, environment, action digest, and
block trace are saved.  Direct runs seed once per trajectory.  ``--resume``
is deliberately explicit and uses the repository scan convention of a new
seed for each continuation interval.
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

import scan
import analyze


SEEDS = tuple(range(4101, 4107))
THETAS = (1.0, 0.60, 0.35)
ALPHA = 0.5
GAMMA = 0.996
SHORT_ROUNDS = 180_000
LONG_ROUNDS = 900_000
BLOCK = scan.BLOCK
OUT = Path(__file__).resolve().parent / "week1_results"


@dataclass(frozen=True)
class Job:
    seed: int
    theta: float
    R: int
    S: int
    rounds: int
    previous: int
    q: np.ndarray
    action: np.ndarray
    state: np.ndarray
    env: np.ndarray


def digest_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def initialize(neighbors: np.ndarray, seed: int):
    return tuple(np.array(value, copy=True) for value in scan.initial(neighbors, seed))


def run_job(job: Job):
    rng_seed = job.seed + 50_000 + job.previous
    trace, action_digest = scan.advance_switches(
        job.q, job.action, job.state, job.env, NEIGHBORS,
        ALPHA, GAMMA, job.rounds - job.previous, job.theta,
        bool(job.R), bool(job.S), rng_seed,
    )
    return job, trace, action_digest, rng_seed


def trajectory_row(job: Job, trace: np.ndarray, action_digest: np.ndarray, rng_seed: int,
                   resumed: bool):
    late = analyze.measure(trace)
    late_trace = trace[late["late_start"] // BLOCK:]
    measured = {
        "cooperation_mean": float(late["cooperation_mean"]),
        "environment_mean": float(late["environment_mean"]),
        "cooperation_min": float(late["cooperation_min"]),
        "cooperation_max": float(late["cooperation_max"]),
        "cooperation_span": float(late["cooperation_span"]),
        "environment_min": float(late_trace[:, 1].min()),
        "environment_max": float(late_trace[:, 1].max()),
        "late_start": int(late["late_start"]),
        "observed_rounds": int(late["observed_rounds"]),
        "window_check": bool(late["window_check"]),
        "full_cooperation_mean": float(trace[:, 0].mean()),
        "full_environment_mean": float(trace[:, 1].mean()),
    }
    return {
        "seed": job.seed,
        "theta": job.theta,
        "R": job.R,
        "S": job.S,
        "rounds": job.rounds,
        "previous_rounds": job.previous,
        "new_rounds": job.rounds - job.previous,
        "rng_seed": rng_seed,
        "seed_policy": "continuation interval seed = seed + 50000 + previous_rounds",
        "resumed": resumed,
        "q_shape": list(job.q.shape),
        "q_sha256": digest_array(job.q),
        "q_min": float(job.q.min()),
        "q_max": float(job.q.max()),
        "q_mean": float(job.q.mean()),
        "env_shape": list(job.env.shape),
        "env_sha256": digest_array(job.env),
        "env_min": float(job.env.min()),
        "env_max": float(job.env.max()),
        "env_mean": float(job.env.mean()),
        "action_shape": list(job.action.shape),
        "action_sha256": digest_array(job.action),
        "action_cooperation_count": int(job.action.sum()),
        "action_digest_sha256": digest_array(action_digest),
        "action_digest_first": [int(x) for x in action_digest[:3]],
        "action_digest_last": [int(x) for x in action_digest[-3:]],
        **measured,
    }


def save_condition(theta: float, R: int, S: int, rows, traces, digests, arrays,
                   rounds: int, resumed: bool):
    OUT.mkdir(parents=True, exist_ok=True)
    tag = f"theta_{theta:g}_R{R}S{S}_{rounds // 1000:04d}k"
    np.savez_compressed(
        OUT / f"{tag}.npz",
        trace=np.stack(traces), action_digest=np.stack(digests),
        q=np.stack([item[0] for item in arrays]),
        action=np.stack([item[1] for item in arrays]),
        state=np.stack([item[2] for item in arrays]),
        env=np.stack([item[3] for item in arrays]),
        seed=np.asarray(SEEDS, dtype=np.int64),
        theta=theta, alpha=ALPHA, gamma=GAMMA, block=BLOCK,
        rounds=rounds, resumed=resumed,
    )
    with (OUT / f"{tag}.json").open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2, ensure_ascii=False)
    with (OUT / f"{tag}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_kernel(neighbors: np.ndarray):
    """Verify 11 against the original kernel under identical random draws."""
    for seed in SEEDS:
        original = initialize(neighbors, seed)
        switched = tuple(value.copy() for value in original)
        rng_seed = seed + 50_000
        scan.seed_numba(rng_seed)
        expected = scan.advance_fixed(*original, neighbors, ALPHA, GAMMA, 2_000)
        actual, digest = scan.advance_switches(
            *switched, neighbors, ALPHA, GAMMA, 2_000, 1.0, True, True, rng_seed
        )
        np.testing.assert_array_equal(actual, expected)
        for expected_array, actual_array in zip(original, switched):
            np.testing.assert_array_equal(actual_array, expected_array)
        # The original kernel has no action digest.  Its block cooperation and
        # environment summaries are sufficient for the exact array comparison.
        assert digest.shape == (2_000 // BLOCK,)

    # With S disabled, changing unused rows must not change any result.
    base = list(initialize(neighbors, 4101))
    isolated = [value.copy() for value in base]
    isolated[0][:, :2, :] += 10_000.0
    base[2].fill(2)
    isolated[2].fill(2)
    expected, expected_digest = scan.advance_switches(
        *base, neighbors, ALPHA, GAMMA, 2_000, 0.60, False, False, 54_101
    )
    actual, actual_digest = scan.advance_switches(
        *isolated, neighbors, ALPHA, GAMMA, 2_000, 0.60, False, False, 54_101
    )
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(actual_digest, expected_digest)
    np.testing.assert_array_equal(isolated[0][:, 2, :], base[0][:, 2, :])
    for expected_array, actual_array in zip(base[1:], isolated[1:]):
        np.testing.assert_array_equal(actual_array, expected_array)
    print("verified 11 vs original, single-row read isolation, and matching random stream")


def load_or_initialize(neighbors, seed, theta, R, S, target_rounds, resume):
    if resume:
        candidates = []
        pattern = f"theta_{theta:g}_R{R}S{S}_*k.npz"
        for path in OUT.glob(pattern):
            with np.load(path, allow_pickle=False) as saved:
                previous = int(saved["rounds"])
            if previous < target_rounds:
                candidates.append((previous, path))
        if candidates:
            previous, path = max(candidates, key=lambda item: item[0])
            with np.load(path, allow_pickle=False) as saved:
                index = SEEDS.index(seed)
                return Job(seed, theta, R, S, target_rounds, previous,
                           saved["q"][index].copy(), saved["action"][index].copy(),
                           saved["state"][index].copy(), saved["env"][index].copy())
    q, action, state, env = initialize(neighbors, seed)
    if not S:
        state.fill(2)
    return Job(seed, theta, R, S, target_rounds, 0, q, action, state, env)


def run(theta_values, rounds, workers, resume=False):
    OUT.mkdir(parents=True, exist_ok=True)
    global NEIGHBORS
    NEIGHBORS = scan.init_neighbor(scan.SIDE * scan.SIDE, scan.SIDE)
    jobs = []
    for theta in theta_values:
        for R in (0, 1):
            for S in (0, 1):
                for seed in SEEDS:
                    jobs.append(load_or_initialize(NEIGHBORS, seed, theta, R, S, rounds, resume))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_job, jobs))

    by_condition = {}
    for job, trace, action_digest, rng_seed in results:
        condition = (job.theta, job.R, job.S)
        by_condition.setdefault(condition, []).append((job, trace, action_digest, rng_seed))
    for condition, items in sorted(by_condition.items()):
        theta, R, S = condition
        items.sort(key=lambda item: item[0].seed)
        rows, traces, digests, arrays = [], [], [], []
        for job, trace, digest, rng_seed in items:
            rows.append(trajectory_row(job, trace, digest, rng_seed, resume and job.previous > 0))
            traces.append(trace)
            digests.append(digest)
            arrays.append((job.q, job.action, job.state, job.env))
        save_condition(theta, R, S, rows, traces, digests, arrays, rounds, resume)

    # The 00 action stream is independent of theta when the same initial state
    # and random seed are paired.  Block digests make this check explicit.
    for seed in SEEDS:
        selected = []
        for theta in theta_values:
            path = OUT / f"theta_{theta:g}_R0S0_{rounds // 1000:04d}k.npz"
            with np.load(path, allow_pickle=False) as saved:
                selected.append(saved["action_digest"][seed - SEEDS[0]])
        for digest in selected[1:]:
            np.testing.assert_array_equal(digest, selected[0])
    print(f"saved {len(jobs)} trajectories at {rounds:,} rounds under {OUT}")
    print("00 action digests are identical across all requested theta values")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--theta", type=float, action="append", dest="thetas")
    parser.add_argument("--rounds", type=int, default=SHORT_ROUNDS)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.rounds < BLOCK or args.rounds % BLOCK:
        parser.error(f"--rounds must be a positive multiple of {BLOCK}")
    neighbors = scan.init_neighbor(scan.SIDE * scan.SIDE, scan.SIDE)
    verify_kernel(neighbors)
    if not args.verify_only:
        run(args.thetas or list(THETAS), args.rounds, args.workers, args.resume)


if __name__ == "__main__":
    main()
