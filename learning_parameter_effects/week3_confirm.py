"""Run independent Week 3 controls in shards of (seed, theta) pairs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

import analyze
import scan
from week1_reproduce import ALPHA, GAMMA, digest_array

HERE = Path(__file__).resolve().parent
SEEDS = range(5101, 5121)
THETAS = (0.60, 1.0, 0.35)
ROUNDS = 900_000
PILOT = 180_000
CONDITIONS = (
    "baseline_11", "shared_11", "shared_01", "external_11",
    "mean_10", "mean_11", "boundary_055", "boundary_080",
    "branch_00", "branch_01", "branch_10", "branch_11",
)
FIELDS = ("q", "action", "state", "env")


def copy_arrays(arrays):
    return tuple(a.copy() for a in arrays)


def snapshot(folder, initial, neighbors, seed, theta, reward):
    """Use the Week 2 checkpoint or replay the same single-row trajectory."""
    if folder is None:
        arrays = copy_arrays(initial)
        arrays[2].fill(2)
        scan.advance_switches(*arrays, neighbors, ALPHA, GAMMA, ROUNDS, theta,
                              bool(reward), False, seed + 50_000)
    else:
        with np.load(folder / f"theta_{theta:g}_R{reward}S0_0900k.npz") as data:
            index, = np.flatnonzero(data["seed"] == seed)
            if (data["theta"] != theta or data["rounds"] != ROUNDS
                    or data["alpha"] != ALPHA or data["gamma"] != GAMMA):
                raise ValueError("Incompatible Week 2 snapshot")
            arrays = tuple(data[name][index].copy() for name in FIELDS)
    if not np.all(arrays[2] == 2):
        raise ValueError("Expected a single-row snapshot")
    return arrays


def run(arrays, neighbors, theta, rng_seed, rounds, *, fixed=None, upper=2/3,
        single=False, external=None, external_seed=None):
    state = arrays[2]
    generator = np.random.default_rng(external_seed if external is not None else 0)
    cdf = np.zeros((3, 3))
    if external is not None:
        occupancy, cdf = external
        state[:] = generator.choice(3, size=len(state), p=occupancy)
    mode = 2 if single else int(external is not None)
    trace, digest, pre_env, counts = scan.advance_week3(
        *arrays, neighbors, ALPHA, GAMMA, rounds, theta, int(fixed is not None),
        mode, upper, fixed if fixed is not None else 0., cdf, rng_seed,
        generator, analyze.late_start(rounds))
    visits = counts.sum(axis=1)
    exits = visits - counts.diagonal()
    row = dict(rng_seed=rng_seed, pre_env=pre_env, fixed_r=fixed, upper=upper if mode == 0 else None,
               external_seed=external_seed, **analyze.measure(trace))
    for i in range(3):
        row[f"visits_{i}"] = visits[i]
        row[f"fraction_{i}"] = visits[i] / visits.sum()
        row[f"dwell_{i}"] = visits[i] / exits[i] if exits[i] else None
        for j in range(3):
            row[f"n{i}{j}"] = counts[i, j]
    payload = dict(zip(FIELDS, arrays), trace=trace, action_digest=digest)
    row.update({name + "_sha256": digest_array(a) for name, a in payload.items()})
    return row, payload, counts


def markov(counts):
    # Symmetrize adjacent flows to enforce stationarity. Exit rates can
    # change slightly because the pilot window has unmatched endpoints.
    visits = counts.sum(axis=1)
    if (visits == 0).any():
        raise ValueError("Pilot did not visit all rows")
    occupancy = visits / visits.sum()
    flows = (counts + counts.T) / 2
    np.fill_diagonal(flows, 0)
    np.fill_diagonal(flows, visits - flows.sum(axis=1))
    probabilities = flows / visits[:, None]
    if (probabilities < 0).any():
        raise ValueError("Invalid pilot transition probabilities")
    np.testing.assert_allclose(occupancy @ probabilities, occupancy)
    return occupancy, probabilities.cumsum(axis=1)


def experiment(item):
    seed, theta, initial, independent, neighbors, folder, out = item
    cal_seed = seed + 1000
    pilot, _, counts = run(independent, neighbors, theta, cal_seed + 50_000, PILOT)
    external = markov(counts)
    fixed_mean = scan.R_MIN + (scan.R_MAX - scan.R_MIN) * pilot["pre_env"]
    pilot.update(seed=seed, theta=theta, calibration_seed=cal_seed, calibrated_r=fixed_mean)
    order_seed = seed + 710_000 + round(theta * 100)
    order = np.random.default_rng(order_seed).permutation(CONDITIONS)
    starts = {}
    rows = []
    for position, name in enumerate(order):
        opts = {}
        stream = seed + 50_000
        if name.startswith("branch"):
            reward = int(name[-2])
            if reward not in starts:
                starts[reward] = snapshot(folder, initial, neighbors, seed, theta, reward)
            arrays = copy_arrays(starts[reward])
            stream += ROUNDS
            opts["single"] = name[-1] == "0"
            if not reward:
                opts["fixed"] = scan.R_MAX
        else:
            arrays = copy_arrays(initial)
            if name == "external_11":
                opts.update(external=external, external_seed=seed + 900_000 + round(theta * 100))
            elif name == "shared_01":
                opts["fixed"] = scan.R_MAX
            elif name.startswith("mean"):
                opts.update(fixed=fixed_mean, single=name == "mean_10")
            elif name.startswith("boundary"):
                opts["upper"] = int(name[-3:]) / 100
        if name.startswith(("shared", "branch")):
            arrays[0][:, :2, :] = arrays[0][:, 2:3, :]
        q_start, env_start = digest_array(arrays[0]), digest_array(arrays[3])
        row, payload, _ = run(arrays, neighbors, theta, stream, ROUNDS, **opts)
        row.update(seed=seed, theta=theta, condition=name, position=position,
                   pretrain_rounds=ROUNDS if name.startswith("branch") else 0,
                   initial_q_sha256=q_start, initial_env_sha256=env_start)
        np.savez_compressed(out / f"{seed}_{theta:g}_{name}.npz", seed=seed, theta=theta,
                            condition=name, rng_seed=stream, **payload)
        rows.append(row)
    print(f"Completed {seed} theta={theta:g}", flush=True)
    return pilot, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--seed-start", type=int, default=min(SEEDS))
    parser.add_argument("--seed-end", type=int, default=max(SEEDS))
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--count", type=int)
    parser.add_argument("--snapshots", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.workers < 1 or not min(SEEDS) <= args.seed_start <= args.seed_end <= max(SEEDS)
            or args.offset < 0 or (args.count is not None and args.count <= 0)):
        parser.error("Invalid worker count or shard")
    pairs = [(seed, theta) for seed in range(args.seed_start, args.seed_end + 1) for theta in THETAS]
    pairs = pairs[args.offset:][:args.count]
    if not pairs:
        parser.error("Empty shard")
    args.output.mkdir(parents=True, exist_ok=True)
    neighbors = scan.init_neighbor(scan.SIDE**2, scan.SIDE)
    # The notebook initializer uses NumPy's process-global random state.
    jobs = [(s, t, scan.initial(neighbors, s), scan.initial(neighbors, s + 1000),
             neighbors, args.snapshots, args.output) for s, t in pairs]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(pool.map(experiment, jobs))
    pd.DataFrame([p for p, _ in results]).to_csv(args.output / "week3_calibration.csv", index=False)
    pd.DataFrame([r for _, rows in results for r in rows]).to_csv(
        args.output / "week3_trajectory.csv", index=False)


if __name__ == "__main__":
    main()
