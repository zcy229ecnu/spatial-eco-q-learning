"""Run the WP0 trajectories and classify each one.

    python wp0_baseline/run.py ensemble   # L = 50, 100, 200; 12 seeds; dynamic and fixed environment
    python wp0_baseline/run.py scan       # replay all 384 trajectories of the parameter scan

One small file per trajectory is kept in checkpoints/, so an interrupted run can be resumed.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from engine import BLOCK, DELTA, ROOT, advance, start
from regimes import WAVE, classify, describe

HERE = Path(__file__).resolve().parent
CACHE = HERE / "checkpoints"
REFERENCE = ROOT / "reference"

SIDES = (50, 100, 200)
ENSEMBLE_SEEDS = tuple(range(2026, 2038))
# The four parameter pairs tabulated in the README. The slowest cycle, about 20,000 rounds at
# alpha = 0.1 and gamma = 0.996, needs the longest run.
POINTS = {(0.1, 0.1): 200_000, (0.1, 0.9): 400_000, (0.1, 0.996): 600_000, (0.5, 0.996): 400_000}
SNAPSHOTS = 6


def simulate(side, alpha, gamma, seed, targets, fixed_environment):
    """Follow one seed through its continuation targets with the scan's random streams."""
    fields = start(side, seed, fixed_environment)
    delta = 0.0 if fixed_environment else DELTA
    traces, maps, done = [], [], 0
    for target in targets:
        trace, counts = advance(*fields, side, alpha, gamma, delta, target - done,
                                seed + 50_000 + done, True)
        traces.append(trace)
        maps.append(counts)
        done = target
    if fixed_environment:
        assert (fields[3] == 1.0).all()
    return np.concatenate(traces), np.concatenate(maps)


def run_job(job):
    path = CACHE / job["name"]
    if path.exists():
        return 0.0
    started = perf_counter()
    trace, maps = simulate(*(job[key] for key in (
        "side", "alpha", "gamma", "seed", "targets", "fixed_environment")))
    row = {key: job[key] for key in ("alpha", "gamma", "side", "fixed_environment", "seed")}
    row.update(describe(trace, maps))
    period = row["local_period_rounds"]
    step = max(1, int(period / BLOCK) // SNAPSHOTS) if np.isfinite(period) else 20
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        temporary, row=json.dumps(row, default=lambda value: value.item()),
        trace=trace.astype(np.float32), snapshots=maps[::-1][::step][:SNAPSHOTS][::-1],
        snapshot_step=step * BLOCK,
    )
    temporary.replace(path)
    return perf_counter() - started


def ensemble_jobs():
    for (alpha, gamma), rounds in POINTS.items():
        for side in SIDES:
            for fixed in (False, True):
                for seed in ENSEMBLE_SEEDS:
                    kind = "fixed" if fixed else "dynamic"
                    yield dict(name=f"ensemble_{kind}_L{side}_a{alpha:g}_g{gamma:g}_s{seed}.npz",
                               side=side, alpha=alpha, gamma=gamma, seed=seed, targets=(rounds,),
                               fixed_environment=fixed)


def scan_jobs():
    """The reference schedule: every stage reseeds the stream, as scan.py --reproduce does."""
    cells = pd.read_csv(REFERENCE / "parameter_summary.csv", encoding="utf-8-sig")
    stages = sorted(cells["rounds"].unique())
    for cell in cells.itertuples():
        targets = tuple(int(stage) for stage in stages if stage <= cell.rounds)
        for seed in (2026, 2027, 2028):
            yield dict(name=f"scan_a{cell.alpha:g}_g{cell.gamma:g}_s{seed}.npz", side=50,
                       alpha=cell.alpha, gamma=cell.gamma, seed=seed, targets=targets,
                       fixed_environment=False)


def collect(jobs):
    """Read the statistics of every run. Labels are rebuilt so that they follow regimes.py."""
    rows = []
    for job in jobs:
        with np.load(CACHE / job["name"], allow_pickle=False) as saved:
            row = json.loads(saved["row"].item())
        row["regime"], row["subtype"] = classify(
            row["local_sd"], row["synchrony"], [row[f"synchrony_w{k}"] for k in (1, 2, 3)],
            row["rhythm"], row,
        )
        if row["regime"] == WAVE and not np.isfinite(row["defect_frames"]):
            raise ValueError(f"{job['name']} has no phase statistics. Delete it and run again.")
        rows.append(row)
    return pd.DataFrame(rows)


def check_against_reference(runs):
    """The replay must reproduce the published statistics of every trajectory."""
    published = pd.read_csv(REFERENCE / "per_seed_results.csv", encoding="utf-8-sig")
    merged = runs.merge(published, on=["alpha", "gamma", "seed"], suffixes=("", "_ref"), validate="1:1")
    assert len(merged) == len(published) == len(runs)
    for name in ("rounds", "cooperation_mean", "cooperation_span", "environment_mean", "drops",
                 "median_gap_rounds"):
        np.testing.assert_allclose(merged[name].astype(float), merged[f"{name}_ref"].astype(float),
                                   rtol=0, atol=1e-9, err_msg=name)
    print(f"All {len(runs)} replayed trajectories match per_seed_results.csv.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiment", choices=("ensemble", "scan"))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    jobs = list(ensemble_jobs() if args.experiment == "ensemble" else scan_jobs())
    # Longest first keeps the workers evenly loaded until the end.
    pending = sorted((job for job in jobs if not (CACHE / job["name"]).exists()),
                     key=lambda job: -job["side"] ** 2 * job["targets"][-1])
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for count, future in enumerate(as_completed([pool.submit(run_job, job) for job in pending]), 1):
            future.result()
            if count % 12 == 0 or count == len(pending):
                print(f"{count}/{len(pending)} trajectories, {(perf_counter() - started) / 60:.1f} min", flush=True)
    runs = collect(jobs)
    if args.experiment == "scan":
        check_against_reference(runs)
    output = REFERENCE / f"wp0_{args.experiment}_per_seed.csv"
    runs.to_csv(output, index=False, encoding="utf-8-sig")
    print(f"Wrote {output.relative_to(ROOT)}", flush=True)


if __name__ == "__main__":
    main()
