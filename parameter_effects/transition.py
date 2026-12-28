"""Order of the cooperation transition in the (r_max, delta) plane.

    python parameter_effects/transition.py plane

Every point is run from a cooperative and a defective start, so that hysteresis shows directly.
Runs are stored like those of experiments.py and can be resumed.
"""

import argparse
from multiprocessing import Pool
import os
from time import perf_counter

import numpy as np

from experiments import RUNS, name_of, run
from model import Parameters, replace

BOTH = ("cooperative", "defective")
JUMP = Parameters(alpha=0.1, gamma=0.9)              # learning point with a bistable range
WAVE = Parameters(alpha=0.5, gamma=0.996, L=100)     # learning point with spiral waves
# delta > 1 is well defined because the environment is clipped to [0, 1]. For delta >= 10 it is
# full or empty after every round, which is the limit of immediate feedback.
DELTAS = (0.001, 0.003, 0.006, 0.01, 0.03, 0.1, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 4.0, 10.0)


def jobs(group):
    if group == "plane":
        points = [replace(JUMP, delta=d, r_max=round(4.2 + 0.1 * k, 3)) for d in DELTAS for k in range(15)]
        return [(p, 2026, 600_000, kind) for p in points for kind in BOTH]
    if group == "wave_plane":
        points = [replace(WAVE, delta=d, r_max=r) for d in (0.001, 0.01, 0.03, 0.1, 0.3, 1.0, 2.0, 10.0)
                  for r in (4.2, 4.4, 4.6, 4.7, 4.8, 4.9, 5.0, 5.2, 5.4, 6.0)]
        return [(p, 2026, 600_000, kind) for p in points for kind in BOTH]
    if group == "edge":            # where hysteresis ends
        points = [replace(JUMP, L=100, delta=d, r_max=round(4.90 + 0.02 * k, 3))
                  for d in (0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.22, 0.25, 0.3) for k in range(14)]
        return [(p, 2026, 600_000, kind) for p in points for kind in BOTH]
    if group == "wave_edge":
        points = [replace(WAVE, delta=d, r_max=round(4.50 + 0.02 * k, 3))
                  for d in (0.02, 0.03, 0.04, 0.05, 0.06, 0.08) for k in range(18)]
        return [(p, 2026, 600_000, kind) for p in points for kind in BOTH]
    if group == "wave_order":      # spatial order; the cooperative start would favour synchrony
        points = [replace(WAVE, delta=d, r_max=r)
                  for d in (0.001, 0.003, 0.01, 0.03, 0.06, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0, 2.0, 10.0)
                  for r in (4.2, 4.4, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.4, 5.7, 6.0, 7.0, 8.0, 12.0, 16.0)]
        return [(p, 2026, 600_000, "defective") for p in points]
    if group == "other_planes":    # does the end of hysteresis move with the learning parameters?
        points = [replace(Parameters(alpha=a, gamma=g), delta=d, r_max=round(r, 3))
                  for a, g, low, high in ((0.1, 0.1, 4.6, 5.8), (0.1, 0.996, 4.0, 5.2))
                  for d in (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0) for r in np.arange(low, high + 0.01, 0.1)]
        return [(p, 2026, 600_000 if p.gamma < 0.9 else 900_000, kind) for p in points for kind in BOTH]
    if group == "wave_check":      # more seeds, a larger lattice, random starts
        near = [replace(WAVE, delta=d, r_max=r) for d in (0.01, 0.1, 0.3, 0.5, 1.0)
                for r in (4.6, 4.7, 4.8, 4.9, 5.0, 5.2, 5.4, 5.7, 6.0, 7.0, 8.0, 12.0)]
        large = [replace(WAVE, L=200, delta=d, r_max=r) for d, rs in
                 {0.01: (4.7, 4.8, 5.0), 0.1: (4.9, 5.2, 5.4), 0.3: (5.2, 5.7, 6.0, 7.0), 0.5: (6.0, 7.0, 8.0),
                  1.0: (6.0, 8.0, 12.0, 16.0), 2.0: (8.0, 16.0)}.items() for r in rs]
        return [(p, seed, 600_000, "random") for p in near for seed in (2027, 2028)] \
            + [(p, 2026, 600_000, "random") for p in large]
    raise ValueError(f"Unknown group {group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        todo = [job for job in jobs(group) if not (RUNS / f"{name_of(job)}.json").exists()]
        todo = [todo[k] for k in np.random.default_rng(0).permutation(len(todo))]
        began = perf_counter()
        print(f"{group}: {len(todo)} runs", flush=True)
        with Pool(args.workers) as pool:
            for done, _ in enumerate(pool.imap_unordered(run, todo), 1):
                if done % 40 == 0 or done == len(todo):
                    print(f"{group} {done}/{len(todo)} {(perf_counter() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
