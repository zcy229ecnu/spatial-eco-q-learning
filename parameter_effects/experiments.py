"""Scan every parameter of the model. One file per run, so an interrupted scan can be resumed.

    python parameter_effects/experiments.py waves maps learning ensembles checks
"""

import argparse
import json
from multiprocessing import Pool
import os
from time import perf_counter

import numpy as np

from measure import describe, settled
from model import BLOCK, CACHE, Parameters, replace, start

RUNS = CACHE / "runs"
MAX_EXTENSION = 4       # a run that fails the stationarity check is doubled up to this factor
FIRST_SEED = 2026

# Learning parameters: the four representative points of the README.
POINTS = {"wave": (0.5, 0.996), "slow": (0.1, 0.996), "dips": (0.1, 0.9), "calm": (0.1, 0.1)}
ROUNDS = {"wave": 900_000, "slow": 1_800_000, "dips": 900_000, "calm": 900_000}

THETA = (0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85,
         0.9, 1.0, 1.25, 1.5, 2.0, 3.0, 5.0, 9.0)
R_MAX = (4.0, 4.2, 4.4, 4.5, 4.6, 4.7, 4.8, 4.9, 5.0, 5.1, 5.2, 5.3, 5.4, 5.6, 5.8, 6.0, 6.5, 7.0,
         7.5, 8.0, 8.5, 9.0, 10.0, 11.0, 12.0, 14.0, 16.0, 20.0)
EPSILON = (0.0005, 0.001, 0.002, 0.003, 0.005, 0.007, 0.01, 0.015, 0.02, 0.03, 0.04, 0.06, 0.08,
           0.1, 0.15, 0.2, 0.3, 0.5)
R_MIN = (0.0, 1.0, 2.0, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0)
DELTA = (0.001, 0.003, 0.01, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0)
DIFFUSION = (0.0, 0.0003, 0.001, 0.003, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.25)
SIDES = (20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 200)
ACTIVE = 0.6            # theta at which the environment leaves its upper bound


def one_at_a_time(base):
    """Vary one ecological parameter. At theta = 1 the environment is saturated, so r_min, delta
    and D are also scanned at theta = ACTIVE, where it is not."""
    active = replace(base, theta=ACTIVE)
    points = [replace(base, theta=v) for v in THETA] + [replace(base, r_max=v) for v in R_MAX]
    points += [replace(base, epsilon=v) for v in EPSILON]
    points += [replace(base, r_min=v) for v in (0.0, 2.0, 4.0, 6.0, 8.0)]
    points += [replace(base, delta=v) for v in (0.001, 0.01, 0.1, 1.0)]
    points += [replace(base, D=v) for v in (0.0, 0.01, 0.1, 0.25)]
    points += [replace(base, c=v) for v in (0.1, 1.0, 10.0)]
    points += [replace(active, r_min=v) for v in R_MIN] + [replace(active, delta=v) for v in DELTA]
    points += [replace(active, D=v) for v in DIFFUSION]
    return list(dict.fromkeys(points))


def jobs_of(points, seeds, rounds, kind="random"):
    return [(p, FIRST_SEED + k, rounds, kind) for p in points for k in range(seeds)]


def jobs(group):
    learn = {name: Parameters(alpha=a, gamma=g) for name, (a, g) in POINTS.items()}
    wave = replace(learn["wave"], L=100)
    if group == "waves":           # L = 100, where spirals form
        return jobs_of(one_at_a_time(wave), 3, ROUNDS["wave"])
    if group == "sizes":
        return [job for name in ("wave", "slow") for job in
                jobs_of([replace(learn[name], L=side) for side in SIDES if side <= (200 if name == "wave" else 100)],
                        8 if name == "wave" else 4, ROUNDS[name])]
    if group == "ensembles":       # L = 50: probability of global synchrony
        return jobs_of(one_at_a_time(learn["wave"]), 6, ROUNDS["wave"])
    if group == "levels":          # L = 50: the other three learning points
        return [job for name in ("calm", "dips", "slow")
                for job in jobs_of(one_at_a_time(learn[name]), 2, ROUNDS[name])]
    if group == "starts":          # does the late state depend on the start?
        base = [replace(p, theta=v) for p in (wave, learn["calm"], learn["dips"]) for v in THETA]
        base += [replace(p, r_max=v) for p in (wave, learn["calm"], learn["dips"]) for v in R_MAX]
        return [job for kind in ("cooperative", "defective") for job in jobs_of(base, 1, 900_000, kind)]
    if group == "maps":            # L = 100, two ecological parameters together
        thetas = (0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.9, 1.0, 1.5, 3.0)
        r_maxs = (4.4, 4.7, 4.9, 5.0, 5.1, 5.2, 5.4, 5.7, 6.0, 7.0, 8.0, 10.0, 12.0, 16.0)
        epsilons = (0.001, 0.002, 0.004, 0.007, 0.01, 0.02, 0.03, 0.05, 0.08, 0.12, 0.2, 0.3)
        diffusions = (0.0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2)
        points = [replace(wave, theta=t, r_max=r) for t in thetas for r in r_maxs]
        points += [replace(wave, epsilon=e, r_max=r) for e in epsilons for r in r_maxs]
        points += [replace(wave, theta=t, D=d) for t in thetas[:13] for d in diffusions]
        return jobs_of(list(dict.fromkeys(points)), 1, 600_000)
    if group == "refine":          # values added where the first pass showed a change
        active = replace(wave, theta=ACTIVE)
        points = [replace(wave, delta=v) for v in DELTA] + [replace(wave, r_min=v) for v in (0.5, 1.0, 1.5)]
        points += [replace(active, r_min=v) for v in (2.25, 2.5, 2.75)]
        points += [replace(wave, epsilon=v) for v in (0.12, 0.175, 0.225, 0.25)]
        points += [replace(wave, theta=v) for v in (0.525, 0.575, 0.625, 0.675, 0.725, 0.775, 0.825)]
        points += [replace(wave, r_max=v) for v in (4.65, 4.75, 4.85, 4.95, 5.05)]
        return jobs_of(points, 3, ROUNDS["wave"])
    if group == "causes":          # state switching (3 or 1 states) x payoff feedback (r_min = 4 or 8)
        return jobs_of([replace(wave, theta=t, states=s, r_min=r) for t in (0.4, 0.5, 0.6, 0.7, 0.8)
                        for s in (3, 1) for r in (4.0, 8.0)]
                       + [replace(wave, delta=d, states=1) for d in (0.3, 0.5, 1.0)], 3, ROUNDS["wave"])
    if group == "large":           # L = 200: is the loss of spirals a finite-size effect?
        big = replace(learn["wave"], L=200)
        points = [replace(big, epsilon=v) for v in (0.0005, 0.001, 0.002, 0.003, 0.005, 0.1, 0.15, 0.2)]
        points += [replace(big, theta=v) for v in (0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8)]
        points += [replace(big, r_max=v) for v in (4.9, 5.0, 5.1, 5.2, 5.4, 6.0)]
        points += [replace(big, theta=ACTIVE, D=v) for v in (0.01, 0.05, 0.1, 0.25)]
        return jobs_of(points, 2, 600_000)
    if group == "dilemma":         # r_max = 4.8 < 5: do the parameters that are idle at r_max = 8 matter?
        def around(base):
            return ([replace(base, D=v) for v in (0.0, 0.001, 0.005, 0.02, 0.05, 0.1, 0.15, 0.25)]
                    + [replace(base, delta=v) for v in (0.003, 0.01, 0.02, 0.05, 0.3, 1.0)]
                    + [replace(base, r_min=v) for v in (2.0, 3.0, 4.4, 4.8)]
                    + [replace(base, epsilon=v) for v in (0.001, 0.003, 0.03, 0.1)]
                    + [replace(base, theta=v) for v in (0.6, 0.8, 1.5, 3.0, 9.0)])
        hard = replace(wave, r_max=4.8)
        return (jobs_of(around(hard), 2, ROUNDS["wave"])
                + [job for name in ("slow", "dips", "calm")
                   for job in jobs_of(around(replace(learn[name], r_max=4.8)), 2, 900_000)])
    if group == "dilemma_large":   # L = 200: are there intact spirals below r_max = 5?
        hard = replace(learn["wave"], L=200, r_max=4.8)
        points = [replace(hard, D=v) for v in (0.0, 0.005, 0.02, 0.05, 0.1, 0.25)]
        points += [replace(hard, delta=v) for v in (0.003, 0.01, 0.05)]
        points += [replace(hard, theta=v) for v in (1.5, 3.0, 9.0)]
        # The environment is saturated at theta = 9: how far below 5 does the wave reach?
        points += [replace(hard, theta=9.0, r_max=v) for v in (4.4, 4.6, 4.7, 4.9, 5.0, 5.2)]
        return jobs_of(points, 3, 600_000)
    if group == "learning":        # L = 50, finer than the published 8 x 16 grid
        alphas = (0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
        gammas = (0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.88, 0.9, 0.92, 0.94, 0.955, 0.97,
                  0.98, 0.985, 0.99, 0.993, 0.996, 0.998, 0.999)
        out = []
        for a in alphas:
            for g in gammas:
                scale = max(1.0, 0.1 / a) * (2 if g >= 0.98 and a <= 0.2 else 1)
                out += jobs_of([Parameters(alpha=a, gamma=g)], 2, int(np.ceil(18 * scale)) * 50_000)
        return out
    raise ValueError(f"Unknown group {group}")


def name_of(job):
    p, seed, rounds, kind = job
    values = "_".join(f"{key}{getattr(p, key):g}" for key in
                      ("alpha", "gamma", "epsilon", "theta", "delta", "D", "r_min", "r_max", "c", "L"))
    if p.states != 3:
        values += f"_states{p.states}"
    return f"{values}_{kind}_s{seed}_t{rounds}"


def run(job):
    path = RUNS / f"{name_of(job)}.json"
    if path.exists():
        return path.name, 0.0
    p, seed, rounds, kind = job
    began = perf_counter()
    lattice, traces, fields = start(p, seed, kind), [], []
    while True:
        trace, patches, _ = lattice.advance(max(rounds, lattice.rounds) // BLOCK)
        traces.append(trace)
        fields.append(patches)
        trace, patches = np.concatenate(traces), np.concatenate(fields)
        check = settled(trace, patches)
        if check["window_check"] or lattice.rounds >= MAX_EXTENSION * rounds:
            break
    row, signal = describe(trace, patches, null_seed=seed)
    row = {**p.__dict__, "seed": seed, "start": kind, "base_rounds": rounds, **row, **check}
    row = {k: (v.item() if isinstance(v, np.generic) else v) for k, v in row.items()}
    blank = np.zeros((0, 0))
    np.savez_compressed(path.with_suffix(".npz"), trace=trace[-24_000:].astype(np.float32),
                        frames=patches[-1:], environment=lattice.view(lattice.env).astype(np.float32),
                        phase=np.angle(signal[-1]).astype(np.float32) if signal is not None else blank)
    temporary = path.with_suffix(f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(row))
    temporary.replace(path)
    return path.name, perf_counter() - began


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    RUNS.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        todo = [job for job in jobs(group) if not (RUNS / f"{name_of(job)}.json").exists()]
        # Parts of every scan arrive early when the order is mixed.
        todo = [todo[k] for k in np.random.default_rng(0).permutation(len(todo))]
        began = perf_counter()
        print(f"{group}: {len(todo)} runs", flush=True)
        with Pool(args.workers) as pool:
            for done, _ in enumerate(pool.imap_unordered(run, todo), 1):
                if done % 50 == 0 or done == len(todo):
                    print(f"{group} {done}/{len(todo)} {(perf_counter() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
