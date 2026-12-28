"""Two tests of the transition order that do not rest on where a run happens to stop.

    python parameter_effects/phases.py fronts fluctuations

fronts        Half of the lattice in the cooperative phase, half in the defective one. The sign of the
              front velocity tells which phase wins; zero marks coexistence.
fluctuations  Long series of the lattice means for several L: variance times L^2, Binder cumulant and
              histogram, from which a critical point, coexistence and a crossover can be told apart.
"""

import argparse
import json
from multiprocessing import Pool
import os
from time import perf_counter

import numpy as np

from model import CACHE, Lattice, Parameters, replace, start
from transition import JUMP, WAVE

OUT = CACHE / "phases"
SETTLE, WATCH, STEP = 600_000, 300_000, 2_000


def label(*values):
    return "_".join(f"{v:g}" if isinstance(v, (int, float)) else v for v in values)


def crossings(rows, middle):
    """Positions of the two fronts: the row profile, smoothed over 9 rows, crosses middle."""
    kernel = np.ones(9) / 9
    smooth = np.convolve(np.concatenate([rows[-4:], rows, rows[:4]]), kernel, "valid")
    above = smooth > middle
    return int(above.sum()), int((above != np.roll(above, 1)).sum())


def front(job):
    """Each phase settles alone on 100 x 100; two copies side by side fill one half of 200 x 200."""
    p, seed = job
    path = OUT / f"front_{label(p.alpha, p.gamma, p.delta, p.r_max, seed)}.json"
    if path.exists():
        return
    small, phases = replace(p, L=100), []
    for kind in ("cooperative", "defective"):
        lattice = start(small, seed, kind)
        trace, _, _ = lattice.advance(SETTLE // STEP, STEP, fields=False)
        phases.append((lattice, trace[-len(trace) // 3:]))
    levels = np.array([part.mean(axis=0) for _, part in phases])
    mixed = Lattice(replace(p, L=200), np.zeros((40_000, 6)), np.zeros(40_000), seed + 500)
    for k, (lattice, _) in enumerate(phases):
        rows = slice(100 * k, 100 * k + 100)
        mixed.view(mixed.q)[:, rows] = np.tile(lattice.view(lattice.q), (1, 1, 2))
        mixed.view(mixed.env)[rows] = np.tile(lattice.view(lattice.env), (1, 2))
    size, count, profiles = [], [], []
    for _ in range(WATCH // STEP):
        _, patches, _ = mixed.advance(STEP // 50, 50)
        rows = np.repeat(patches.mean(axis=(0, 2)) / (4 * 50), 2)
        found = crossings(rows, levels[:, 0].mean())
        size.append(found[0]); count.append(found[1]); profiles.append(rows[::2])
        if not 20 < size[-1] < 180:
            break
    path.write_text(json.dumps({**p.__dict__, "seed": seed, "high": levels[0, 0], "low": levels[1, 0],
                                "step": STEP, "size": size, "fronts": count,
                                "profile": np.mean(profiles[-20:], axis=0).round(4).tolist()}))


def series(job):
    p, seed, kind, rounds = job
    path = OUT / f"series_{label(p.alpha, p.gamma, p.delta, p.r_max, p.L, seed)}_{kind}_{rounds}.npz"
    if path.exists():
        return
    lattice = start(p, seed, kind)
    trace, _, _ = lattice.advance(rounds // 200, 200, fields=False)
    np.savez_compressed(path, trace=trace[:, :2].astype(np.float32))


FRONTS = {0.001: (4.4, 4.45, 4.5, 4.55, 4.6, 4.8, 5.0), 0.003: (4.5, 4.6, 4.65, 4.7, 4.75, 4.8, 5.0),
          0.01: (4.7, 4.75, 4.8, 4.85, 4.9, 5.0, 5.1), 0.03: (4.9, 4.94, 4.98, 5.02, 5.06, 5.1, 5.2),
          0.1: (4.96, 4.98, 5.0, 5.02, 5.04, 5.06, 5.08)}


def jobs(group):
    if group == "fronts":
        return front, [(replace(JUMP, delta=d, r_max=r), 2026) for d, rs in FRONTS.items() for r in rs]
    if group == "fronts_end":      # close to the end of hysteresis
        return front, [(replace(JUMP, delta=d, r_max=r), 2026) for d, rs in
                       {0.14: (5.0, 5.01, 5.02, 5.03, 5.04, 5.06), 0.18: (5.01, 5.02, 5.03, 5.04, 5.05),
                        0.2: (5.02, 5.03, 5.04)}.items() for r in rs]
    if group == "fluctuations":
        centre = {0.16: 5.03, 0.2: 5.03, 0.25: 5.0, 0.3: 4.98, 0.4: 4.92}
        return series, [(replace(JUMP, delta=d, r_max=round(r + 0.01 * k, 3), L=side), 2026, kind, 4_000_000)
                        for d, r in centre.items() for k in (-2, -1, 0, 1, 2) for side in (32, 64, 128)
                        for kind in ("cooperative", "defective")]
    if group == "lifetimes":        # do both phases survive 4 million rounds at the same r_max?
        points = {0.1: (5.05, 5.07, 5.09, 5.11), 0.13: (5.05, 5.06, 5.07, 5.08),
                  0.16: (5.055, 5.06, 5.065, 5.07), 0.18: (5.035, 5.04, 5.045, 5.05)}
        return series, [(replace(JUMP, delta=d, r_max=r, L=side), 2026, kind, 4_000_000) for d, rs in points.items()
                        for r in rs for side in (128, 64) for kind in ("cooperative", "defective")]
    if group == "fluctuations_wave":
        points = {0.03: (4.64, 4.65, 4.66, 4.67), 0.05: (4.71, 4.72, 4.73, 4.74), 0.08: (4.76, 4.78, 4.8, 4.82)}
        return series, [(replace(WAVE, delta=d, r_max=r, L=side), 2026, kind, 1_600_000) for d, rs in points.items()
                        for r in rs for side in (32, 64, 128) for kind in ("cooperative", "defective")]
    raise ValueError(f"Unknown group {group}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("groups", nargs="+")
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for group in args.groups:
        work, todo = jobs(group)
        todo = [todo[k] for k in np.random.default_rng(0).permutation(len(todo))]
        began = perf_counter()
        print(f"{group}: {len(todo)} runs", flush=True)
        with Pool(args.workers) as pool:
            for done, _ in enumerate(pool.imap_unordered(work, todo), 1):
                if done % 10 == 0 or done == len(todo):
                    print(f"{group} {done}/{len(todo)} {(perf_counter() - began) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
