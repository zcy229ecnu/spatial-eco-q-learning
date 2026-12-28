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
from transition import JUMP

OUT = CACHE / "phases"
SETTLE, WATCH, STEP = 100_000, 300_000, 1_000


def label(*values):
    return "_".join(f"{v:g}" if isinstance(v, (int, float)) else v for v in values)


def front(job):
    p, seed = job
    path = OUT / f"front_{label(p.delta, p.r_max, p.L, seed)}.json"
    if path.exists():
        return
    side, phases = p.L, []
    for kind in ("cooperative", "defective"):
        lattice = start(p, seed, kind)
        trace, _, _ = lattice.advance(SETTLE // STEP, STEP, fields=False)
        phases.append((lattice, trace[len(trace) // 2:, 0]))
    levels = [float(part.mean()) for _, part in phases]
    half = side // 2
    mixed = Lattice(p, np.zeros((side * side, 6)), np.zeros(side * side), seed + 500)
    for k, (lattice, _) in enumerate(phases):
        rows = slice(half) if k == 0 else slice(half, side)
        mixed.q[:, rows] = lattice.q[:, rows]
        mixed.env[rows] = lattice.env[rows]
    height = []
    for _ in range(WATCH // STEP):
        trace, _, _ = mixed.advance(1, STEP, fields=False)
        height.append(float(trace[0, 0]))
        filled = (height[-1] - levels[1]) / max(levels[0] - levels[1], 1e-9)
        if len(height) > 5 and not 0.08 < filled < 0.92:
            break
    path.write_text(json.dumps({**p.__dict__, "seed": seed, "high": levels[0], "low": levels[1],
                                "drift_high": float(phases[0][1][-10:].mean() - phases[0][1][:10].mean()),
                                "drift_low": float(phases[1][1][-10:].mean() - phases[1][1][:10].mean()),
                                "step": STEP, "height": height,
                                "rows": mixed.view(mixed.env).mean(axis=1).round(4).tolist()}))


def series(job):
    p, seed, kind, rounds = job
    path = OUT / f"series_{label(p.delta, p.r_max, p.L, seed)}_{kind}_{rounds}.npz"
    if path.exists():
        return
    lattice = start(p, seed, kind)
    trace, _, _ = lattice.advance(rounds // 200, 200, fields=False)
    np.savez_compressed(path, trace=trace[:, :2].astype(np.float32))


FRONTS = {0.001: (4.3, 4.35, 4.4, 4.5, 4.6, 4.8, 5.0, 5.2), 0.003: (4.4, 4.5, 4.6, 4.7, 4.8, 5.0, 5.2),
          0.01: (4.6, 4.65, 4.7, 4.75, 4.8, 4.9, 5.0, 5.2), 0.03: (4.8, 4.85, 4.9, 4.95, 5.0, 5.1, 5.2),
          0.1: (4.94, 4.97, 5.0, 5.03, 5.06, 5.1, 5.14)}


def jobs(group):
    if group == "fronts":
        return front, [(replace(JUMP, delta=d, r_max=r, L=200), 2026) for d, rs in FRONTS.items() for r in rs]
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
