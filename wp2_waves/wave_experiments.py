"""Run the WP2 simulations: waves, ring, sync and long.

    python wp2_waves/wave_experiments.py            # all four
    python wp2_waves/wave_experiments.py waves ring

waves  Period, wavelength, front speed and spiral cores of the wave state on large lattices.
ring   One plane wave on a narrow ring that is shortened step by step. Gives the period at every
       wavelength and the shortest ring that carries a wave, i.e. front speed times refractory time.
sync   Random starts on lattices of many sizes. Gives the share of synchronous runs.
long   Long runs. Gives the lifetime of the wave state, and what a synchronous start turns into.

One small file per run is kept in checkpoints/, so an interrupted run can be resumed.
Tables are written to reference/wp2_*.csv. The waves runs on L = 200 need 3 GB per worker.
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

from kernel import ROOT, advance, random_start, seed_numba
from measure import (
    analytic_signal, core_charges, front_speeds, link, local_period, smooth, synchrony,
    torus_winding, wavelength,
)

HERE = Path(__file__).resolve().parent
CACHE = HERE / "checkpoints"
REFERENCE = ROOT / "reference"

# (alpha, gamma, epsilon) and a rough period of the waves in rounds. The rough period only sets
# the sampling block and the length of the runs. Measured periods are in the tables.
BASE = (0.5, 0.996, 0.01)
SLOW = (0.1, 0.996, 0.01)
PERIODS = {
    (0.05, 0.996, 0.01): 19_000, SLOW: 9_600, (0.2, 0.996, 0.01): 4_800,
    (0.3, 0.996, 0.01): 3_200, BASE: 1_950, (0.7, 0.996, 0.01): 1_400,
    (0.5, 0.99, 0.01): 1_250, (0.5, 0.993, 0.01): 1_600, (0.5, 0.998, 0.01): 2_900,
    (0.5, 0.999, 0.01): 4_200,
    (0.5, 0.996, 0.0025): 3_850, (0.5, 0.996, 0.005): 2_700, (0.5, 0.996, 0.02): 1_450,
    (0.5, 0.996, 0.04): 1_150,
}
SEED = 2026
SMOOTHING = 2.0          # Gaussian SD in sites for synchrony and phase singularities.
SYNCHRONOUS = 0.6        # Synchrony at or above this counts as a synchronous window, as in WP0.
WINDOW = 10              # Periods per window of the sync and long runs.
RING_WIDTH = 24
# Other widths, to show that the shortest ring does not depend on a width of 24 or more.
WIDTH_CHECK = (12, 48)
CYCLE_SIDE = 16          # Shorter than every ring that carries a wave, hence always synchronous.
# Side lengths around the transition of each point.
SYNC_SIDES = {
    BASE: range(20, 101, 10), SLOW: range(20, 81, 10), (0.5, 0.99, 0.01): range(30, 121, 10),
    (0.5, 0.996, 0.0025): range(30, 121, 10), (0.5, 0.999, 0.01): range(20, 81, 10),
    (0.5, 0.996, 0.04): range(20, 81, 10),
}
SYNC_SEEDS = 20
RING_LENGTHS = (160, 120, 100, 80, *range(76, 10, -2))


def block_of(point, per_period=40):
    """Rounds per frame."""
    return max(5, int(PERIODS[point] / per_period) // 5 * 5)


def simulate(fields, rows, point, periods, block):
    """Local cooperation rates in frames of ``block`` rounds."""
    frames = int(periods * PERIODS[point] / block)
    return advance(*fields, rows, *point, frames, block).astype(np.float32) / block


def global_cycle(point, seed):
    """All fields of a small synchronous lattice at every frame of one global cycle."""
    block = block_of(point)
    fields = random_start(CYCLE_SIDE, seed)
    simulate(fields, CYCLE_SIDE, point, 15, block)
    snapshots, level = [], []
    for _ in range(int(12 * PERIODS[point] / block)):
        level.append(advance(*fields, CYCLE_SIDE, *point, 1, block).mean() / block)
        snapshots.append([part.copy() for part in fields])
    onsets, ready = [], False
    for k, value in enumerate(level):
        ready = ready or value > 0.9
        if ready and value < 0.75:
            onsets.append(k)
            ready = False
    middle = len(onsets) // 2
    return snapshots[onsets[middle - 1]:onsets[middle]]


def assemble(snapshots, rows, cols, choose, seed):
    """A lattice whose column x copies random agents of snapshots[choose(x)]."""
    rng = np.random.default_rng(seed)
    size = CYCLE_SIDE ** 2
    parts = [np.empty((3, 2, rows, cols)), np.empty((rows, cols)),
             np.empty((rows, cols), dtype=np.int64), np.empty((rows, cols))]
    for col in range(cols):
        picked = rng.integers(size, size=rows)
        for target, source in zip(parts, snapshots[choose(col)]):
            target[..., col] = source[..., picked]
    seed_numba(seed + 50_000)
    return [np.ascontiguousarray(part).reshape(*part.shape[:-2], -1) for part in parts]


def run_waves(point, side, seed):
    """100 periods after a transient of 50."""
    block = block_of(point)
    fields = random_start(side, seed)
    simulate(fields, side, point, 50, block)
    raw = simulate(fields, side, point, 100, block)
    period, rhythm = local_period(smooth(raw, 1.0))
    speeds = front_speeds(smooth(raw[:int(12 * period)], 1.0), period, step=6 if side > 100 else 3)
    cooperation, picture = raw.mean(dtype=np.float64), raw[-1].copy()
    field = smooth(raw, SMOOTHING)
    del raw  # Three arrays of this size at once would not fit in memory on four workers.
    chi = synchrony(field)
    signal = analytic_signal(field, period, guard=3)
    row = {
        "period": period * block, "rhythm": rhythm, "synchrony": chi,
        "wavelength": wavelength(signal, 8), "front_speed": np.median(speeds) / block,
        "front_speed_q25": np.quantile(speeds, 0.25) / block,
        "front_speed_q75": np.quantile(speeds, 0.75) / block, "front_fits": len(speeds),
        "cooperation": cooperation,
    }
    spans = {}
    for name, charges in zip(("every", "strong"), core_charges(signal)):
        counts = (charges != 0).sum(axis=(1, 2))
        row[f"cores_{name}"] = counts.mean()
        row[f"cores_{name}_min"], row[f"cores_{name}_max"] = counts.min(), counts.max()
        spans[name] = link(charges) / period
    row["observed_periods"] = len(signal) / period
    return row, {**spans, "picture": picture, "phase": np.angle(signal[-1]).astype(np.float32)}


def shorten(fields, rows, removed, rng):
    """Take evenly spaced columns out of a lattice, so that the phase jumps stay small."""
    cols = fields[1].size // rows
    gone = (rng.integers(cols) + np.arange(removed) * cols // removed) % cols
    return [np.ascontiguousarray(np.delete(part.reshape(*part.shape[:-1], rows, cols), gone, axis=-1)
                                 ).reshape(*part.shape[:-1], -1) for part in fields]


def run_ring(point, width, seed):
    """Shorten a ring that carries one plane wave until the wave dies. One row per length.

    The wave starts from the phases of a global cycle, laid out along the longest ring. On long
    rings a spontaneous collapse ahead of the wave can stop it. The start is then repeated on
    the next shorter one.
    """
    block = block_of(point)
    rng = np.random.default_rng(seed)
    cycle = global_cycle(point, seed)
    rows, fields = [], None
    for target in RING_LENGTHS:
        if fields is None:
            fields = assemble(cycle, width, target, lambda col: col * len(cycle) // target, seed)
            simulate(fields, width, point, 20, block)
        else:
            fields = shorten(fields, width, rows[-1]["length"] - target, rng)
        simulate(fields, width, point, 5, block)
        field = smooth(simulate(fields, width, point, 8, block), 1.0)
        period, _ = local_period(field)
        steady = np.isfinite(period) and 3 * period < len(field)
        turns = torus_winding(analytic_signal(field, period)) if steady else 0.0
        chi = synchrony(field)
        rows.append({"length": target, "alive": bool(abs(turns) == 1 and chi < 0.3), "turns": turns,
                     "synchrony": chi, "period": period * block})
        if not rows[-1]["alive"]:
            if any(row["alive"] for row in rows):
                break
            fields = None
    return rows, {}


def describe_windows(chi):
    """When a run became synchronous for good, and whether it ever went back to waves.

    Every random start collapses together at first, so window 0 is always synchronous.
    """
    sync = np.asarray(chi) >= SYNCHRONOUS
    waves = np.flatnonzero(~sync)
    return {
        "windows": len(sync), "final_synchrony": chi[-1], "synchronous": bool(sync[-1]),
        # First window of the closing synchronous stretch, or -1 for a run that ends in waves.
        "sync_window": (int(waves[-1]) + 1 if len(waves) else 0) if sync[-1] else -1,
        "sync_to_wave": int((sync[1:-1] & ~sync[2:]).sum()),
    }


def run_windows(point, side, seed, start, windows, stop_after):
    """Synchrony, period and number of cores in windows of WINDOW periods.

    The run ends early after ``stop_after`` synchronous windows in a row.
    """
    block = block_of(point, 25)
    if start == "random":
        fields = random_start(side, seed)
    else:
        cycle = global_cycle(point, seed)
        fields = assemble(cycle, side, side, lambda col: len(cycle) // 2, seed)
    chi, periods, cores = [], [], []
    for _ in range(windows):
        field = smooth(simulate(fields, side, point, WINDOW, block), SMOOTHING)
        chi.append(synchrony(field))
        period, _ = local_period(field)
        periods.append(period * block)
        wave = chi[-1] < SYNCHRONOUS and np.isfinite(period) and 3 * period < len(field)
        cores.append(np.median((core_charges(analytic_signal(field, period)[::5])[0] != 0).sum(axis=(1, 2)))
                     if wave else np.nan)
        if stop_after and len(chi) >= stop_after and min(chi[-stop_after:]) >= SYNCHRONOUS:
            break
    return describe_windows(chi), {"chi": np.array(chi), "periods": np.array(periods), "cores": np.array(cores)}


RUNNERS = {"waves": run_waves, "ring": run_ring, "sync": run_windows, "long": run_windows}


def jobs(name):
    """Yield (labels, arguments, cost)."""
    if name == "waves":
        for point in PERIODS:
            for k in range(4):
                yield dict(side=200, seed=SEED + k), (point, 200, SEED + k), 40_000 * 150
        for point in (BASE, SLOW):
            for k in range(12):
                yield dict(side=100, seed=SEED + k), (point, 100, SEED + k), 10_000 * 150
    elif name == "ring":
        for point in PERIODS:
            for k in range(8):
                yield dict(width=RING_WIDTH, seed=SEED + k), (point, RING_WIDTH, SEED + k), 1
        for point in (BASE, (0.5, 0.99, 0.01), (0.5, 0.996, 0.0025)):
            for width in WIDTH_CHECK:
                for k in range(8):
                    yield dict(width=width, seed=SEED + k), (point, width, SEED + k), 1
    elif name == "sync":
        for point, sides in SYNC_SIDES.items():
            for side in sides:
                for k in range(SYNC_SEEDS):
                    yield (dict(side=side, seed=SEED + k),
                           (point, side, SEED + k, "random", 10, 0), side ** 2 * 100)
    else:
        for side, seeds, windows in ((40, 20, 200), (50, 20, 200), (60, 20, 200), (70, 20, 200),
                                     (80, 20, 200), (100, 12, 250), (200, 4, 250)):
            for k in range(seeds):
                yield (dict(side=side, seed=SEED + k, start="random"),
                       (BASE, side, SEED + k, "random", windows, 5), side ** 2 * windows * WINDOW)
        # A point at which noise keeps creating new pairs of cores.
        for k in range(4):
            yield (dict(side=200, seed=SEED + k, start="random"),
                   ((0.5, 0.99, 0.01), 200, SEED + k, "random", 250, 5), 40_000 * 250 * WINDOW)
        for side in (50, 70, 100, 140, 200):
            for k in range(12):
                yield (dict(side=side, seed=SEED + k, start="synchronous"),
                       (BASE, side, SEED + k, "synchronous", 20, 0), side ** 2 * 20 * WINDOW)


def path_of(name, labels, arguments):
    tag = "_".join(str(value) for value in (*arguments[0], *labels.values()))
    return CACHE / f"{name}_{tag}.npz"


def run_job(name, labels, arguments):
    path = path_of(name, labels, arguments)
    if path.exists():
        return
    row, arrays = RUNNERS[name](*arguments)
    rows = [{**dict(zip(("alpha", "gamma", "epsilon"), arguments[0])), **labels, **part}
            for part in (row if isinstance(row, list) else [row])]
    temporary = path.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, rows=json.dumps(rows, default=lambda value: value.item()), **arrays)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("experiments", nargs="*", choices=(*RUNNERS, []), default=[])
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    args = parser.parse_args()
    CACHE.mkdir(exist_ok=True)
    for name in args.experiments or RUNNERS:
        listed = list(jobs(name))
        # The most expensive runs first, so that the workers stay busy until the end.
        order = sorted(listed, key=lambda job: -job[2] * PERIODS[job[1][0]])
        started = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(run_job, name, *job[:2]) for job in order]
            for count, future in enumerate(as_completed(futures), 1):
                future.result()
                if count % max(1, len(futures) // 20) == 0:
                    print(f"{name}: {count}/{len(futures)}, {(perf_counter() - started) / 60:.1f} min", flush=True)
        rows = []
        for labels, arguments, _ in listed:
            with np.load(path_of(name, labels, arguments)) as saved:
                rows.extend(json.loads(saved["rows"].item()))
        pd.DataFrame(rows).to_csv(REFERENCE / f"wp2_{name}.csv", index=False, encoding="utf-8-sig",
                                  float_format="%.6g")


if __name__ == "__main__":
    main()
