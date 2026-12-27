"""Run the WP3 calculations: recovery, collapse, ring, spiral, sync and patch.

    python wp3_theory/experiments.py            # all six
    python wp3_theory/experiments.py ring spiral

recovery  Fast alternation of actions at a fixed level v: when does the sliding state give way?
collapse  One synchronous collapse, learning rule against the homogeneous equations.
ring      Plane waves on a ring: period at every wavelength and the shortest ring.
spiral    Spiral waves of the reduced equations on a 200 x 200 lattice.
sync      Period of the synchronous oscillation, learning rule against the crossing theory.
patch     Smallest age of the recovered state at which a planted patch spreads.

Tables are written to reference/wp3_*.csv, fields for the figure to wp3_theory/checkpoints/.
Everything except the learning rule and the crossing theory is deterministic.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pandas as pd

from model import (
    ROOT, collapse_time, crossings, frozen, micro, reduced, rest_level, seed_numba,
    sliding_cooperation,
)

CACHE = Path(__file__).resolve().parent / "checkpoints"
REFERENCE = ROOT / "reference"
SEED = 2026
BASE = (0.5, 0.996, 0.01)
# (alpha, gamma, epsilon): rough wave period in scaled time. Only sets the length of the runs.
WAVES = {
    (0.05, 0.996, 0.01): 960, (0.1, 0.996, 0.01): 960, (0.2, 0.996, 0.01): 960,
    (0.3, 0.996, 0.01): 960, BASE: 970, (0.7, 0.996, 0.01): 970,
    (0.5, 0.99, 0.01): 630, (0.5, 0.993, 0.01): 740, (0.5, 0.998, 0.01): 1430,
    (0.5, 0.999, 0.01): 2100, (0.5, 0.996, 0.0025): 1930, (0.5, 0.996, 0.005): 1330,
    (0.5, 0.996, 0.02): 740, (0.5, 0.996, 0.04): 580,
}
# Rough period of the synchronous oscillation in scaled time.
SYNC = {
    (0.05, 0.996, 0.01): 2270, (0.1, 0.996, 0.01): 2010, (0.2, 0.996, 0.01): 1740,
    (0.3, 0.996, 0.01): 1580, BASE: 1375, (0.7, 0.996, 0.01): 1260,
    (0.5, 0.99, 0.01): 750, (0.5, 0.993, 0.01): 950, (0.5, 0.998, 0.01): 2300,
    (0.5, 0.999, 0.01): 4250, (0.5, 0.996, 0.0025): 2700, (0.5, 0.996, 0.005): 1840,
    (0.5, 0.996, 0.02): 1080, (0.5, 0.996, 0.04): 870,
    (0.1, 0.99, 0.01): 1280, (0.1, 0.998, 0.01): 3500, (0.1, 0.999, 0.01): 6300,
    (0.1, 0.996, 0.005): 2940, (0.1, 0.996, 0.02): 1570,
}
HOMOGENEOUS_RECOVERY = 6.0   # From the recovery experiment, see derivation.md.
DT = 0.1
SMALL_ALPHA = (0.005, 0.01, 0.02)   # Only on rings, to approach the limit alpha -> 0.
RING = (160, 120, 100, 80, *range(76, 4, -2))


def cycle(gamma, epsilon, recovery, length, step=1.0):
    """Q_C, d and mean action of a homogeneous lattice from the start of a collapse onwards."""
    value, gap, mean = np.array([rest_level(epsilon) / (1 - gamma)]), np.zeros(1), np.full(1, 0.55)
    states = []
    for _ in range(int(length / step)):
        states.append((value[0], gap[0], mean[0]))
        reduced(value, gap, mean, 1, 1, gamma, epsilon, recovery, DT, 1, round(step / DT),
                np.zeros(1, dtype=bool), 0)
    return np.array(states)


def from_phase(states, phase):
    """Lattice whose sites are at the given phases (in turns) of the homogeneous cycle."""
    picked = states[(np.mod(phase, 1) * len(states)).astype(int).ravel() % len(states)]
    return [np.ascontiguousarray(picked[:, k]) for k in range(3)]


def onsets(series):
    """Interpolated frames at which a cooperation series falls below 75% after exceeding 90%."""
    found, ready = [], False
    for k in range(1, len(series)):
        ready |= series[k - 1] > 0.9
        if ready and series[k] < 0.75:
            found.append(k - 1 + (series[k - 1] - 0.75) / (series[k - 1] - series[k]))
            ready = False
    return np.array(found)


# ---------------------------------------------------------------- recovery

LEVELS = np.round(np.arange(5.9, 6.301, 0.025), 3)


def recovery_task(job):
    level, seed = job
    rows, cols, settled = 48, 160, 40
    _, recovered = frozen(rows, cols, level, 0.01, 12_000, settled, seed)
    # Speed of the two edges of the recovered region, before recovery starts anywhere else.
    sliding, own = frozen(rows, cols, level, 0.01, 60_000, 0, seed + 100)
    escaped = np.flatnonzero(own > 0.5 * rows * cols)
    escape = int(escaped[0]) if len(escaped) else -1
    last = 12_000 if escape < 0 else min(12_000, max(300, escape // 2))
    full = np.flatnonzero(recovered > 0.9 * rows * cols)
    last = min(last, full[0]) if len(full) else last
    first = min(200, last // 3)
    speed = (recovered[last - 1] - recovered[first]) / (2 * rows * (last - 1 - first))
    steady = sliding[200:escape // 2 if escape > 800 else None]
    return {"level": level, "seed": seed, "invasion_speed": speed, "escape_rounds": escape,
            "sliding_cooperation": steady.mean() if escape < 0 or escape > 800 else np.nan,
            "sliding_predicted": float(sliding_cooperation(level))}


def run_recovery(pool):
    jobs = [(level, SEED + k) for level in LEVELS for k in range(4)]
    return pd.DataFrame(pool.map(recovery_task, jobs))


def recovery_level(speed_per_round):
    """Level at which recovered regions advance into sliding ones at the given speed."""
    table = pd.read_csv(REFERENCE / "wp3_recovery.csv").groupby("level").invasion_speed.mean()
    speed = np.minimum.accumulate(table.to_numpy())   # Decreasing in v up to noise.
    return float(np.interp(speed_per_round, speed[::-1], table.index.to_numpy()[::-1]))


# ---------------------------------------------------------------- collapse

def collapse_task(alpha):
    """Levels during one synchronous collapse, started from Q_C = Q_D at rest."""
    side, (_, gamma, epsilon) = 100, BASE
    q_c = np.full(side * side, rest_level(epsilon) / (1 - gamma))
    seed_numba(SEED + 50_000)
    block = max(1, round(5 / alpha))
    record = micro(q_c, q_c.copy(), side, side, alpha, gamma, epsilon, 160, block).mean(axis=1)
    time = (np.arange(len(record)) + 0.5) * block * alpha
    return pd.DataFrame({"alpha": alpha, "scaled_time": time, "cooperation": record[:, 0],
                         "level": record[:, 1], "gap": record[:, 2]})


def run_collapse(pool):
    _, gamma, epsilon = BASE
    tables = list(pool.map(collapse_task, (0.02, 0.05, 0.1, 0.2, 0.5)))
    for name, recovery in (("equations", 0.0), ("equations_recovery", HOMOGENEOUS_RECOVERY)):
        states = cycle(gamma, epsilon, recovery, 800, 5.0)
        level = np.maximum(states[:, 0], states[:, 0] - states[:, 1]) * (1 - gamma)
        tables.append(pd.DataFrame({"alpha": name, "scaled_time": 5.0 * np.arange(len(states)),
                                    "cooperation": states[:, 2], "level": level,
                                    "gap": states[:, 1]}))
    return pd.concat(tables)


# ---------------------------------------------------------------- ring

def ring_task(job):
    """Shorten a ring with one plane wave, as in WP2, and record the period at every length."""
    point, recovery, dt = job
    alpha, gamma, epsilon = point
    guess = WAVES.get(point, 960)
    states = cycle(gamma, epsilon, HOMOGENEOUS_RECOVERY, 1.3 * guess)
    fields = from_phase(states, np.arange(RING[0]) / RING[0])
    # The first positions of the ring are the oldest: the wave then moves towards larger columns.
    rows, block = [], max(1, round(guess / 200 / dt))
    for length in RING:
        cols = len(fields[0])
        gone = np.arange(cols - length) * cols // max(1, cols - length)
        fields = [np.ascontiguousarray(np.delete(part, gone)) for part in fields]
        still = np.zeros(length, dtype=bool)
        turns = 12 if length == RING[0] else 6
        reduced(*fields, 1, length, gamma, epsilon, recovery, dt, 1, 200 * block * turns, still, 0)
        record = reduced(*fields, 1, length, gamma, epsilon, recovery, dt, 1400, block, still, 0)
        times = onsets(record[:, 0])
        spread = record.var(axis=0).mean()
        alive = len(times) >= 3 and record.mean(axis=1).std() < 0.5 * np.sqrt(spread)
        rows.append({"alpha": alpha, "gamma": gamma, "epsilon": epsilon, "recovery": recovery,
                     "dt": dt, "length": length, "alive": bool(alive),
                     "scaled_period": np.diff(times).mean() * block * dt if alive else np.nan})
        if not alive:
            break
    return rows


def micro_ring_task(job):
    """Period of the learning rule on a ring of the given length, 24 sites wide."""
    point, length, seed = job
    alpha, gamma, epsilon = point
    guess, width = WAVES.get(point, 960), 24
    states = cycle(gamma, epsilon, HOMOGENEOUS_RECOVERY, 1.15 * guess)
    column = np.arange(width * length) % length
    value, gap, _ = from_phase(states, column / length)
    seed_numba(seed + 50_000)
    block = max(1, round(guess / 80 / alpha))
    q_c, q_d = value.copy(), value - gap
    record = micro(q_c, q_d, width, length, alpha, gamma, epsilon, 80 * 16, block)[80 * 6:, :, 0]
    times = [onsets(record[:, k]) for k in range(0, length, 4)]
    chi = record.mean(axis=1).std() / np.sqrt(record.var(axis=0).mean())
    alive = chi < 0.4 and min(map(len, times)) >= 4
    period = np.mean([np.diff(t).mean() for t in times]) * block * alpha if alive else np.nan
    return {"alpha": alpha, "gamma": gamma, "epsilon": epsilon, "length": length, "seed": seed,
            "alive": bool(alive), "scaled_period": period}


def closure(table, point):
    """Recovery level for a point: recovered regions must keep up with the wave itself."""
    alpha, gamma, epsilon = point
    bare = table[(table.gamma == gamma) & (table.epsilon == epsilon) & (table.recovery == 0)
                 & table.alive & (table.length >= 30)]
    near = bare.iloc[(bare.length - 44).abs().argmin()]
    return recovery_level(alpha * near.length / near.scaled_period)


def run_ring(pool):
    bare = [(point, 0.0, DT) for point in WAVES if point[0] == 0.5]
    table = pd.DataFrame(sum(pool.map(ring_task, bare), []))
    small = [(alpha, 0.996, 0.01) for alpha in SMALL_ALPHA]
    jobs = [(point, closure(table, point), DT) for point in (*WAVES, *small)]
    jobs += [(BASE, 0.0, DT / 2), (BASE, closure(table, BASE), DT / 2)]   # Time step check.
    table = pd.concat([table, pd.DataFrame(sum(pool.map(ring_task, jobs), []))])
    jobs = [(point, 44, SEED + k) for point in (*small, *WAVES) for k in range(3)
            if point[1:] == BASE[1:]]
    pd.DataFrame(pool.map(micro_ring_task, sorted(jobs))).to_csv(
        REFERENCE / "wp3_micro_ring.csv", index=False)
    return table


# ---------------------------------------------------------------- spiral

def spiral_task(job):
    """Four spirals of alternating sense, started from the phase of cos(kx) + i cos(ky)."""
    point, recovery, side, dt = job
    alpha, gamma, epsilon = point
    guess = WAVES[point]
    states = cycle(gamma, epsilon, HOMOGENEOUS_RECOVERY, 1.3 * guess)
    turn = 2 * np.pi * np.arange(side) / side
    start = np.angle(np.cos(turn)[None, :] + 1j * np.cos(turn)[:, None]) / (2 * np.pi)
    fields = from_phase(states, start)
    still, block = np.zeros(side * side, dtype=bool), max(1, round(guess / 40 / dt))
    args = (side, side, gamma, epsilon, recovery, dt)
    reduced(*fields, *args, 1, 40 * block * 30, still, 0)
    record = reduced(*fields, *args, 40 * 6, block, still, 0)
    sites = range(0, side * side, 211)
    gaps = [np.diff(onsets(record[:, k])) for k in sites]
    gaps = np.concatenate([g for g in gaps if len(g)] or [np.array([np.nan])])
    period = np.median(gaps)
    row = {"alpha": alpha, "gamma": gamma, "epsilon": epsilon, "recovery": recovery, "side": side,
           "dt": dt, "scaled_period": period * block * dt, "period_iqr": np.subtract(
               *np.quantile(gaps, (0.75, 0.25))) / period}
    if np.isfinite(period):
        frames = int(round(int(len(record) / period) * period))
        wave = np.tensordot(np.exp(-2j * np.pi * np.arange(frames) / period),
                            record[:frames] - record[:frames].mean(axis=0), 1).reshape(side, side)
        # Local wavenumber of the phase over a baseline of four sites, as in WP2.
        slope = [np.angle(np.roll(wave, -2, k) * np.conj(np.roll(wave, 2, k))) / 4 for k in (0, 1)]
        strong = np.abs(wave) > 0.5 * np.median(np.abs(wave))
        row["wavelength"] = 2 * np.pi / np.median(np.hypot(*slope)[strong])
        phase = np.angle(wave)
        corner = [phase, np.roll(phase, -1, 0), np.roll(phase, (-1, -1), (0, 1)), np.roll(phase, -1, 1)]
        winding = sum(np.angle(np.exp(1j * (corner[(k + 1) % 4] - corner[k]))) for k in range(4))
        row["cores"] = int((np.abs(winding) > np.pi).sum())
    CACHE.mkdir(exist_ok=True)
    if point == BASE:
        np.savez_compressed(CACHE / f"spiral_{'bare' if not recovery else 'closed'}_{side}_{dt}.npz",
                            action=record[-1].reshape(side, side), gap=fields[1].reshape(side, side))
    return row


def run_spiral(pool):
    ring = pd.read_csv(REFERENCE / "wp3_ring.csv")
    jobs = [(point, closure(ring, point), 200, 2 * DT) for point in WAVES]
    jobs += [(point, 0.0, 200, 2 * DT) for point in WAVES if point[0] == 0.5]
    jobs.append((BASE, closure(ring, BASE), 200, DT))     # Time step check.
    jobs.sort(key=lambda job: -WAVES[job[0]] / job[3])
    return pd.DataFrame(pool.map(spiral_task, jobs)).sort_values(["recovery", "alpha", "gamma", "epsilon"])


# ---------------------------------------------------------------- synchronous oscillation

def sync_task(job):
    """Periods of global collapses of the learning rule on L = 50, from a synchronous start."""
    point, seed = job
    alpha, gamma, epsilon = point
    side, guess = 50, SYNC[point]
    states = cycle(gamma, epsilon, HOMOGENEOUS_RECOVERY, guess)
    value, gap, _ = from_phase(states, np.full(side * side, 0.5))
    seed_numba(seed + 50_000)
    periods = 20 if alpha >= 0.1 else 10
    block = max(1, round(guess / 100 / alpha))
    q_c, q_d = value.copy(), value - gap
    record = micro(q_c, q_d, side, side, alpha, gamma, epsilon, 100 * periods, block)[..., 0]
    series = record.mean(axis=1)
    low = onsets_global(series)
    gaps = np.diff(low[1:])
    low5, high95 = np.quantile(series[200:], (0.05, 0.95))
    return {"alpha": alpha, "gamma": gamma, "epsilon": epsilon, "seed": seed, "cycles": len(gaps),
            "scaled_period": np.median(gaps) * block * alpha if len(gaps) else np.nan,
            "variation": gaps.std() / gaps.mean() if len(gaps) else np.nan, "span": high95 - low5}


def onsets_global(series):
    """Frames at which the lattice mean falls below 80% after exceeding 95% of its usual high."""
    high = np.quantile(series, 0.9)
    found, ready = [], False
    for k in range(1, len(series)):
        ready |= series[k - 1] > 0.97 * high
        if ready and series[k] < 0.85 * high:
            found.append(k)
            ready = False
    return np.array(found, dtype=float)


CROSSING_BINS = 400


def crossing_task(job):
    """Expected number of zero crossings of the gap on L = 50 as a function of scaled age."""
    point, start, seed = job
    alpha, gamma, epsilon = point
    span = 2.0 * SYNC[point]
    count = crossings(50, alpha, gamma, epsilon, start, int(span / alpha), CROSSING_BINS,
                      int(30 / alpha), seed)
    return point, start, span, np.cumsum(count)


def run_sync(pool):
    jobs = sorted(((p, SEED + k) for p in SYNC for k in range(3)), key=lambda j: -SYNC[j[0]] / j[0][0])
    measured = pd.DataFrame(pool.map(sync_task, jobs)).sort_values(["alpha", "gamma", "epsilon", "seed"])
    measured.to_csv(REFERENCE / "wp3_sync_runs.csv", index=False)
    jobs = [(p, start, SEED + k) for p in SYNC for start in (5.9, HOMOGENEOUS_RECOVERY, 6.1)
            for k in range(4)]
    jobs.sort(key=lambda j: -SYNC[j[0]] / j[0][0])
    curves = {}
    for point, start, span, count in pool.map(crossing_task, jobs):
        curves.setdefault((point, start), (span, []))[1].append(count)
    rows = []
    for (point, start), (span, counts) in curves.items():
        age = np.arange(1, CROSSING_BINS + 1) * span / CROSSING_BINS
        for a, n in zip(age, np.mean(counts, axis=0)):
            rows.append((*point, start, collapse_time(point[1], point[2], start), a, n))
    return pd.DataFrame(rows, columns=["alpha", "gamma", "epsilon", "start", "collapse_time", "age",
                                       "crossings"])


# ---------------------------------------------------------------- planted patches

def patch_task(job):
    """Does a square of forced defectors spread, a given scaled time after a global recovery?"""
    size, age = job
    _, gamma, epsilon = BASE
    side = 50
    states = cycle(gamma, epsilon, HOMOGENEOUS_RECOVERY, 1500)
    recovered = np.argmax((states[:, 2] > 0.9) & (np.arange(len(states)) > 20))
    fields = [np.full(side * side, x) for x in states[recovered + int(age)]]
    level = (fields[0][0]) * (1 - gamma)
    gap = fields[1][0]
    inside = np.zeros((side, side), dtype=bool)
    first = side // 2 - size // 2
    inside[first:first + size, first:first + size] = True
    away = np.maximum(np.maximum(first - np.arange(side), np.arange(side) - first - size + 1), 0)
    far = np.hypot(*np.meshgrid(away, away)) > 5
    record = reduced(*fields, side, side, gamma, epsilon, HOMOGENEOUS_RECOVERY, DT, 100, 50,
                     inside.ravel(), int(25 / DT))
    reach = (record.reshape(-1, side, side)[:, far] < 0.75).any(axis=0).sum()
    return {"size": size, "scaled_age": age, "level": level, "gap": gap, "far_sites": int(reach),
            "spreads": bool(reach >= 25)}


def run_patch(pool):
    return pd.DataFrame(pool.map(patch_task, [(size, age) for size in (1, 2, 3, 5, 12)
                                              for age in range(0, 1201, 25)]))


RUNS = {"recovery": run_recovery, "collapse": run_collapse, "ring": run_ring,
        "spiral": run_spiral, "sync": run_sync, "patch": run_patch}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("groups", nargs="*", metavar="group", help=", ".join(RUNS))
    parser.add_argument("--workers", type=int, default=os.cpu_count())
    options = parser.parse_args()
    if unknown := set(options.groups) - set(RUNS):
        parser.error(f"unknown group: {', '.join(sorted(unknown))}")
    CACHE.mkdir(exist_ok=True)
    with ProcessPoolExecutor(options.workers) as pool:
        for name in options.groups or RUNS:
            started = perf_counter()
            table = RUNS[name](pool)
            if name == "sync":   # Fine curves stay local, the table keeps what the report needs.
                table.to_csv(CACHE / "crossings.csv", index=False)
            else:
                table.to_csv(REFERENCE / f"wp3_{name}.csv", index=False)
            print(f"{name}: {len(table)} rows, {(perf_counter() - started) / 60:.1f} min", flush=True)
