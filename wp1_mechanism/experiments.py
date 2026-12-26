"""Run the WP1 experiments and write one row per run to reference/wp1_*.csv.

    python wp1_mechanism/experiments.py              # all four, about 35 minutes on 4 cores
    python wp1_mechanism/experiments.py cycle patch  # only some of them

cycle           Q_C and Q_D of every site through natural waves, L = 100
counterfactual  collapse activity when the unchosen action is updated with probability p, L = 100
trough          depth of the global collapse against p, L = 50
patch           defecting patches planted at a set time after a global collapse, L = 50
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from interventions import (
    EPSILON, ROOT, advance, cooperation_map, cooperative_start, plus_mean, random_start, seed_numba, values,
    window_of,
)

CACHE = Path(__file__).resolve().parent / "checkpoints"
REFERENCE = ROOT / "reference"
SEED = 2026

COLLAPSED, RECOVERED = 0.75, 0.90  # Cooperation of a site and its neighbors over one window.
# Shallow collapses near the critical p stay above 0.75. There a 5 x 5 tile below 0.90 counts as
# active. At small p this also picks up lone defectors, so the collapsed area uses COLLAPSED.
TILE, ACTIVE = 5, 0.90

WAVE_SIDE, SYNC_SIDE = 100, 50
CYCLE_POINTS = ((0.5, 0.996), (0.1, 0.996))
CYCLE_SEEDS = 4

P_POINTS = ((0.5, 0.99), (0.5, 0.996), (0.2, 0.996), (0.1, 0.996))
P_VALUES = (0, 0.001, 0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1)
P_SEEDS = 4
TROUGH_VALUES = (0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7)
TROUGH_ALPHAS = (0.5, 0.2, 0.1)
TROUGH_SEEDS = 6

# Delays and hold times in rounds. 0 is the first window with f_C > 0.95 after one with f_C < 0.65.
PATCH_SIZES = (1, 2, 3, 4, 6, 8, 12)
PATCH_POINTS = {
    0.5: dict(delays=(0, 125, 250, 375, 500, 750, 1000), holds=(10, 25, 50, 100, 200), hold=50, delay=750),
    0.1: dict(delays=(0, 750, 1500, 2250, 3000, 4500, 6000), holds=(50, 125, 250, 500, 1000), hold=250, delay=4500),
}
PATCH_GAMMA = 0.996
PATCH_SEEDS = 30  # Many L = 50 seeds are in the wave state and give no global collapse.
PATCH_CYCLES = {0.5: 4, 0.1: 2}
FAR, SPREAD = 5, 25  # Propagated: 25 more collapsed sites than the control, over 5 cells away.


def relaxation(alpha, gamma):
    return round(1 / (alpha * (1 - gamma)))


def intervals(collapsed, recovered):
    """Onset and recovery frames of every episode. Both inputs are frames x sites."""
    state = np.zeros(collapsed.shape, dtype=bool)
    state[0] = collapsed[0]
    for t in range(1, len(state)):
        state[t] = collapsed[t] | (state[t - 1] & ~recovered[t])
    change = np.diff(state.astype(np.int8), axis=0)
    for site in range(state.shape[1]):
        yield site, np.flatnonzero(change[:, site] == 1) + 1, np.flatnonzero(change[:, site] == -1) + 1


def cycle(job):
    """Align Q_C and Q_D of every site on the moment its neighborhood collapses."""
    alpha, gamma, seed = job
    fields, neighbors = random_start(WAVE_SIDE, seed)
    unit, window = relaxation(alpha, gamma), window_of(alpha)
    step = window // 5
    advance(*fields, neighbors, alpha, gamma, 40 * unit)
    frames = 16 * unit // step
    size = len(neighbors)
    cooperate, defect = np.empty((2, frames, size), dtype=np.float32)
    chosen = np.empty((frames, size), dtype=np.float32)
    for t in range(frames):
        chosen[t] = plus_mean(cooperation_map(fields, neighbors, alpha, gamma, step)).ravel()
        cooperate[t], defect[t] = values(fields[0], fields[2])
    # Trailing mean over one window.
    total = np.cumsum(np.concatenate([np.zeros((1, size)), chosen]), axis=0)
    smooth = np.empty_like(chosen)
    smooth[4:] = (total[5:] - total[:-5]) / 5
    smooth[:4] = smooth[4]

    before, after = 2 * unit // step, 4 * unit // step
    sums, count = np.zeros((3, before + after)), 0
    rests, episodes, gap_after, gap_before = [], [], [], []
    for site, on, off in intervals(smooth < COLLAPSED, smooth > RECOVERED):
        for k in on:
            if before <= k <= frames - after:
                part = slice(k - before, k + after)
                sums += cooperate[part, site], defect[part, site], chosen[part, site]
                count += 1
        for k in off:
            later, earlier = on[on > k], on[on < k]
            if len(earlier):
                episodes.append((k - earlier[-1]) * step)
            if len(later):
                rests.append((later[0] - k) * step)
                gap_after.append(cooperate[k, site] - defect[k, site])
                # One window earlier, before the front itself lowers the gap.
                j = max(later[0] - 5, k)
                gap_before.append(cooperate[j, site] - defect[j, site])
    CACHE.mkdir(exist_ok=True)
    middle = frames // 2
    np.savez_compressed(
        CACHE / f"cycle_a{alpha:g}_g{gamma:g}_s{seed}.npz", step=step, before=before,
        aligned=sums / count, count=count, rests=np.array(rests),
        gap=(cooperate[middle] - defect[middle]).reshape(WAVE_SIDE, WAVE_SIDE),
        cooperation=smooth[middle].reshape(WAVE_SIDE, WAVE_SIDE),
    )
    calm = smooth > RECOVERED
    return [dict(
        alpha=alpha, gamma=gamma, side=WAVE_SIDE, seed=seed, observed_rounds=frames * step,
        episodes_aligned=count, collapsed_fraction=(smooth < COLLAPSED).mean(),
        cooperation_when_collapsed=chosen[smooth < COLLAPSED].mean(),
        gap_median_when_collapsed=np.median((cooperate - defect)[smooth < COLLAPSED]),
        gap_median_when_calm=np.median((cooperate - defect)[calm]),
        episode_median=np.median(episodes), rest_p01=np.quantile(rests, 0.01),
        rest_p05=np.quantile(rests, 0.05), rest_median=np.median(rests), rests=len(rests),
        gap_median_after_recovery=np.median(gap_after), gap_median_before_next=np.median(gap_before),
    )]


def counterfactual(job):
    alpha, gamma, p, start, seed = job
    fields, neighbors = (random_start(WAVE_SIDE, seed) if start == "random"
                         else cooperative_start(WAVE_SIDE, seed, gamma))
    span, window = 20 * relaxation(alpha, gamma), window_of(alpha)
    # Random starts also need tens of updates of the unchosen action to forget their Q table.
    lag = 1 / (alpha * (EPSILON / 2 + p))
    settle = max(span, round(60 * lag))
    advance(*fields, neighbors, alpha, gamma, settle, p)
    tiles = WAVE_SIDE // TILE
    local = np.empty((span // window, len(neighbors)), dtype=np.float32)
    active, overall = np.empty((2, len(local)))
    for t in range(len(local)):
        field = cooperation_map(fields, neighbors, alpha, gamma, window, p)
        local[t] = plus_mean(field).ravel()
        overall[t] = field.mean()
        active[t] = (field.reshape(tiles, TILE, tiles, TILE).mean(axis=(1, 3)) < ACTIVE).mean()
    collapsed = local < COLLAPSED
    rests = [(on[on > k][0] - k) * window for _, on, off in intervals(collapsed, local > RECOVERED)
             for k in off if (on > k).any()]
    cooperate, defect = values(fields[0], fields[2])
    half = len(local) // 2
    return [dict(
        alpha=alpha, gamma=gamma, p=p, start=start, side=WAVE_SIDE, seed=seed, settle_rounds=settle,
        observed_rounds=span, cooperation_mean=overall.mean(),
        cooperation_span=np.subtract(*np.quantile(overall, (0.95, 0.05))),
        collapsed_fraction=collapsed.mean(), collapsed_first_half=collapsed[:half].mean(),
        collapsed_second_half=collapsed[half:].mean(), active_fraction=active.mean(),
        rest_median=np.median(rests) if rests else np.nan, rests=len(rests),
        gap_median=np.median(cooperate - defect),
    )]


def trough(job):
    alpha, gamma, p, seed = job
    fields, neighbors = cooperative_start(SYNC_SIDE, seed, gamma)
    window = window_of(alpha)
    trace = advance(*fields, neighbors, alpha, gamma, 20 * relaxation(alpha, gamma), p)
    return [dict(alpha=alpha, gamma=gamma, p=p, side=SYNC_SIDE, seed=seed, rounds=len(trace),
                 trough=trace.reshape(-1, window).mean(axis=1).min())]


def implant(fields, neighbors, alpha, sites, hold, seed):
    """Collapsed maps after a patch is planted. Without sites this is the control."""
    fields = [value.copy() for value in fields]
    seed_numba(seed)
    window, maps = window_of(alpha), []
    rounds = 20 * window
    now = 0
    for end in range(2 * window, rounds + 1, 2 * window):
        for target, record in ((end - window, False), (end, True)):
            total = np.zeros((SYNC_SIDE, SYNC_SIDE))
            while now < target:
                held = now < hold and len(sites)
                stop = min(target, hold) if held else target
                total += (stop - now) * cooperation_map(
                    fields, neighbors, alpha, PATCH_GAMMA, stop - now, 0.0, sites if held else sites[:0])
                now = stop
            if record:
                maps.append(plus_mean(total / window) < COLLAPSED)
    return np.array(maps)


def square(size, row, column):
    """Sites of a patch, and the mask of sites farther than FAR cells from it."""
    rows, columns = (row + np.arange(size)) % SYNC_SIDE, (column + np.arange(size)) % SYNC_SIDE
    sites = (rows[:, None] * SYNC_SIDE + columns).ravel()
    away = np.ones((SYNC_SIDE, SYNC_SIDE), dtype=bool)
    near = np.arange(-FAR, size + FAR)
    away[np.ix_((row + near) % SYNC_SIDE, (column + near) % SYNC_SIDE)] = False
    return sites.astype(np.int64), away


def patch(job):
    alpha, seed = job
    plan = PATCH_POINTS[alpha]
    fields, neighbors = random_start(SYNC_SIDE, seed)
    window = window_of(alpha)
    place = np.random.default_rng(seed)
    advance(*fields, neighbors, alpha, PATCH_GAMMA, 40 * relaxation(alpha, PATCH_GAMMA))
    rows, done, fallen = [], 0, False
    for _ in range(80 * relaxation(alpha, PATCH_GAMMA) // window):
        if done == PATCH_CYCLES[alpha]:
            break
        rate = advance(*fields, neighbors, alpha, PATCH_GAMMA, window).mean()
        fallen |= rate < 0.65
        if not (fallen and rate > 0.95):
            continue
        fallen, done = False, done + 1
        branch, elapsed = [value.copy() for value in fields], 0
        stream = 10_000 * seed + 100 * done
        for index, delay in enumerate(plan["delays"]):
            seed_numba(stream + index)
            if delay > elapsed:
                advance(*branch, neighbors, alpha, PATCH_GAMMA, delay - elapsed)
                elapsed = delay
            cooperate, defect = values(branch[0], branch[2])
            control = implant(branch, neighbors, alpha, np.empty(0, dtype=np.int64), 0, stream + 50 + index)
            holds = plan["holds"] if delay == plan["delay"] else (plan["hold"],)
            for size in PATCH_SIZES:
                sites, away = square(size, *place.integers(SYNC_SIDE, size=2))
                for hold in holds:
                    maps = implant(branch, neighbors, alpha, sites, hold, stream + 50 + index)
                    far = (maps & away).sum(axis=(1, 2)) - (control & away).sum(axis=(1, 2))
                    rows.append(dict(
                        alpha=alpha, gamma=PATCH_GAMMA, side=SYNC_SIDE, seed=seed, cycle=done, delay=delay,
                        size=size, hold=hold, gap_median=np.median(cooperate - defect),
                        control_calm=bool(control.sum(axis=(1, 2)).max() < SPREAD),
                        extra_far_sites=int(far.max()), propagated=bool(far.max() >= SPREAD),
                    ))
        seed_numba(stream + 99)
    return rows


def jobs_of(name):
    seeds = range(SEED, SEED + PATCH_SEEDS)
    if name == "cycle":
        return [(*point, seed) for point in CYCLE_POINTS for seed in seeds[:CYCLE_SEEDS]]
    if name == "counterfactual":
        return [(*point, p, start, seed) for point in P_POINTS for p in P_VALUES
                for start in ("random", "cooperative") if start == "random" or p >= 0.1
                for seed in seeds[:P_SEEDS]]
    if name == "trough":
        return [(alpha, 0.996, p, seed) for alpha in TROUGH_ALPHAS for p in TROUGH_VALUES
                for seed in seeds[:TROUGH_SEEDS]]
    return [(alpha, seed) for alpha in PATCH_POINTS for seed in seeds]


EXPERIMENTS = dict(cycle=cycle, counterfactual=counterfactual, trough=trough, patch=patch)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="*", metavar="experiment", help=", ".join(EXPERIMENTS))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if unknown := set(args.names) - set(EXPERIMENTS):
        parser.error(f"Unknown experiment: {', '.join(sorted(unknown))}")
    with ProcessPoolExecutor(args.workers) as pool:
        for name in args.names or EXPERIMENTS:
            started = perf_counter()
            rows = [row for part in pool.map(EXPERIMENTS[name], jobs_of(name)) for row in part]
            with (REFERENCE / f"wp1_{name}.csv").open("w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(handle, rows[0])
                writer.writeheader()
                writer.writerows(rows)
            print(f"{name}: {len(rows)} rows in {(perf_counter() - started) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
