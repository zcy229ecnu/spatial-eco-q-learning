"""Summarize Week 4 raw archives without treating sites or events as replications."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import product
from pathlib import Path
import os

import numpy as np
import pandas as pd
from numba import njit

from simulate import BLOCK, JOBS, ROUNDS, ROUND_FIELDS, TILE, TILE_FIELDS
import analyze
from spatial_wave_check import diagnose

CUTS = list(product((.65, .70, .75), (.80, .85, .90)))
MAIN = (.70, .85)
RADIUS = 20
HORIZON = 2000
DENOM = TILE**2 * BLOCK


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(array):
    return sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


@njit(nogil=True)
def episodes(counts, start, low, high):
    """Identify downward crossings with hysteresis, carrying open spells through burn-in."""
    n, p = counts.shape
    active = np.full(p, -1)
    events = []
    for t in range(n):
        for i in range(p):
            if active[i] == -1:
                if counts[t, i] < low:
                    # No observed crossing for spells already open in the first bin.
                    active[i] = t
            elif counts[t, i] >= high:
                if active[i] >= max(start, 1):
                    events.append((i, active[i], t - active[i], 1))
                active[i] = -1
    for i in range(p):
        if active[i] >= max(start, 1):
            events.append((i, active[i], n - 1 - active[i], 0))
    return events


def survival(duration, restored, horizon=HORIZON):
    """Product-limit median and restricted mean in rounds. Ties recover before censoring."""
    if not len(duration):
        return np.nan, np.nan
    times, inverse, counts = np.unique(duration, return_inverse=True, return_counts=True)
    at_risk = len(duration) - counts.cumsum() + counts
    surv = np.cumprod(1 - np.bincount(inverse, weights=restored) / at_risk)
    half = np.flatnonzero(surv <= .5)
    median = times[half[0]] if len(half) else np.nan
    # No tail extrapolation if all remaining spells are censored before the horizon.
    if times[-1] < horizon and surv[-1] > 0:
        return median, np.nan
    widths = np.diff(np.minimum(np.r_[0, times, horizon], horizon))
    return median, np.dot(widths, np.r_[1., surv])


def event_analysis(counts, start, out):
    rows, primary = [], None
    for lo, hi in CUTS:
        events = episodes(counts, start, round(lo*DENOM), round(hi*DENOM))
        data = np.asarray(events, dtype=np.int64).reshape(-1, 4)
        _, _, duration, restored = data.T
        median, rmst = survival(duration*BLOCK, restored)
        rows.append(dict(onset=lo, recovery=hi, events=len(data), censored=len(data)-restored.sum(),
                         rate=len(data)*100_000 / ((len(counts)-start)*BLOCK*counts.shape[1]),
                         km_median=median, rmst2000=rmst))
        if (lo, hi) == MAIN:
            primary = data
            np.savez_compressed(out, tile=data[:, 0], onset_block=data[:, 1],
                                observed_blocks=duration, recovered=restored)
    return pd.DataFrame(rows), primary


def aligned(fields, events, start, width):
    """Use an identical complete event cohort at all offsets, including censored spells."""
    tile, onset = events[:, :2].T
    valid = (onset >= start + RADIUS) & (onset + RADIUS < len(fields))
    tile, onset = tile[valid], onset[valid]
    if not len(tile):
        return pd.DataFrame(), 0
    y, x = divmod(tile, width)
    nb = np.stack([((y+dy) % width)*width + (x+dx) % width
                   for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1))], axis=1)
    # Mark incident events rather than every block in a long spell.
    incidents = np.zeros(fields.shape[:2], dtype=bool)
    incidents[events[:, 1], events[:, 0]] = True
    global_fc = fields[:, :, 0].mean(axis=1)
    rows = []
    for delta in range(-RADIUS, RADIUS+1):
        t = onset + delta
        local = fields[t, tile]
        values = local[:, :5].mean(axis=0) / DENOM
        n = local[:, 6].sum()
        rows.append(dict(lag=delta*BLOCK, **dict(zip(TILE_FIELDS[:5], values)),
                         return_age=local[:, 5].sum()/n if n else np.nan,
                         adjacent=fields[t[:, None], nb, 0].mean()/DENOM,
                         adjacent_onsets=incidents[t[:, None], nb].mean(),
                         global_fc=global_fc[t].mean()/DENOM))
    return pd.DataFrame(rows), len(tile)


def phases(fc, width):
    """Apply the repository's trough criterion and first harmonic to the tile grid."""
    peaks = diagnose.trough_indices(fc.mean(axis=1), BLOCK)
    edges = (peaks[1:]+peaks[:-1]) // 2
    results = []
    for left, right in zip(edges, edges[1:]):
        field = fc[left:right].reshape(-1, width, width)
        if np.max(np.abs(diagnose.one_cycle_phase(field))) > 1e-10:
            results.append(diagnose.measure_cycle(field))
    return dict(cycles=len(results), **{
        key: np.median([r[key] for r in results]) if results else np.nan
        for key in ("coherence", "phase_span_deg", "reliable_fraction", "qualified_windings")})


def summarize(job, source, dest):
    side, seed, theta, (alpha, gamma), multi = JOBS[job]
    width = side // TILE
    key = dict(job=job, side=side, seed=seed, theta=theta, alpha=alpha, gamma=gamma,
               S=multi, stream=seed+50_000)
    result = dest / f"{job:03}"
    result.mkdir(exist_ok=True)
    with np.load(source, allow_pickle=False) as raw:
        for name, expected in dict(**key, block=BLOCK, tile=TILE, rounds=ROUNDS).items():
            require(raw[name].item() == expected, f"{source}: {name}")
        require(tuple(raw["round_fields"]) == ROUND_FIELDS and tuple(raw["tile_fields"]) == TILE_FIELDS,
                "Different schema")
        trace, stats, fields = raw["trace"], raw["per_round"], raw["patches"]
        hashes = {name+"_sha256": digest(raw[name]) for name in
                  ("q", "env", "state", "action", "action_digest", "probe")}
        hashes.update(trace_sha256=digest(trace), per_round_sha256=digest(stats),
                      patches_sha256=digest(fields))
    require(stats.shape == (ROUNDS, len(ROUND_FIELDS)) and
            fields.shape == (ROUNDS//BLOCK, width**2, len(TILE_FIELDS)), "Incomplete fields")
    require(np.isfinite(trace).all() and np.isfinite(fields).all(), "Non-finite values")
    np.testing.assert_array_equal(fields[:, :, 0].sum(axis=1)/(side**2*BLOCK), trace[:, 0])
    np.testing.assert_array_equal(stats[:, 12:].sum(axis=1), side**2)
    require(np.array_equal(stats[1:, 3], stats[:-1, 0]) if multi else not stats[:, 3].any(),
            "Wrong row switches")
    for i in range(3):
        np.testing.assert_array_equal(stats[:, i+6] == 0, np.isnan(stats[:, i+9]))
    for j in range(1, 7):
        a = fields[:, :, j].sum(axis=1)
        b = stats[:, j-1].reshape(-1, BLOCK).sum(axis=1, dtype=float)
        if j <= 4:
            a /= side**2
        np.testing.assert_allclose(a, b, rtol=1e-6, atol=1e-6)
    start = analyze.late_start(ROUNDS) // BLOCK
    counts = np.ascontiguousarray(fields[:, :, 0], dtype=np.int32)
    fc = counts[start:] / DENOM
    late = stats[start*BLOCK:]
    rate = late.mean(axis=0, dtype=np.float64)
    summary = dict(**key, **hashes, **analyze.measure(trace), **phases(fc, width))
    for j, name in enumerate(ROUND_FIELDS):
        if name.startswith("age"):
            seen = late[:, j-3] > 0
            summary[name] = late[seen, j].mean(dtype=float) if seen.any() else np.nan
        else:
            summary[name] = rate[j] / (side**2 if j >= 6 else 1)
    local_sd = np.sqrt(fc.var(axis=0).mean())
    summary.update(local_span=np.ptp(np.quantile(fc, [.05, .95], axis=0), axis=0).mean(),
                   local_rms_sd=local_sd, synchrony=fc.mean(axis=1).std()/local_sd if local_sd else np.nan,
                   low_time=(counts[start:] < 3500).mean(),
                   return_age=rate[4]/rate[5] if rate[5] else np.nan)
    sensitive, events = event_analysis(counts, start, result/"events.npz")
    profiles, n = aligned(fields, events, start, width)
    summary["aligned"] = n
    if n:
        adj = profiles.set_index("lag").adjacent_onsets
        summary.update(adjacent_next=adj.loc[50:250].sum(), adjacent_before=adj.loc[-250:-50].sum(),
                       adjacent_same=adj.loc[0])
        profiles.assign(job=job).to_csv(result/"profiles.csv", index=False)
    sensitive.assign(job=job).to_csv(result/"thresholds.csv", index=False)
    if seed == 5101 and side == 100 and theta == .60 and gamma == .996:
        # Fixed horizontal transect, same location and final 10,000 rounds for both S.
        np.savez_compressed(result/"transect.npz", fields=fields[-200:, 50:60, :5]/DENOM,
                            end_round=np.arange(ROUNDS-199*BLOCK, ROUNDS+1, BLOCK))
    pd.DataFrame([summary]).to_csv(result/"summary.tmp", index=False)
    (result/"summary.tmp").replace(result/"summary.csv")
    print(f"Verified {job:03}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 1)))
    p.add_argument("--skip-complete", action="store_true")
    args = p.parse_args()
    diagnose.verify_winding()
    args.output.mkdir(exist_ok=True, parents=True)
    paths = sorted(args.raw.glob("[0-9][0-9][0-9].npz"))
    require(bool(paths), "No input archives")
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(summarize, int(path.stem), path, args.output) for path in paths
                   if not args.skip_complete or not (args.output/path.stem/"summary.csv").exists()]
        for f in futures:
            f.result()


if __name__ == "__main__":
    main()
