"""Statistics and space-time regime of one run, from its block trace and 2 x 2 patch fields.

Stationarity and global troughs follow learning_parameter_effects/analyze.py. The remaining
quantities are computed on the last two thirds of the run:

local_sd     Temporal SD of local cooperation, rms over the lattice. Below MIN_LOCAL_SD the
             field only shows exploration noise.
synchrony    SD of the lattice mean / local_sd. 1: all sites move together. 0: cycles cancel.
rhythm       Height of the first main peak of the mean local autocorrelation (lag: local period).
cores        Phase singularities of the narrow-band local oscillation that can be followed for at
             least CORE_PERIODS local periods, mean number per frame. Filtered noise also has
             singularities and a few of them last by chance (null_cores: same count after
             shuffling the frames), so spirals must also make up MIN_LASTING of all of them.
"""

import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from model import BLOCK, PATCH, ROOT

for folder in ("learning_parameter_effects", "learning_parameter_effects/spatial_wave_check"):
    sys.path.insert(0, str(ROOT / folder))
from analyze import late_start, measure as measure_trace  # noqa: E402
from diagnose import angle_difference, winding  # noqa: E402

SMOOTHING = 1.0        # Gaussian SD in patches, i.e. two sites
MIN_LOCAL_SD = 0.02
MIN_SYNCHRONY = 0.60
MIN_RHYTHM = 0.30      # below this no local period is assigned
COLLAPSED = 0.75
CYCLES = 24            # local periods used for the phase analysis
FRAMES_PER_CYCLE = 24
CORE_PERIODS = 3.0
CORE_STEP = 2.5        # patches a core may move between frames
MIN_CORES = 1.0
MIN_LASTING = 0.5      # share of long-lived singularities among all, near 1 for intact spirals
REGIMES = ("stationary", "synchronous", "spiral", "plane", "irregular")


def smooth(patches):
    scale = np.float32(PATCH * PATCH * BLOCK)
    return gaussian_filter(patches.astype(np.float32) / scale, (0, SMOOTHING, SMOOTHING), mode="wrap")


def local_period(field):
    """Lag (blocks, interpolated) and height of the first main peak of the local autocorrelation."""
    stride = -(-field.shape[1] // 25)
    series = field[:, ::stride, ::stride].reshape(len(field), -1).astype(np.float64)
    series -= series.mean(axis=0)
    length = len(series)
    lags, power = length // 3, 0.0
    for first in range(0, series.shape[1], 64):
        power = power + (np.abs(np.fft.rfft(series[:, first:first + 64], 2 * length, axis=0)) ** 2).sum(axis=1)
    curve = np.fft.irfft(power)[:lags] / np.arange(length, length - lags, -1)
    if curve[0] <= 0:
        return np.nan, 0.0
    curve = gaussian_filter1d(curve / curve[0], 1.0)
    below = np.flatnonzero(curve < 0)
    if not len(below):
        return np.nan, 0.0
    peaks = find_peaks(curve[below[0]:])[0] + below[0]
    if not len(peaks) or curve[peaks].max() <= 0:
        return np.nan, 0.0
    lag = peaks[curve[peaks] >= 0.7 * curve[peaks].max()][0]
    left, top, right = curve[lag - 1:lag + 2]
    return float(lag + 0.5 * (left - right) / (left - 2 * top + right)), float(top)


def analytic_signal(field, period):
    """Narrow-band oscillation over the last CYCLES periods, and the frames per period."""
    stride = max(1, int(period // FRAMES_PER_CYCLE))
    field = field[-min(len(field), int((CYCLES + 2) * period)):]
    field = field[:len(field) // stride * stride]
    field = field.reshape(-1, stride, *field.shape[1:]).mean(axis=1)
    cycle = period / stride
    band = (0.65 / cycle, min(0.45, 1.45 / cycle))
    filtered = sosfiltfilt(butter(2, band, fs=1.0, btype="bandpass", output="sos"), field, axis=0)
    cut = int(np.ceil(cycle))
    return hilbert(filtered, axis=0)[cut:-cut].astype(np.complex64), cycle


def core_tracks(charges):
    """First and last frame of every singularity: equal sign, nearest within CORE_STEP patches."""
    shape = np.array(charges.shape[1:])
    spans, ids = [], np.empty(0, int)
    places, signs = np.empty((0, 2), int), np.empty(0, np.int8)
    for frame, chart in enumerate(charges):
        found = np.argwhere(chart)
        found_signs = chart[tuple(found.T)]
        new_ids = np.full(len(found), -1)
        if len(places) and len(found):
            apart = np.abs(places[:, None] - found[None])
            distance = np.linalg.norm(np.minimum(apart, shape - apart), axis=-1)
            allowed = (distance <= CORE_STEP) & (signs[:, None] == found_signs[None])
            old, new = linear_sum_assignment(np.where(allowed, distance, 1e6))
            kept = allowed[old, new]
            new_ids[new[kept]] = ids[old[kept]]
        for k in range(len(found)):
            if new_ids[k] < 0:
                new_ids[k] = len(spans)
                spans.append([frame, frame])
            spans[new_ids[k]][1] = frame
        places, signs, ids = found, found_signs, new_ids
    return np.array(spans, int).reshape(-1, 2)


def lasting_cores(signal, cycle):
    """Mean number per frame of singularities that last CORE_PERIODS periods, and of all of them."""
    charges = winding(np.angle(signal))
    # A lattice full of defects is noise at the scale of the grid. Tracking it would be meaningless.
    total = float((charges != 0).sum(axis=(1, 2)).mean())
    if total > 0.05 * charges[0].size:
        return 0.0, total
    spans = core_tracks(charges)
    if not len(spans):
        return 0.0, 0.0
    length = spans[:, 1] - spans[:, 0] + 1
    return float(length[length >= CORE_PERIODS * cycle].sum() / len(signal)), total


def torus_winding(signal):
    phase, turns = np.angle(signal), []
    for axis in (-1, -2):
        around = angle_difference(np.roll(phase, -1, axis=axis), phase).sum(axis=axis) / (2 * np.pi)
        turns.append(np.abs(np.median(np.rint(around), axis=-1)))
    return float(np.mean(np.maximum(*turns) > 0))


def wavelength(signal):
    """2 pi / median local wavenumber in lattice sites, over sites of reliable amplitude."""
    signal = signal[::max(1, len(signal) // 100)]
    typical, kept = 0.5 * np.median(np.abs(signal)), []
    for values in signal:
        steps = [np.angle(np.roll(values, -1, axis) * np.conj(np.roll(values, 1, axis))) / 2 for axis in (0, 1)]
        kept.append(np.hypot(*steps)[np.abs(values) > typical])
    return float(PATCH * 2 * np.pi / np.median(np.concatenate(kept)))


def null_cores(field, period, rng):
    """Lasting cores after shuffling the frames: same spatial patterns, no temporal order."""
    return lasting_cores(*analytic_signal(field[rng.permutation(len(field))], period))[0]


def classify(row):
    if row["local_sd"] < MIN_LOCAL_SD:
        return "stationary"
    if row["synchrony"] >= MIN_SYNCHRONY:
        return "synchronous"
    if row["cores"] >= MIN_CORES and row["cores"] >= MIN_LASTING * row["cores_all"]:
        return "spiral"
    if row["torus_share"] >= 0.5:
        return "plane"
    return "irregular"


def settled(trace, patches):
    """Three-window check of the scan, plus the local amplitude and the crisis-state share."""
    first = late_start(len(trace) * BLOCK) // BLOCK
    late = np.split(trace[first:], 3)
    local = [np.sqrt(part[::4].astype(np.float32).var(axis=0).mean()) / (PATCH * PATCH * BLOCK)
             for part in np.split(patches[first:], 3)]
    return dict(window_check=bool(measure_trace(trace[:, :2])["window_check"]
                                  and np.ptp(local) <= 0.02
                                  and np.ptp([part[:, 2].mean() for part in late]) <= 0.02),
                local_sd_drift=float(np.ptp(local)))


def describe(trace, patches, null_seed=None):
    first = late_start(len(trace) * BLOCK) // BLOCK
    summary, late = measure_trace(trace[:, :2]), trace[first:]
    field = smooth(patches[first:])
    local_sd = float(np.sqrt(field.var(axis=0, dtype=np.float64).mean()))
    global_sd = float(late[:, 0].std())
    keep = ("rounds", "observed_rounds", "cooperation_mean", "cooperation_span", "cooperation_min",
            "environment_mean", "drops", "median_gap_rounds", "gap_cv", "near_periodic",
            "fc_mean_drift", "env_mean_drift")
    row = {**{name: summary[name] for name in keep},
           "state0": late[:, 2].mean(), "state2": late[:, 3].mean(), "switches": late[:, 4].mean(),
           "environment_span": np.ptp(np.quantile(late[:, 1], [0.05, 0.95])),
           "local_sd": local_sd, "synchrony": global_sd / local_sd if local_sd else 0.0,
           "collapsed_share": float((field < COLLAPSED).mean()),
           "rhythm": 0.0, "period": np.nan, "wavelength": np.nan, "cores": 0.0, "cores_all": np.nan,
           "torus_share": 0.0, "phase_order": np.nan, "null_cores": np.nan}
    signal = None
    if local_sd >= MIN_LOCAL_SD:
        period, row["rhythm"] = local_period(field)
        if row["rhythm"] >= MIN_RHYTHM and period >= 5:
            row["period"] = period * BLOCK
            signal, cycle = analytic_signal(field, period)
            row["cores"], row["cores_all"] = lasting_cores(signal, cycle)
            row["torus_share"] = torus_winding(signal)
            unit = signal / np.maximum(np.abs(signal), 1e-12)
            row["phase_order"] = float(np.abs(unit.mean(axis=(1, 2))).mean())
            row["wavelength"] = wavelength(signal)
            if null_seed is not None:
                tail = field[-min(len(field), int((CYCLES + 2) * period)):]
                row["null_cores"] = null_cores(tail, period, np.random.default_rng(null_seed))
    row["regime"] = classify(row)
    return row, signal
