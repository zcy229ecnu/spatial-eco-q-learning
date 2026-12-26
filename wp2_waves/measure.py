"""Period, wavelength, front speed and spiral cores of recorded cooperation fields.

A field is an array (time, row, column) of local cooperation rates on a periodic lattice.
Phase singularities use the detection and the tracking of
learning_parameter_effects/spatial_wave_check. Only the band-pass filter is centred differently:
there on the interval between global troughs, which waves do not have, here on the local period.
"""

import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.optimize import linear_sum_assignment
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from kernel import ROOT

sys.path.insert(0, str(ROOT / "learning_parameter_effects" / "spatial_wave_check"))
from diagnose import phase_metrics, winding  # noqa: E402
from track_candidates import TRACK_STEP  # noqa: E402

COLLAPSED, RECOVERED = 0.75, 0.90   # Thresholds of the local cooperation rate, as in WP1.
MIN_FRONT_FIT = 0.9                 # Explained variance of a local plane fit to arrival times.


def smooth(field, sigma):
    return gaussian_filter(field, (0, sigma, sigma), mode="wrap")


def local_period(field, sites=25):
    """Lag (frames) and height of the first main peak of the mean local autocorrelation."""
    row, col = (-(-n // sites) for n in field.shape[1:])
    series = field[:, ::row, ::col].reshape(len(field), -1).astype(np.float64)
    series -= series.mean(axis=0)
    length = len(series)
    lags = length // 3
    power = (np.abs(np.fft.rfft(series, 2 * length, axis=0)) ** 2).sum(axis=1)
    curve = np.fft.irfft(power)[:lags] / np.arange(length, length - lags, -1)
    if curve[0] <= 0:
        return np.nan, 0.0
    curve = gaussian_filter1d(curve / curve[0], 1.0)
    if not (curve < 0).any():
        return np.nan, 0.0
    first = np.flatnonzero(curve < 0)[0]
    peaks = find_peaks(curve[first:])[0] + first
    if not len(peaks) or curve[peaks].max() <= 0:
        return np.nan, 0.0
    lag = peaks[curve[peaks] >= 0.7 * curve[peaks].max()][0]
    # Parabola through the peak: a resolution finer than one frame.
    left, top, right = curve[lag - 1:lag + 2]
    return float(lag + 0.5 * (left - right) / (left - 2 * top + right)), float(top)


def synchrony(field):
    """SD of the lattice mean over the rms local SD. 1: all sites move together. 0: cycles cancel."""
    # Row by row to limit the memory of long recordings.
    rows = [field[:, row].var(axis=0, dtype=np.float64) for row in range(field.shape[1])]
    local = np.sqrt(np.mean(rows))
    return float(field.mean(axis=(1, 2), dtype=np.float64).std() / local) if local else 0.0


def analytic_signal(field, period, guard=1.0):
    """Narrow-band local oscillation. ``guard`` periods are cut from both ends."""
    band = (0.65 / period, min(0.45, 1.45 / period))
    sos = butter(2, band, fs=1.0, btype="bandpass", output="sos")
    cut = int(np.ceil(guard * period))
    signal = np.empty((len(field) - 2 * cut, *field.shape[1:]), dtype=np.complex64)
    for row in range(field.shape[1]):  # Row by row to limit the memory of long recordings.
        signal[:, row] = hilbert(sosfiltfilt(sos, field[:, row], axis=0), axis=0)[cut:-cut]
    return signal


def wavelength(signal, stride=1):
    """2 pi / |k| at the median local wavenumber of the phase, over sites of reliable amplitude."""
    typical = 0.5 * np.median(np.abs(signal[::stride]))
    kept = []
    for values in signal[::stride]:
        # A baseline of four sites suppresses the pixel noise of the phase.
        steps = [np.angle(np.roll(values, -2, axis) * np.conj(np.roll(values, 2, axis))) / 4
                 for axis in (0, 1)]
        kept.append(np.hypot(*steps)[np.abs(values) > typical])
    return float(2 * np.pi / np.median(np.concatenate(kept)))


def arrivals(field):
    """Times (frames, interpolated) at which each site collapses, one (time, row, col) per event.

    A site must recover above RECOVERED before its next collapse counts.
    """
    events = []
    ready = np.zeros(field.shape[1:], dtype=bool)
    for t in range(1, len(field)):
        ready |= field[t - 1] > RECOVERED
        rows, cols = np.nonzero(ready & (field[t] < COLLAPSED))
        before, after = field[t - 1, rows, cols], field[t, rows, cols]
        fraction = np.clip((before - COLLAPSED) / (before - after), 0, 1)
        events.append(np.column_stack((t - 1 + fraction, rows, cols)))
        ready[rows, cols] = False
    return np.concatenate(events)


def front_speeds(field, period, reach=4, step=3):
    """Speeds (sites per frame) from plane fits to the arrival times around evenly spaced sites.

    Every fit uses the (2 reach + 1)^2 sites around the center, each at its collapse closest in
    time to that of the center. Fits that explain little variance (merging or curling fronts,
    simultaneous nucleation) are dropped.
    """
    rows, cols = field.shape[1:]
    times = [[[] for _ in range(cols)] for _ in range(rows)]
    for t, row, col in arrivals(field):
        times[int(row)][int(col)].append(t)
    offsets = np.arange(-reach, reach + 1)
    y, x = (part.ravel() for part in np.meshgrid(offsets, offsets, indexing="ij"))
    speeds = []
    for row in range(0, rows, step):
        for col in range(0, cols, step):
            around = [np.asarray(times[(row + dy) % rows][(col + dx) % cols]) for dy, dx in zip(y, x)]
            for center in times[row][col]:
                near = np.full(len(y), np.nan)
                for k, other in enumerate(around):
                    if len(other):
                        gap = other - center
                        best = gap[np.abs(gap).argmin()]
                        near[k] = best if abs(best) < period / 2 else np.nan
                good = np.isfinite(near)
                if good.sum() < 0.9 * len(y):
                    continue
                design = np.column_stack((y[good], x[good], np.ones(good.sum())))
                solution, *_ = np.linalg.lstsq(design, near[good], rcond=None)
                spread = near[good].var()
                if spread <= 0:
                    continue
                explained = 1 - np.mean((near[good] - design @ solution) ** 2) / spread
                if explained >= MIN_FRONT_FIT:
                    speeds.append(1 / np.hypot(*solution[:2]))
    return np.asarray(speeds)


def core_charges(signal):
    """Topological charge of every lattice cell, by the existing detection in two versions.

    ``strong`` keeps the rule of diagnose.py that all four corners must have at least 15% of the
    median amplitude. The amplitude vanishes at the center of a spiral, so this rule rejects
    many real cores. ``every`` counts each cell around which the phase turns once.
    """
    every, strong = [], []
    for first in range(0, len(signal), 96):
        phase, _, charged, good, _ = phase_metrics(signal[first:first + 96])
        every.append(winding(phase))
        strong.append(every[-1] * (charged & good))
    return np.concatenate(every), np.concatenate(strong)


def link(charges):
    """First and last frame of every core. The rule is that of track_candidates.tracks:

    cores of equal sign in consecutive frames, at most TRACK_STEP sites apart, matched so that
    the total distance is smallest.
    """
    shape = np.array(charges.shape[1:])
    spans, open_ids = [], np.empty(0, dtype=np.int64)
    places, signs = np.empty((0, 2), dtype=np.int64), np.empty(0, dtype=np.int8)
    for frame, chart in enumerate(charges):
        found = np.argwhere(chart)
        found_signs = chart[tuple(found.T)]
        ids = np.full(len(found), -1, dtype=np.int64)
        if len(places) and len(found):
            apart = np.abs(places[:, None] - found[None])
            distance = np.linalg.norm(np.minimum(apart, shape - apart), axis=-1)
            allowed = (distance <= TRACK_STEP) & (signs[:, None] == found_signs[None])
            old, new = linear_sum_assignment(np.where(allowed, distance, 1e6))
            kept = allowed[old, new]
            ids[new[kept]] = open_ids[old[kept]]
        for k in np.flatnonzero(ids < 0):
            ids[k] = len(spans)
            spans.append([frame, frame])
        for k in ids:
            spans[k][1] = frame
        places, signs, open_ids = found, found_signs, ids
    return np.array(spans, dtype=np.int64).reshape(-1, 2)


def torus_winding(signal):
    """Phase turns around the columns direction, the median over rows and frames."""
    turns = np.angle(np.roll(signal, -1, axis=2) * np.conj(signal)).sum(axis=2) / (2 * np.pi)
    return float(np.median(np.rint(turns)))
