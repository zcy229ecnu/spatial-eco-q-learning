"""Assign one space-time regime to each trajectory before any averaging over seeds.

The input is the late window of a run: cooperation fractions of 2 x 2 patches in 50-round
blocks. The label follows from

local_sd     Temporal SD of the smoothed local field, rms over the lattice.
synchrony    SD of lattice-mean cooperation / local_sd. It is 1 when all sites move together
             and tends to 0 when local cycles cancel.
rhythm       Height of the first main peak of the mean local autocorrelation. Among runs that
             are out of step it separates waves (regular local cycles) from irregular activity.

Synchronous runs are split into periodic and intermittent by the global-trough test of
learning_parameter_effects/analyze.py. That split is one of degree: the interval CV varies
continuously with gamma and L, so it is a subtype and not a regime.
"""

from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from engine import BLOCK, PATCH, ROOT

sys.path.insert(0, str(ROOT / "learning_parameter_effects" / "spatial_wave_check"))
from analyze import late_start, measure  # noqa: E402
from diagnose import angle_difference, phase_metrics  # noqa: E402

SMOOTHING = 1.0          # Gaussian SD in patches, i.e. two lattice sites.
MIN_LOCAL_SD = 0.02      # Below this the local field is stationary up to exploration noise.
MIN_SYNCHRONY = 0.60     # At or above this the lattice moves as one.
MIN_SWITCH = 0.30        # Change of synchrony between windows that counts as a change of state.
MIN_RHYTHM = 0.60        # Local cycles repeat with a definite period.
MIN_FRAME_SHARE = 0.50   # Share of phase maps with defects, or with a winding around the torus.
PHASE_CYCLES = 30
SAMPLES_PER_CYCLE = 40

STATIONARY, SYNCHRONOUS, WAVE = "stationary", "synchronous", "wave"
IRREGULAR, SWITCHING = "irregular", "switching"
REGIMES = (STATIONARY, SYNCHRONOUS, WAVE, SWITCHING, IRREGULAR)


def smooth(fields):
    """Local cooperation fraction, smoothed in space with periodic boundaries."""
    scale = np.float32(PATCH * PATCH * BLOCK)
    return gaussian_filter(fields.astype(np.float32) / scale, (0, SMOOTHING, SMOOTHING), mode="wrap")


def local_and_global_sd(field, cooperation):
    return float(np.sqrt(field.var(axis=0, dtype=np.float64).mean())), float(np.std(cooperation))


def local_autocorrelation(field):
    """Mean temporal autocorrelation of at most 25 x 25 evenly spaced patches."""
    stride = -(-field.shape[1] // 25)
    series = field[:, ::stride, ::stride].reshape(len(field), -1)
    length, power = len(series), 0.0
    for first in range(0, series.shape[1], 32):
        part = series[:, first:first + 32].astype(np.float64)
        spectrum = np.fft.rfft(part - part.mean(axis=0), 2 * length, axis=0)
        power = power + (np.abs(spectrum) ** 2).sum(axis=1)
    lags = length // 3
    curve = np.fft.irfft(power)[:lags] / np.arange(length, length - lags, -1)
    return curve / curve[0] if curve[0] > 0 else np.zeros(lags)


def dominant_cycle(curve):
    """Lag (blocks) and height of the first main peak after the first zero crossing."""
    below = np.flatnonzero(curve < 0)
    if not len(below):
        return 0, 0.0
    peaks = find_peaks(gaussian_filter1d(curve, 1.0)[below[0]:])[0] + below[0]
    if not len(peaks) or curve[peaks].max() <= 0:
        return 0, 0.0
    lag = peaks[curve[peaks] >= 0.7 * curve[peaks].max()][0]
    return int(lag), float(curve[lag])


def torus_winding(phase):
    """Largest typical number of phase turns around either direction of the periodic lattice."""
    turns = []
    for axis in (-1, -2):
        around = angle_difference(np.roll(phase, -1, axis=axis), phase).sum(axis=axis) / (2 * np.pi)
        turns.append(np.abs(np.median(np.rint(around), axis=-1)))
    return np.maximum(*turns)


def phase_structure(field, lag):
    """Phase order, spiral cores and torus windings over the last cycles of a rhythmic run."""
    stride = max(1, lag // SAMPLES_PER_CYCLE)
    field = field[-min(len(field), (PHASE_CYCLES + 2) * lag):]
    field = field[:len(field) // stride * stride]
    field = field.reshape(-1, stride, *field.shape[1:]).mean(axis=1)
    period = lag / stride
    band = (0.6 / period, min(0.45, 1.5 / period))
    filtered = sosfiltfilt(butter(2, band, fs=1.0, btype="bandpass", output="sos"), field, axis=0)
    guard = int(np.ceil(period))
    analytic = hilbert(filtered, axis=0)[guard:-guard]
    analytic = analytic[::max(1, len(analytic) // 120)]
    phase, _, charged, reliable_cells, _ = phase_metrics(analytic)
    cores = (charged & reliable_cells).sum(axis=(-2, -1))
    return {
        "phase_order": float(np.median(np.abs(np.exp(1j * phase).mean(axis=(-2, -1))))),
        "defects_median": float(np.median(cores)),
        "defect_frames": float(np.mean(cores > 0)),
        "torus_frames": float(np.mean(torus_winding(phase) > 0)),
    }


def classify(row):
    """Return the regime and its subtype from the statistics of one run."""
    windows = [row[f"synchrony_w{k}"] for k in (1, 2, 3)]
    if row["local_sd"] < MIN_LOCAL_SD:
        return STATIONARY, ""
    if min(windows) < MIN_SYNCHRONY <= max(windows) and max(windows) - min(windows) >= MIN_SWITCH:
        return SWITCHING, ""
    if row["synchrony"] >= MIN_SYNCHRONY:
        return SYNCHRONOUS, "periodic" if row["near_periodic"] else "intermittent"
    if row["rhythm"] < MIN_RHYTHM:
        return IRREGULAR, ""
    if row["defect_frames"] >= MIN_FRAME_SHARE:
        return WAVE, "spiral"
    if row["torus_frames"] >= MIN_FRAME_SHARE:
        return WAVE, "plane"
    return WAVE, "unresolved"


def describe(trace, fields):
    """All statistics of one run. trace and fields cover the run from its first block."""
    first = late_start(len(trace) * BLOCK) // BLOCK
    summary = measure(trace)
    field, cooperation = smooth(fields[first:]), trace[first:, 0]
    local_sd, global_sd = local_and_global_sd(field, cooperation)
    windows = []
    for part, mean in zip(np.split(field, 3), np.split(cooperation, 3)):
        part_local, part_global = local_and_global_sd(part, mean)
        windows.append(part_global / part_local if part_local else 0.0)
    lag, rhythm = dominant_cycle(local_autocorrelation(field))
    phase = dict(phase_order=np.nan, defects_median=np.nan, defect_frames=np.nan, torus_frames=np.nan)
    synchrony = global_sd / local_sd if local_sd else 0.0
    if local_sd >= MIN_LOCAL_SD and lag >= 5 and rhythm >= MIN_RHYTHM:
        phase = phase_structure(field, lag)
    keep = ("rounds", "late_start", "cooperation_mean", "cooperation_p05", "cooperation_p95",
            "cooperation_span", "cooperation_min", "environment_mean", "drops",
            "median_gap_rounds", "gap_cv", "window_check", "near_periodic")
    row = {
        **{name: summary[name] for name in keep},
        "local_sd": local_sd, "synchrony": synchrony,
        **{f"synchrony_w{k + 1}": value for k, value in enumerate(windows)},
        "rhythm": rhythm, "local_period_rounds": lag * BLOCK if lag else np.nan, **phase,
    }
    regime, subtype = classify(row)
    return {"regime": regime, "subtype": subtype, **row}
