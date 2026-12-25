"""Measure spatial phase coherence and phase winding in the recorded PGG fields."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt


HERE = Path(__file__).resolve().parent
SMOOTHING = (1.0, 2.0)
MIN_PROMINENCE = 0.22
MIN_AMPLITUDE_FRACTION = 0.15


def local_field(raw, side, scale, sigma):
    field = raw.reshape(-1, side, side).astype(np.float32) / scale
    return gaussian_filter(field, sigma=(0.0, sigma, sigma), mode="wrap")


def trough_indices(cooperation, block):
    return find_peaks(-cooperation, prominence=MIN_PROMINENCE, distance=1_000 // block)[0]


def one_cycle_phase(field):
    """Complex first harmonic on a single interval between adjacent cycle midpoints."""
    basis = np.exp(-2j * np.pi * np.arange(len(field)) / len(field))
    return 2 * np.einsum("t,tyx->yx", basis, field) / len(field)


def angle_difference(angle, other):
    return (angle - other + np.pi) % (2 * np.pi) - np.pi


def winding(phase):
    right = np.roll(phase, -1, axis=-1)
    down = np.roll(phase, -1, axis=-2)
    diagonal = np.roll(right, -1, axis=-2)
    turn = (
        angle_difference(right, phase) + angle_difference(diagonal, right)
        + angle_difference(down, diagonal) + angle_difference(phase, down)
    )
    return np.rint(turn / (2 * np.pi)).astype(np.int8)


def phase_metrics(complex_map):
    """One map or an array of maps. A winding is credible with four strong corners."""
    amplitude = np.abs(complex_map)
    phase = np.angle(complex_map)
    reliable = amplitude > np.maximum(
        1e-10, MIN_AMPLITUDE_FRACTION * np.median(amplitude, axis=(-2, -1), keepdims=True),
    )
    good_corner = reliable & np.roll(reliable, -1, axis=-1)
    good_cell = good_corner & np.roll(good_corner, -1, axis=-2)
    charged = winding(phase) != 0
    relative_phase = angle_difference(phase, np.angle(complex_map.mean(axis=(-2, -1), keepdims=True)))
    return phase, relative_phase, charged, good_cell, reliable


def measure_cycle(field):
    values = one_cycle_phase(field)
    phase, relative_phase, charged, good_cells, reliable = phase_metrics(values)
    p05, p95 = np.quantile(relative_phase[reliable], [0.05, 0.95])
    return {
        "coherence": np.abs(np.mean(np.exp(1j * phase[reliable]))),
        "phase_span_deg": np.rad2deg(p95 - p05),
        "phase_amp_median": np.median(np.abs(values)),
        "reliable_fraction": reliable.mean(),
        "raw_windings": charged.sum(),
        "qualified_windings": (charged & good_cells).sum(),
    }


def narrow_band(field, peaks, block):
    """Return the analytic signal on the interior of the detected cycles."""
    period = np.median(np.diff(peaks)) * block
    first_guard = int(np.ceil(period / block))
    start = max(first_guard, int(peaks[0]))
    stop = min(len(field) - first_guard, int(peaks[-1]))
    if stop <= start:
        raise ValueError("The time series must include several complete cycles.")
    bands = (0.65 / period, 1.45 / period)
    filtered = sosfiltfilt(butter(2, bands, fs=1 / block, btype="bandpass", output="sos"), field, axis=0)
    analytic = hilbert(filtered, axis=0)
    return analytic[start:stop], start, period


def time_resolved(field, peaks, block):
    """Check narrow-band phases throughout the interior of the detected cycles."""
    analytic, _, _ = narrow_band(field, peaks, block)
    rows = []
    for idx in range(0, len(analytic), 96):
        phase, _, charged, good_cells, reliable = phase_metrics(analytic[idx:idx + 96])
        cores = (charged & good_cells).sum(axis=(-2, -1))
        raw = charged.sum(axis=(-2, -1))
        r = np.abs(np.sum(np.exp(1j * phase) * reliable, axis=(-2, -1)) / reliable.sum(axis=(-2, -1)))
        rows.extend(zip(raw, cores, r))
    arr = np.asarray(rows)
    return {
        "maps": len(arr),
        "raw_maps_with_winding": np.count_nonzero(arr[:, 0]),
        "maps_with_qualified_winding": np.count_nonzero(arr[:, 1]),
        "max_qualified_windings": int(arr[:, 1].max()),
        "coherence_p05": np.quantile(arr[:, 2], 0.05),
        "coherence_median": np.median(arr[:, 2]),
    }


def verify_winding():
    # Counter-clockwise phase progression around a simple test vortex.
    x, y = np.meshgrid(np.arange(8) - 3.5, np.arange(8) - 3.5)
    assert abs(winding(np.arctan2(y, x))[3, 3]) == 1
    assert np.count_nonzero(winding(np.full((8, 8), -2.3))) == 0


def diagnose():
    verify_winding()
    cycles, frames = [], []
    for window in ("onset", "late"):
        with np.load(HERE / f"{window}_fields.npz", allow_pickle=False) as data:
            side, block = int(data["side"]), int(data["block"])
            dimensions = data["alpha"], data["seed"], data["cooperation"]
            raw_fields = (("cooperation", data["cooperation_counts"], block),
                          ("environment", data["environment"], 1))
            times = data["time"]
        for field_name, records, scale in raw_fields:
            for alpha, seed, fc, raw in zip(*dimensions, records):
                peaks = trough_indices(fc, block)
                edges = (peaks[:-1] + peaks[1:]) // 2
                for sigma in SMOOTHING:
                    filtered = local_field(raw, side, scale, sigma)
                    label = dict(window=window, field=field_name, alpha=alpha, seed=int(seed), sigma=sigma)
                    for left, peak, right in zip(edges[:-1], peaks[1:-1], edges[1:]):
                        span = filtered[left:right]
                        cycles.append(dict(
                            **label, trough_round=int(times[peak]), period=(right - left) * block,
                            **measure_cycle(span),
                        ))
                    # The time-resolved check uses the finer spatial smoothing scale.
                    if sigma == SMOOTHING[0]:
                        frames.append(dict(**label, **time_resolved(filtered, peaks, block)))
            print(f"Checked {window} {field_name} phases for all six runs.", flush=True)
    cycle_frame = pd.DataFrame(cycles)
    frame_results = pd.DataFrame(frames)
    cycle_frame.to_csv(HERE / "cycle_phase_metrics.csv", index=False, encoding="utf-8-sig")
    frame_results.to_csv(HERE / "time_resolved_phase_metrics.csv", index=False, encoding="utf-8-sig")
    summary = cycle_frame.groupby(["window", "field", "alpha", "sigma"]).agg(
        cycles=("period", "size"),
        coherence_min=("coherence", "min"),
        coherence_median=("coherence", "median"),
        phase_span_median=("phase_span_deg", "median"),
        phase_span_max=("phase_span_deg", "max"),
        raw_windings=("raw_windings", "sum"),
        qualified_windings=("qualified_windings", "sum"),
    )
    print(summary.round(5).to_string())
    print(frame_results.round(5).to_string(index=False))


if __name__ == "__main__":
    diagnose()
