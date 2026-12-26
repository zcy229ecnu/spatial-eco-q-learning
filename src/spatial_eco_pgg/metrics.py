"""Trajectory, phase-coherence, topological winding, correlation-length, and attractor diagnostics."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.signal import butter, find_peaks, hilbert, sosfiltfilt

from .engine import BLOCK

_TRAPEZOID = getattr(np, "trapezoid", np.trapz)


# Thresholds matching learning_parameter_effects/analyze.py
MIN_PROMINENCE = 0.05
MIN_DROPS_FOR_PERIOD = 6
MAX_GAP_CV = 0.20
MAX_MEAN_DRIFT = 0.015
MAX_SD_DRIFT = 0.020
MAX_ENV_DRIFT = 0.015
MIN_GAP_ROUNDS = 500
MIN_AMPLITUDE_FRACTION = 0.15


def late_start(rounds: int, block: int = BLOCK) -> int:
    """Start round for the final two-thirds, split into three equal diagnostic windows."""
    return rounds - (rounds // (9 * block)) * (6 * block)


def troughs(
    cooperation: np.ndarray,
    block: int = BLOCK,
    prominence: float = MIN_PROMINENCE,
    min_gap_rounds: int = MIN_GAP_ROUNDS,
) -> np.ndarray:
    """Locate cooperation trough indices in a block-averaged cooperation series."""
    return find_peaks(
        -cooperation,
        prominence=prominence,
        distance=max(1, min_gap_rounds // block),
    )[0]


def spectral_period(series: np.ndarray, block: int = BLOCK) -> tuple[float, float]:
    """Estimate dominant oscillation period (in rounds) and spectral power concentration."""
    n = len(series)
    if n < 32:
        return float("nan"), float("nan")
    centered = series - series.mean()
    total_var = float(np.dot(centered, centered))
    if total_var < 1e-18:
        return float("nan"), 0.0
    window = np.hanning(n)
    nfft = max(4 * n, 1024)
    power = np.abs(np.fft.rfft(centered * window, n=nfft)) ** 2
    power[0] = 0.0
    # Exclude periods shorter than 4 blocks or longer than half the observation window
    min_bin = max(2, int(np.ceil(2.0 * nfft / n)))
    max_bin = min(len(power) - 1, nfft // 4)
    if max_bin <= min_bin:
        return float("nan"), 0.0
    peak_idx = min_bin + int(np.argmax(power[min_bin : max_bin + 1]))
    period_rounds = float(nfft * block / peak_idx)
    lo = max(1, peak_idx - 4)
    hi = min(len(power), peak_idx + 5)
    concentration = float(power[lo:hi].sum() / max(1e-30, power[1:].sum()))
    return period_rounds, concentration


def measure_trace(trace: np.ndarray, block: int = BLOCK) -> dict[str, float | int | bool | str]:
    """Measure late-window cooperation, stationarity, recurrence, and periodicity.

    Matches learning_parameter_effects/analyze.py:measure on all core columns while adding
    spectral_period_rounds and spectral_concentration for low-amplitude / subharmonic regimes.
    """
    rounds = len(trace) * block
    start = late_start(rounds, block)
    late = trace[start // block :]
    fc, env = late.T
    blocks = fc.reshape(3, -1)
    env_blocks = env.reshape(3, -1)
    mean_drift = float(np.ptp(blocks.mean(axis=1)))
    sd_drift = float(np.ptp(blocks.std(axis=1)))
    env_drift = float(np.ptp(env_blocks.mean(axis=1)))
    checked = bool(
        mean_drift <= MAX_MEAN_DRIFT
        and sd_drift <= MAX_SD_DRIFT
        and env_drift <= MAX_ENV_DRIFT
    )
    low, high = np.quantile(fc, [0.05, 0.95])

    peaks = troughs(fc, block=block)
    counts = np.bincount(peaks // blocks.shape[1], minlength=3)
    gaps = np.diff(peaks) * block
    gap_median = float(np.median(gaps)) if len(gaps) else float("nan")
    gap_cv = float(np.std(gaps, ddof=1) / np.mean(gaps)) if len(gaps) >= 2 else float("nan")
    recurring = bool(len(peaks) >= 3 and np.count_nonzero(counts) >= 2)
    near_periodic = bool(
        len(peaks) >= MIN_DROPS_FOR_PERIOD
        and np.all(counts > 0)
        and gap_cv <= MAX_GAP_CV
    )
    if near_periodic:
        regime = "near-periodic"
    elif recurring:
        regime = "irregular recurrence"
    elif len(peaks):
        regime = "rare dips"
    else:
        regime = "no large dips"

    spec_period, spec_conc = spectral_period(fc, block=block)

    return {
        "rounds": int(rounds),
        "late_start": int(start),
        "observed_rounds": int(rounds - start),
        "bin_rounds": int(block),
        "cooperation_mean": float(fc.mean()),
        "cooperation_sd": float(fc.std()),
        "cooperation_p05": float(low),
        "cooperation_p95": float(high),
        "cooperation_span": float(high - low),
        "cooperation_min": float(fc.min()),
        "cooperation_max": float(fc.max()),
        "environment_mean": float(env.mean()),
        "drops": int(len(peaks)),
        "drops_per_100k": float(len(peaks) * 100_000 / (rounds - start)),
        "drops_w1": int(counts[0]),
        "drops_w2": int(counts[1]),
        "drops_w3": int(counts[2]),
        "median_gap_rounds": gap_median,
        "gap_cv": gap_cv,
        "spectral_period_rounds": spec_period,
        "spectral_concentration": spec_conc,
        "fc_mean_drift": mean_drift,
        "fc_sd_drift": sd_drift,
        "env_mean_drift": env_drift,
        "window_check": checked,
        "recurring": recurring,
        "near_periodic": near_periodic,
        "regime": regime,
    }


def measure_eco_trace(
    trace: np.ndarray,
    greedy_occ: np.ndarray | None = None,
    tail_rounds: int | None = None,
    block: int = BLOCK,
) -> dict[str, float | int | bool | str]:
    """Measure full 7-column ecological-learning trace on the late stationary window.

    Columns of trace: [fc, env, p_s0, p_s1, p_s2, state_switch_rate, greedy_c].
    """
    base = measure_trace(trace[:, :2], block=block)
    rounds = int(base["rounds"])
    start = int(base["late_start"])
    late = trace[start // block :]
    fc = late[:, 0]
    env = late[:, 1]
    p_s0 = late[:, 2]
    p_s1 = late[:, 3]
    p_s2 = late[:, 4]
    sw = late[:, 5]
    gc = late[:, 6]

    env_p05, env_p95 = np.quantile(env, [0.05, 0.95])
    gc_p05, gc_p95 = np.quantile(gc, [0.05, 0.95])
    env_period, env_conc = spectral_period(env, block=block)

    # Pearson correlation between cooperation and environment
    fc_c = fc - fc.mean()
    env_c = env - env.mean()
    denom = float(np.sqrt(np.dot(fc_c, fc_c) * np.dot(env_c, env_c)))
    fc_env_corr = float(np.dot(fc_c, env_c) / denom) if denom > 1e-12 else 0.0

    # Signed phase-plane loop area in (f_C, n): positive = counter-clockwise
    if len(fc) >= 3:
        dx = np.diff(fc_c)
        dy = np.diff(env_c)
        xm = 0.5 * (fc_c[:-1] + fc_c[1:])
        ym = 0.5 * (env_c[:-1] + env_c[1:])
        signed_area_total = float(0.5 * np.sum(xm * dy - ym * dx))
        obs_rounds = float(base["observed_rounds"])
        loop_area_per_100k = signed_area_total * 100_000.0 / max(1.0, obs_rounds)
        period = float(base["spectral_period_rounds"])
        if np.isfinite(period) and period > 0:
            loop_area_per_cycle = signed_area_total * (period / max(1.0, obs_rounds))
        else:
            loop_area_per_cycle = float("nan")
    else:
        loop_area_per_100k = 0.0
        loop_area_per_cycle = float("nan")

    # Ecological collapse indicator: trapped in crisis state S_0 with near-zero cooperation
    eco_collapsed = bool(float(env.mean()) < 0.05 and float(fc.mean()) < 0.05)

    out: dict[str, float | int | bool | str] = {
        **base,
        "env_sd": float(env.std()),
        "env_p05": float(env_p05),
        "env_p95": float(env_p95),
        "env_span": float(env_p95 - env_p05),
        "env_min": float(env.min()),
        "env_max": float(env.max()),
        "env_spectral_period_rounds": env_period,
        "env_spectral_concentration": env_conc,
        "p_s0_mean": float(p_s0.mean()),
        "p_s1_mean": float(p_s1.mean()),
        "p_s2_mean": float(p_s2.mean()),
        "switch_rate_mean": float(sw.mean()),
        "switch_rate_max": float(sw.max()),
        "greedy_c_mean": float(gc.mean()),
        "greedy_c_sd": float(gc.std()),
        "greedy_c_p05": float(gc_p05),
        "greedy_c_p95": float(gc_p95),
        "greedy_c_span": float(gc_p95 - gc_p05),
        "in_coexistence_band": float(np.mean((gc >= 0.1) & (gc <= 0.9))),
        "fc_env_corr": fc_env_corr,
        "loop_area_per_100k": loop_area_per_100k,
        "loop_area_per_cycle": loop_area_per_cycle,
        "eco_collapsed": eco_collapsed,
    }

    if greedy_occ is not None and tail_rounds is not None and tail_rounds > 0:
        frac = np.asarray(greedy_occ, dtype=np.float64) / float(tail_rounds)
        out["fraction_mostly_c"] = float(np.mean(frac >= 0.9))
        out["fraction_mostly_d"] = float(np.mean(frac <= 0.1))
        out["fraction_switching_pref"] = float(np.mean((frac > 0.1) & (frac < 0.9)))
    return out


def local_field(raw: np.ndarray, side: int, scale: float, sigma: float = 1.0) -> np.ndarray:
    """Convert raw block counts (T, N) to periodic Gaussian-smoothed local field (T, L, L)."""
    field = raw.reshape(-1, side, side).astype(np.float32) / float(scale)
    if sigma > 0.0:
        return gaussian_filter(field, sigma=(0.0, sigma, sigma), mode="wrap")
    return field


def angle_difference(angle: np.ndarray, other: np.ndarray) -> np.ndarray:
    return (angle - other + np.pi) % (2.0 * np.pi) - np.pi


def one_cycle_phase(field: np.ndarray) -> np.ndarray:
    """Complex first harmonic on an interval of length T."""
    n = len(field)
    basis = np.exp(-2j * np.pi * np.arange(n) / n)
    return 2.0 * np.einsum("t,tyx->yx", basis, field) / n


def winding(phase: np.ndarray) -> np.ndarray:
    """Plaquette phase winding number on the periodic square lattice (detects spiral/vortex cores)."""
    right = np.roll(phase, -1, axis=-1)
    down = np.roll(phase, -1, axis=-2)
    diagonal = np.roll(right, -1, axis=-2)
    turn = (
        angle_difference(right, phase)
        + angle_difference(diagonal, right)
        + angle_difference(down, diagonal)
        + angle_difference(phase, down)
    )
    return np.rint(turn / (2.0 * np.pi)).astype(np.int8)


def torus_winding(phase: np.ndarray) -> tuple[float, float, int, int]:
    """Compute global phase winding along the periodic x and y cycles of the torus T^2.

    A planar traveling wave wrapping W_x times around x has W_x != 0 and zero plaquette vortices.
    Returns (mean_wx, mean_wy, median_int_wx, median_int_wy).
    """
    dx = angle_difference(np.roll(phase, -1, axis=-1), phase)
    dy = angle_difference(np.roll(phase, -1, axis=-2), phase)
    wx_rows = dx.sum(axis=-1) / (2.0 * np.pi)
    wy_cols = dy.sum(axis=-2) / (2.0 * np.pi)
    mean_wx = float(np.mean(wx_rows))
    mean_wy = float(np.mean(wy_cols))
    med_wx = int(np.rint(np.median(wx_rows)))
    med_wy = int(np.rint(np.median(wy_cols)))
    return mean_wx, mean_wy, med_wx, med_wy


def phase_metrics(complex_map: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extract phase, relative phase, plaquette winding mask, reliable cells, and reliable sites."""
    amplitude = np.abs(complex_map)
    phase = np.angle(complex_map)
    reliable = amplitude > np.maximum(
        1e-10,
        MIN_AMPLITUDE_FRACTION * np.median(amplitude, axis=(-2, -1), keepdims=True),
    )
    good_corner = reliable & np.roll(reliable, -1, axis=-1)
    good_cell = good_corner & np.roll(good_corner, -1, axis=-2)
    charged = winding(phase) != 0
    mean_vec = complex_map.mean(axis=(-2, -1), keepdims=True)
    relative_phase = angle_difference(phase, np.angle(mean_vec))
    return phase, relative_phase, charged, good_cell, reliable


def measure_cycle(field: np.ndarray) -> dict[str, float | int]:
    """Phase coherence, phase spread, plaquette vortices, and torus windings over one local cycle."""
    values = one_cycle_phase(field)
    phase, relative_phase, charged, good_cells, reliable = phase_metrics(values)
    rel_valid = relative_phase[reliable]
    p05, p95 = np.quantile(rel_valid, [0.05, 0.95])
    wx_mean, wy_mean, wx_int, wy_int = torus_winding(phase)
    return {
        "coherence": float(np.abs(np.mean(np.exp(1j * phase[reliable])))),
        "phase_span_deg": float(np.rad2deg(p95 - p05)),
        "phase_amp_median": float(np.median(np.abs(values))),
        "reliable_fraction": float(reliable.mean()),
        "raw_windings": int(charged.sum()),
        "qualified_windings": int((charged & good_cells).sum()),
        "torus_wx_mean": wx_mean,
        "torus_wy_mean": wy_mean,
        "torus_wx_int": wx_int,
        "torus_wy_int": wy_int,
    }


def narrow_band(field: np.ndarray, period_rounds: float, block: int = BLOCK) -> tuple[np.ndarray, int]:
    """Return narrow-band Hilbert analytic signal centered on period_rounds, trimmed of edge transients."""
    n = len(field)
    guard = min(n // 5, max(4, int(np.ceil(period_rounds / block))))
    nyquist = 0.5 / block
    low = max(1e-6, 0.55 / period_rounds)
    high = min(nyquist * 0.95, 1.55 / period_rounds)
    if high <= low or n <= 2 * guard + 8:
        raise ValueError("Series too short or period outside filterable band.")
    sos = butter(2, (low, high), fs=1.0 / block, btype="bandpass", output="sos")
    filtered = sosfiltfilt(sos, field - field.mean(axis=0, keepdims=True), axis=0)
    analytic = hilbert(filtered, axis=0)
    return analytic[guard : n - guard], guard


def time_resolved_phase(
    field: np.ndarray,
    period_rounds: float,
    block: int = BLOCK,
) -> dict[str, float | int]:
    """Compute time-resolved Kuramoto coherence R(t), vortex core counts, and torus windings."""
    analytic, _ = narrow_band(field, period_rounds, block=block)
    side = field.shape[1]
    # Subsample uniformly if very long so large L=200 runs stay fast while spanning all cycles
    frame_stride = max(1, len(analytic) // 400)
    analytic = analytic[::frame_stride]
    r_list = []
    core_list = []
    raw_list = []
    wx_list = []
    wy_list = []
    for idx in range(0, len(analytic), 64):
        chunk = analytic[idx : idx + 64]
        phase, _, charged, good_cells, reliable = phase_metrics(chunk)
        cores = (charged & good_cells).sum(axis=(-2, -1))
        raw = charged.sum(axis=(-2, -1))
        denom = np.maximum(1, reliable.sum(axis=(-2, -1)))
        r_vals = np.abs(np.sum(np.exp(1j * phase) * reliable, axis=(-2, -1)) / denom)
        r_list.append(r_vals)
        core_list.append(cores)
        raw_list.append(raw)
        # Vectorized torus winding across all frames in chunk
        dx = angle_difference(np.roll(phase, -1, axis=-1), phase)
        dy = angle_difference(np.roll(phase, -1, axis=-2), phase)
        wx_i = np.rint(np.median(dx.sum(axis=-1) / (2.0 * np.pi), axis=-1)).astype(np.int64)
        wy_i = np.rint(np.median(dy.sum(axis=-2) / (2.0 * np.pi), axis=-1)).astype(np.int64)
        wx_list.append(np.abs(wx_i))
        wy_list.append(np.abs(wy_i))
    r_arr = np.concatenate(r_list)
    cores_arr = np.concatenate(core_list)
    raw_arr = np.concatenate(raw_list)
    w_torus = np.maximum(np.concatenate(wx_list), np.concatenate(wy_list))
    return {
        "frames": int(len(r_arr)),
        "coherence_mean": float(r_arr.mean()),
        "coherence_median": float(np.median(r_arr)),
        "coherence_p05": float(np.quantile(r_arr, 0.05)),
        "coherence_p95": float(np.quantile(r_arr, 0.95)),
        "qualified_windings_mean": float(cores_arr.mean()),
        "qualified_windings_median": float(np.median(cores_arr)),
        "qualified_windings_max": int(cores_arr.max()),
        "defect_density_per_10k": float(cores_arr.mean() * 10_000.0 / (side * side)),
        "frames_with_winding_frac": float((cores_arr > 0).mean()),
        "raw_windings_mean": float(raw_arr.mean()),
        "torus_winding_nonzero_frac": float((w_torus > 0).mean()),
        "torus_winding_median": float(np.median(w_torus)),
    }


def spatial_autocorrelation(field: np.ndarray, max_frames: int = 600) -> tuple[np.ndarray, np.ndarray]:
    """Compute time-averaged isotropic 2D spatial autocorrelation C(r) via Wiener-Khinchin FFT.

    Uses fluctuations around the spatiotemporal mean mu = field.mean() so global synchronization
    produces C(r) -> R_sync^2 > 0 at r = L/2 while finite-range domains decay to 0 over distance xi.
    Returns (r_bins, C(r)) normalized so C(0) = 1.
    """
    side = field.shape[1]
    step = max(1, len(field) // max_frames)
    sub = field[::step].astype(np.float64)
    fluct = sub - float(sub.mean())
    var0 = float(np.mean(fluct * fluct))
    if var0 < 1e-18:
        r_vals = np.arange(side // 2 + 1, dtype=np.float64)
        return r_vals, np.ones_like(r_vals)
    fft2 = np.fft.rfft2(fluct, axes=(-2, -1))
    power = (fft2 * np.conj(fft2)).real.mean(axis=0)
    corr2d = np.fft.irfft2(power, s=(side, side)) / (side * side * var0)

    dy = np.minimum(np.arange(side), side - np.arange(side))[:, None]
    dx = np.minimum(np.arange(side), side - np.arange(side))[None, :]
    dist = np.rint(np.hypot(dy, dx)).astype(np.int32)
    max_r = side // 2
    r_bins = np.arange(max_r + 1, dtype=np.float64)
    c_r = np.empty(max_r + 1, dtype=np.float64)
    for r in range(max_r + 1):
        c_r[r] = corr2d[dist == r].mean()
    c_r /= max(1e-15, c_r[0])
    return r_bins, c_r


def correlation_length(field: np.ndarray, max_frames: int = 600) -> dict[str, float]:
    """Compute correlation length xi from both 1/e crossing and integrated C(r) of spatial field.

    Also computes the connected (frame-mean-subtracted) correlation length xi_conn, which
    measures spatial domain size even when a global mode is present!
    """
    side = field.shape[1]
    r_bins, c_r = spatial_autocorrelation(field, max_frames=max_frames)

    def _extract_xi(r_arr: np.ndarray, c_arr: np.ndarray) -> tuple[float, float, float]:
        target = math.exp(-1.0)
        below = np.flatnonzero(c_arr <= target)
        if len(below) > 0 and below[0] > 0:
            j = int(below[0])
            c0, c1 = c_arr[j - 1], c_arr[j]
            frac = (c0 - target) / max(1e-15, c0 - c1)
            xi_1e = float(r_arr[j - 1] + frac * (r_arr[j] - r_arr[j - 1]))
        else:
            xi_1e = float(r_arr[-1])
        zero_idx = np.flatnonzero(c_arr <= 0.0)
        stop = int(zero_idx[0]) if len(zero_idx) > 0 else len(c_arr)
        xi_int = float(_TRAPEZOID(np.maximum(0.0, c_arr[:stop]), r_arr[:stop]))
        c_half = float(c_arr[-1])
        return xi_1e, xi_int, c_half

    import math
    xi_1e, xi_int, c_half = _extract_xi(r_bins, c_r)

    # Connected spatial correlation (subtract instantaneous spatial mean each frame)
    step = max(1, len(field) // max_frames)
    sub = field[::step].astype(np.float64)
    fluct_conn = sub - sub.mean(axis=(-2, -1), keepdims=True)
    var_conn = float(np.mean(fluct_conn * fluct_conn))
    if var_conn > 1e-18:
        fft2 = np.fft.rfft2(fluct_conn, axes=(-2, -1))
        power = (fft2 * np.conj(fft2)).real.mean(axis=0)
        corr2d = np.fft.irfft2(power, s=(side, side)) / (side * side * var_conn)
        dy = np.minimum(np.arange(side), side - np.arange(side))[:, None]
        dx = np.minimum(np.arange(side), side - np.arange(side))[None, :]
        dist = np.rint(np.hypot(dy, dx)).astype(np.int32)
        c_conn = np.array([corr2d[dist == r].mean() for r in range(side // 2 + 1)], dtype=np.float64)
        c_conn /= max(1e-15, c_conn[0])
        xi_conn_1e, xi_conn_int, _ = _extract_xi(r_bins, c_conn)
    else:
        xi_conn_1e, xi_conn_int = 0.0, 0.0

    # Synchronization ratio sigma_global / sigma_local (1 = perfect global sync, ~ xi/L = desync)
    global_series = field.mean(axis=(-2, -1))
    sigma_global = float(global_series.std())
    sigma_local = float(np.sqrt(np.mean(np.var(field, axis=0))))
    sync_ratio = sigma_global / max(1e-15, sigma_local)

    return {
        "xi_1e": xi_1e,
        "xi_int": xi_int,
        "c_half_L": c_half,
        "xi_conn_1e": xi_conn_1e,
        "xi_conn_int": xi_conn_int,
        "sigma_global": sigma_global,
        "sigma_local": sigma_local,
        "sync_ratio": sync_ratio,
    }


def structure_factor_2d(field: np.ndarray, max_frames: int = 600) -> dict[str, float | int]:
    """Compute time-averaged 2D spatial structure factor S(k_x, k_y) for non-zero wavevectors."""
    side = field.shape[1]
    step = max(1, len(field) // max_frames)
    sub = field[::step].astype(np.float64)
    fluct = sub - sub.mean(axis=(-2, -1), keepdims=True)
    fft2 = np.fft.fft2(fluct, axes=(-2, -1))
    s_k = (fft2 * np.conj(fft2)).real.mean(axis=0) / (side * side)
    s_k[0, 0] = 0.0
    total = float(s_k.sum())
    if total <= 1e-18:
        return {"k_peak_x": 0, "k_peak_y": 0, "k_peak_mag": 0.0, "k_peak_share": 0.0, "wavelength_sites": float("nan")}
    flat_idx = int(np.argmax(s_k))
    ky, kx = divmod(flat_idx, side)
    kx_signed = kx if kx <= side // 2 else kx - side
    ky_signed = ky if ky <= side // 2 else ky - side
    k_mag = float(np.hypot(kx_signed, ky_signed))
    # Combine conjugate peak (kx, ky) and (-kx, -ky)
    peak_val = float(s_k[ky, kx])
    sym_y, sym_x = (-ky) % side, (-kx) % side
    if (sym_y, sym_x) != (ky, kx):
        peak_val += float(s_k[sym_y, sym_x])
    wavelength = float(side / k_mag) if k_mag > 0 else float("nan")
    return {
        "k_peak_x": int(kx_signed),
        "k_peak_y": int(ky_signed),
        "k_peak_mag": k_mag,
        "k_peak_share": float(peak_val / total),
        "wavelength_sites": wavelength,
    }


def estimate_wave_speed(
    field: np.ndarray,
    period_rounds: float,
    block: int = BLOCK,
) -> dict[str, float]:
    """Estimate wavefront propagation speed v (sites / round) from narrow-band phase gradient |grad phi|."""
    analytic, _ = narrow_band(field, period_rounds, block=block)
    omega = 2.0 * np.pi / period_rounds  # rad / round
    grad_mags = []
    for idx in range(0, len(analytic), 64):
        phase, _, _, _, reliable = phase_metrics(analytic[idx : idx + 64])
        dx = angle_difference(np.roll(phase, -1, axis=-1), phase)
        dy = angle_difference(np.roll(phase, -1, axis=-2), phase)
        gmag = np.hypot(dx, dy)
        valid = reliable & np.roll(reliable, -1, axis=-1) & np.roll(reliable, -1, axis=-2)
        if valid.any():
            grad_mags.append(gmag[valid])
    if not grad_mags:
        return {"phase_grad_median": float("nan"), "wave_speed_sites_per_round": float("nan")}
    all_g = np.concatenate(grad_mags)
    g_med = float(np.median(all_g))
    # Avoid dividing by near-zero gradient in globally synchronized flat phase
    speed = float(omega / g_med) if g_med > 1e-4 else float("inf")
    return {
        "phase_grad_median": g_med,
        "wave_speed_sites_per_round": speed,
    }


def local_oscillation_period(field: np.ndarray, block: int = BLOCK, stride: int | None = None) -> tuple[float, float]:
    """Estimate intrinsic single-site oscillation period T_local across a grid of sampled sites."""
    if stride is None:
        stride = max(1, field.shape[1] // 12)
    sub = field[:, ::stride, ::stride].reshape(len(field), -1)
    periods = []
    concs = []
    for col in range(sub.shape[1]):
        p, c = spectral_period(sub[:, col], block=block)
        if np.isfinite(p) and c >= 0.10:
            periods.append(p)
            concs.append(c)
    if not periods:
        return float("nan"), 0.0
    return float(np.median(periods)), float(np.median(concs))


def classify_spatial_attractor(
    field: np.ndarray,
    global_fc: np.ndarray,
    block: int = BLOCK,
) -> dict[str, float | int | str]:
    """Comprehensive spatial attractor classifier distinguishing:
    - global_sync: globally synchronized relaxation oscillations (R >= 0.75, T_local/T_global ~ 1)
    - planar_wave: torus-wrapping traveling wave train (non-zero torus winding, low point vortices)
    - spiral_wave: persistent topological spiral/vortex pair(s) (qualified_windings >= 1 persistently)
    - antiphase_domains: m-domain phase-locked clusters (low R, no persistent vortices/torus winding,
      high local spectral concentration, T_local/T_global ~ m >= 1.5 or multimodal phase histogram)
    - desync_turbulence: spatially desynchronized wave turbulence / irregular spatiotemporal state
    """
    t_local, local_conc = local_oscillation_period(field, block=block)
    t_global, global_conc = spectral_period(global_fc, block=block)
    period_ratio = (
        float(t_local / t_global)
        if np.isfinite(t_local) and np.isfinite(t_global) and t_global > 0
        else float("nan")
    )

    corr_info = correlation_length(field)
    sf_info = structure_factor_2d(field)

    # Use local intrinsic period for narrow-band Hilbert phase tracking!
    target_period = t_local if np.isfinite(t_local) and t_local >= 6 * block else t_global
    if np.isfinite(target_period) and len(field) * block >= 3.2 * target_period:
        tr = time_resolved_phase(field, target_period, block=block)
        ws = estimate_wave_speed(field, target_period, block=block)
        # Also evaluate phase-cluster multipole moments |<exp(i m phi)>| for m=1,2,3,4
        analytic, _ = narrow_band(field, target_period, block=block)
        phase_mid = np.angle(analytic[len(analytic) // 2])
        r_m = [float(np.abs(np.mean(np.exp(1j * m * phase_mid)))) for m in (1, 2, 3, 4)]
        # Also evaluate cycle-averaged phase map over one local period at the center
        cyc_len = max(8, int(round(target_period / block)))
        mid = len(field) // 2
        lo = max(0, mid - cyc_len // 2)
        hi = min(len(field), lo + cyc_len)
        cyc_metrics = measure_cycle(field[lo:hi])
    else:
        tr = {
            "frames": 0,
            "coherence_mean": float("nan"),
            "coherence_median": float("nan"),
            "coherence_p05": float("nan"),
            "coherence_p95": float("nan"),
            "qualified_windings_mean": float("nan"),
            "qualified_windings_median": float("nan"),
            "qualified_windings_max": 0,
            "defect_density_per_10k": float("nan"),
            "frames_with_winding_frac": float("nan"),
            "raw_windings_mean": float("nan"),
            "torus_winding_nonzero_frac": float("nan"),
            "torus_winding_median": float("nan"),
        }
        ws = {"phase_grad_median": float("nan"), "wave_speed_sites_per_round": float("nan")}
        r_m = [float("nan")] * 4
        cyc_metrics = {
            "coherence": float("nan"),
            "phase_span_deg": float("nan"),
            "torus_wx_int": 0,
            "torus_wy_int": 0,
            "qualified_windings": 0,
        }

    r_med = tr["coherence_median"]
    torus_frac = tr["torus_winding_nonzero_frac"]
    vortex_frac = tr["frames_with_winding_frac"]
    vortex_med = tr["qualified_windings_median"]
    fc_span = float(np.quantile(global_fc, 0.95) - np.quantile(global_fc, 0.05))

    if np.isfinite(r_med) and r_med >= 0.75 and fc_span >= 0.25:
        label = "global_sync"
    elif np.isfinite(torus_frac) and torus_frac >= 0.50 and (not np.isfinite(vortex_med) or vortex_med < 1.0):
        label = "planar_wave"
    elif np.isfinite(vortex_frac) and vortex_frac >= 0.50 and np.isfinite(vortex_med) and vortex_med >= 1.5:
        if fc_span >= 0.06 and np.isfinite(period_ratio) and period_ratio >= 1.6:
            label = "spiral_subharmonic"
        else:
            label = "spiral_or_defect_wave"
    elif (
        fc_span >= 0.06
        and np.isfinite(period_ratio)
        and period_ratio >= 1.6
        and (max(r_m[1], r_m[2]) >= 0.35 or sf_info["k_peak_share"] >= 0.15)
    ):
        label = "antiphase_domains"
    elif fc_span < 0.06:
        label = "desync_turbulence"
    else:
        label = "mixed_multidomain"

    return {
        "attractor_class": label,
        "t_local_rounds": t_local,
        "local_spectral_conc": local_conc,
        "t_global_rounds": t_global,
        "global_spectral_conc": global_conc,
        "period_ratio_local_over_global": period_ratio,
        "fc_span_window": fc_span,
        "R1_mid": r_m[0],
        "R2_mid": r_m[1],
        "R3_mid": r_m[2],
        "R4_mid": r_m[3],
        "cycle_coherence": cyc_metrics["coherence"],
        "cycle_phase_span_deg": cyc_metrics["phase_span_deg"],
        "cycle_torus_wx": cyc_metrics["torus_wx_int"],
        "cycle_torus_wy": cyc_metrics["torus_wy_int"],
        "cycle_qualified_windings": cyc_metrics["qualified_windings"],
        **tr,
        **ws,
        **corr_info,
        **sf_info,
    }
