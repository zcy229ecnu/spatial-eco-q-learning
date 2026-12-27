"""Shared Numba batch runners, adaptive steady-state controller, and 2D spiral diagnostics."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit, prange

ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_eco_pgg.engine import (  # noqa: E402
    BLOCK,
    COST,
    DELTA,
    DIFFUSION,
    EPSILON,
    R_MAX,
    R_MIN,
    SIDE,
    THETA,
    _advance_record_eco_fields,
    advance_eco_blocks,
    init_neighbor,
    seed_numba,
)
from spatial_eco_pgg.metrics import (  # noqa: E402
    angle_difference,
    correlation_length,
    local_field,
    local_oscillation_period,
    measure_cycle,
    measure_eco_trace,
    narrow_band,
    phase_metrics,
    spectral_period,
    structure_factor_2d,
)

BASELINE = {
    "side": SIDE,
    "alpha": 0.1,
    "gamma": 0.996,
    "epsilon": EPSILON,
    "theta": THETA,
    "delta": DELTA,
    "diffusion": DIFFUSION,
    "r_min": R_MIN,
    "r_max": R_MAX,
    "cost": COST,
    "fc0": 0.5,
    "env_init": "uniform",
    "q_init_std": 1.0,
}


def initialize_custom_state(
    n_agents: int,
    seed: int,
    fc0: float = 0.5,
    env_init: str | float = "uniform",
    q_init_std: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic single-Generator initializer supporting arbitrary fc0, env_init, and q_init_std."""
    rng = np.random.default_rng(int(seed))

    action = np.zeros(n_agents, dtype=np.int32)
    n_coop = int(round(float(fc0) * n_agents))
    n_coop = max(0, min(n_agents, n_coop))
    if n_coop > 0:
        action[rng.permutation(n_agents)[:n_coop]] = 1

    if float(q_init_std) > 0.0:
        q = rng.standard_normal((n_agents, 3, 2)) * float(q_init_std)
    else:
        q = np.zeros((n_agents, 3, 2), dtype=np.float64)

    if isinstance(env_init, str):
        key = env_init.strip().lower()
        if key == "uniform":
            env = rng.random(n_agents)
        elif key == "healthy":
            env = np.ones(n_agents, dtype=np.float64)
        elif key == "depleted":
            env = np.zeros(n_agents, dtype=np.float64)
        else:
            val = float(key)
            env = np.full(n_agents, min(1.0, max(0.0, val)), dtype=np.float64)
    else:
        val = float(env_init)
        env = np.full(n_agents, min(1.0, max(0.0, val)), dtype=np.float64)

    state = (
        (env >= (1.0 / 3.0)).astype(np.int32)
        + (env >= (2.0 / 3.0)).astype(np.int32)
    )
    return q, action, state, env


@njit(parallel=True)
def advance_eco_blocks_batch_full(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    diffusions: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    costs: np.ndarray,
    random_seeds: np.ndarray,
    rounds: int,
    block: int = BLOCK,
) -> np.ndarray:
    """Parallel in-place batch evolution with per-run cost array."""
    n_runs = len(random_seeds)
    traces = np.empty((n_runs, rounds // block, 7), dtype=np.float64)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        tr, _ = advance_eco_blocks(
            q[idx],
            actions[idx],
            states[idx],
            env[idx],
            neighbors,
            alphas[idx],
            gammas[idx],
            epsilons[idx],
            thetas[idx],
            deltas[idx],
            diffusions[idx],
            r_mins[idx],
            r_maxs[idx],
            costs[idx],
            rounds,
            block,
            False,
            False,
            rounds,
        )
        traces[idx] = tr
    return traces


@njit(parallel=True)
def record_eco_fields_batch_full(
    q: np.ndarray,
    actions: np.ndarray,
    states: np.ndarray,
    env: np.ndarray,
    neighbors: np.ndarray,
    alphas: np.ndarray,
    gammas: np.ndarray,
    epsilons: np.ndarray,
    thetas: np.ndarray,
    deltas: np.ndarray,
    diffusions: np.ndarray,
    r_mins: np.ndarray,
    r_maxs: np.ndarray,
    costs: np.ndarray,
    random_seeds: np.ndarray,
    total_rounds: int,
    record_start: int,
    block: int = BLOCK,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parallel 2D spatial cooperation + environment recording with per-run cost array."""
    n_runs = len(random_seeds)
    n_agents = len(neighbors)
    rec_blocks = (total_rounds - record_start) // block
    traces = np.empty((n_runs, total_rounds // block, 7), dtype=np.float64)
    counts = np.empty((n_runs, rec_blocks, n_agents), dtype=np.uint8)
    env_fields = np.empty((n_runs, rec_blocks, n_agents), dtype=np.float32)
    greedy_occ = np.empty((n_runs, n_agents), dtype=np.int32)
    for idx in prange(n_runs):
        seed_numba(random_seeds[idx])
        tr, occ = _advance_record_eco_fields(
            q[idx],
            actions[idx],
            states[idx],
            env[idx],
            neighbors,
            alphas[idx],
            gammas[idx],
            epsilons[idx],
            thetas[idx],
            deltas[idx],
            diffusions[idx],
            r_mins[idx],
            r_maxs[idx],
            costs[idx],
            total_rounds,
            record_start,
            block,
            False,
            False,
            counts[idx],
            env_fields[idx],
        )
        traces[idx] = tr
        greedy_occ[idx] = occ
    return traces, counts, env_fields, greedy_occ


def run_adaptive_steady_batch(
    specs: list[dict[str, Any]],
    side: int,
    stage_totals: tuple[int, ...] = (900_000, 1_800_000, 3_600_000, 5_400_000),
    block: int = BLOCK,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Run all specs and adaptively extend in-place until 3-window stationarity check passes."""
    n_runs = len(specs)
    n_agents = side * side
    neighbors = init_neighbor(n_agents, side)

    q = np.empty((n_runs, n_agents, 3, 2), dtype=np.float64)
    actions = np.empty((n_runs, n_agents), dtype=np.int32)
    states = np.empty((n_runs, n_agents), dtype=np.int32)
    env = np.empty((n_runs, n_agents), dtype=np.float64)

    alphas = np.empty(n_runs, dtype=np.float64)
    gammas = np.empty(n_runs, dtype=np.float64)
    epsilons = np.empty(n_runs, dtype=np.float64)
    thetas = np.empty(n_runs, dtype=np.float64)
    deltas = np.empty(n_runs, dtype=np.float64)
    diffusions = np.empty(n_runs, dtype=np.float64)
    r_mins = np.empty(n_runs, dtype=np.float64)
    r_maxs = np.empty(n_runs, dtype=np.float64)
    costs = np.empty(n_runs, dtype=np.float64)
    base_seeds = np.empty(n_runs, dtype=np.int64)

    for i, sp in enumerate(specs):
        qi, ai, si, ei = initialize_custom_state(
            n_agents=n_agents,
            seed=int(sp["seed"]),
            fc0=float(sp.get("fc0", BASELINE["fc0"])),
            env_init=sp.get("env_init", BASELINE["env_init"]),
            q_init_std=float(sp.get("q_init_std", BASELINE["q_init_std"])),
        )
        q[i] = qi
        actions[i] = ai
        states[i] = si
        env[i] = ei
        alphas[i] = float(sp.get("alpha", BASELINE["alpha"]))
        gammas[i] = float(sp.get("gamma", BASELINE["gamma"]))
        epsilons[i] = float(sp.get("epsilon", BASELINE["epsilon"]))
        thetas[i] = float(sp.get("theta", BASELINE["theta"]))
        deltas[i] = float(sp.get("delta", BASELINE["delta"]))
        diffusions[i] = float(sp.get("diffusion", BASELINE["diffusion"]))
        r_mins[i] = float(sp.get("r_min", BASELINE["r_min"]))
        r_maxs[i] = float(sp.get("r_max", BASELINE["r_max"]))
        costs[i] = float(sp.get("cost", BASELINE["cost"]))
        base_seeds[i] = int(sp["seed"])

    trace_chunks: list[list[np.ndarray]] = [[] for _ in range(n_runs)]
    diagnostics: list[dict[str, Any] | None] = [None] * n_runs
    stages_used = np.zeros(n_runs, dtype=np.int32)
    attained_rounds = np.zeros(n_runs, dtype=np.int64)

    pending = np.arange(n_runs, dtype=np.int64)
    prev_total = 0

    for stage_idx, target_total in enumerate(stage_totals):
        if len(pending) == 0:
            break
        delta_rounds = int(target_total - prev_total)
        if delta_rounds <= 0:
            continue
        stage_seeds = base_seeds[pending] + np.int64(1_000_003 * stage_idx)

        q_sub = np.ascontiguousarray(q[pending])
        a_sub = np.ascontiguousarray(actions[pending])
        s_sub = np.ascontiguousarray(states[pending])
        e_sub = np.ascontiguousarray(env[pending])

        sub_traces = advance_eco_blocks_batch_full(
            q_sub,
            a_sub,
            s_sub,
            e_sub,
            neighbors,
            alphas[pending],
            gammas[pending],
            epsilons[pending],
            thetas[pending],
            deltas[pending],
            diffusions[pending],
            r_mins[pending],
            r_maxs[pending],
            costs[pending],
            stage_seeds,
            delta_rounds,
            block,
        )

        # Write evolved state back so any subsequent extension continues seamlessly in-place
        q[pending] = q_sub
        actions[pending] = a_sub
        states[pending] = s_sub
        env[pending] = e_sub

        next_pending: list[int] = []
        for local_i, global_i in enumerate(pending):
            trace_chunks[global_i].append(sub_traces[local_i])
            full_tr = (
                trace_chunks[global_i][0]
                if len(trace_chunks[global_i]) == 1
                else np.concatenate(trace_chunks[global_i], axis=0)
            )
            diag = measure_eco_trace(full_tr, block=block)
            diagnostics[global_i] = diag
            stages_used[global_i] = stage_idx + 1
            attained_rounds[global_i] = target_total
            if not bool(diag["window_check"]):
                next_pending.append(int(global_i))

        if verbose:
            passed = len(pending) - len(next_pending)
            print(
                f"  [stage {stage_idx + 1}: {target_total:,} rounds] "
                f"checked={len(pending)} newly_stationary={passed} remaining={len(next_pending)}",
                flush=True,
            )
        pending = np.array(next_pending, dtype=np.int64)
        prev_total = target_total

    rows: list[dict[str, Any]] = []
    for i, sp in enumerate(specs):
        diag = diagnostics[i]
        assert diag is not None
        row = {
            **sp,
            "side": side,
            "stages_used": int(stages_used[i]),
            "attained_rounds": int(attained_rounds[i]),
            **diag,
        }
        rows.append(row)
    return rows


def _classify_spatial_attractor_single_pass(
    field: np.ndarray,
    global_fc: np.ndarray,
    block: int = BLOCK,
) -> tuple[dict[str, Any], np.ndarray | None, int]:
    """Single-pass spatial attractor classifier (computes narrow_band once instead of 3x).

    Mathematically matches spatial_eco_pgg.metrics.classify_spatial_attractor while avoiding
    redundant Butterworth+Hilbert passes and subsampling wave-speed frames uniformly.
    Returns (diagnostics_dict, analytic_signal_or_None, guard_frames).
    """
    side = field.shape[1]
    t_local, local_conc = local_oscillation_period(field, block=block)
    t_global, global_conc = spectral_period(global_fc, block=block)
    period_ratio = (
        float(t_local / t_global)
        if np.isfinite(t_local) and np.isfinite(t_global) and t_global > 0
        else float("nan")
    )

    corr_info = correlation_length(field, max_frames=250)
    sf_info = structure_factor_2d(field, max_frames=250)

    target_period = t_local if np.isfinite(t_local) and t_local >= 6 * block else t_global
    analytic: np.ndarray | None = None
    guard = 0

    if np.isfinite(target_period) and len(field) * block >= 3.2 * target_period:
        analytic, guard = narrow_band(field, target_period, block=block)
        frame_stride = max(1, len(analytic) // 200)
        sub_a = analytic[::frame_stride]

        r_list = []
        core_list = []
        raw_list = []
        wx_list = []
        wy_list = []
        grad_mags = []
        omega = 2.0 * math.pi / target_period

        for idx in range(0, len(sub_a), 64):
            chunk = sub_a[idx : idx + 64]
            phase, _, charged, good_cells, reliable = phase_metrics(chunk)
            cores = (charged & good_cells).sum(axis=(-2, -1))
            raw = charged.sum(axis=(-2, -1))
            denom = np.maximum(1, reliable.sum(axis=(-2, -1)))
            r_vals = np.abs(np.sum(np.exp(1j * phase) * reliable, axis=(-2, -1)) / denom)
            r_list.append(r_vals)
            core_list.append(cores)
            raw_list.append(raw)

            dx = angle_difference(np.roll(phase, -1, axis=-1), phase)
            dy = angle_difference(np.roll(phase, -1, axis=-2), phase)
            wx_i = np.rint(np.median(dx.sum(axis=-1) / (2.0 * math.pi), axis=-1)).astype(np.int64)
            wy_i = np.rint(np.median(dy.sum(axis=-2) / (2.0 * math.pi), axis=-1)).astype(np.int64)
            wx_list.append(np.abs(wx_i))
            wy_list.append(np.abs(wy_i))

            valid = reliable & np.roll(reliable, -1, axis=-1) & np.roll(reliable, -1, axis=-2)
            if valid.any():
                grad_mags.append(np.hypot(dx, dy)[valid])

        r_arr = np.concatenate(r_list)
        cores_arr = np.concatenate(core_list)
        raw_arr = np.concatenate(raw_list)
        w_torus = np.maximum(np.concatenate(wx_list), np.concatenate(wy_list))

        tr = {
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
        if grad_mags:
            g_med = float(np.median(np.concatenate(grad_mags)))
            speed = float(omega / g_med) if g_med > 1e-4 else float("inf")
        else:
            g_med = float("nan")
            speed = float("nan")
        ws = {"phase_grad_median": g_med, "wave_speed_sites_per_round": speed}

        phase_mid = np.angle(analytic[len(analytic) // 2])
        r_m = [float(np.abs(np.mean(np.exp(1j * m * phase_mid)))) for m in (1, 2, 3, 4)]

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

    diag = {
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
    return diag, analytic, guard


def analyze_spatial_run(
    trace_full: np.ndarray,
    counts_rec: np.ndarray,
    env_rec: np.ndarray,
    greedy_occ: np.ndarray,
    side: int,
    total_rounds: int,
    record_start: int,
    block: int = BLOCK,
    capture_snapshot: bool = False,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    """Compute macroscopic eco-trace metrics + 2D spiral-wave / phase / vortex / correlation metrics."""
    rec_rounds = total_rounds - record_start
    eco_diag = measure_eco_trace(trace_full, greedy_occ=greedy_occ, tail_rounds=rec_rounds, block=block)

    coop_field = local_field(counts_rec, side=side, scale=float(block), sigma=1.0)
    env_field = local_field(env_rec, side=side, scale=1.0, sigma=1.0)

    rec_start_block = record_start // block
    global_fc_rec = trace_full[rec_start_block:, 0]
    sp_diag, analytic, guard = _classify_spatial_attractor_single_pass(coop_field, global_fc_rec, block=block)

    env_corr = correlation_length(env_field, max_frames=200)

    g_med = float(sp_diag["phase_grad_median"])
    wavelength_phase = (
        float(2.0 * math.pi / g_med) if np.isfinite(g_med) and g_med > 1e-3 else float("nan")
    )

    sigma_local = float(sp_diag["sigma_local"])
    eco_collapsed = bool(eco_diag["eco_collapsed"])
    local_osc_active = bool(sigma_local >= 0.05 and not eco_collapsed)

    if eco_collapsed:
        wave_state = "eco_collapse"
    elif not local_osc_active:
        wave_state = "steady_fixed_point"
    else:
        wave_state = str(sp_diag["attractor_class"])

    v_frac = float(sp_diag["frames_with_winding_frac"])
    v_med = float(sp_diag["qualified_windings_median"])
    is_spiral_wave = bool(
        wave_state in ("spiral_or_defect_wave", "spiral_subharmonic")
        or (local_osc_active and np.isfinite(v_frac) and v_frac >= 0.50 and np.isfinite(v_med) and v_med >= 1.0)
    )
    is_global_sync = bool(wave_state == "global_sync")
    is_planar_wave = bool(wave_state == "planar_wave")

    out = {
        **eco_diag,
        **sp_diag,
        "env_xi_1e": float(env_corr["xi_1e"]),
        "env_xi_conn_1e": float(env_corr["xi_conn_1e"]),
        "env_sigma_local": float(env_corr["sigma_local"]),
        "env_sync_ratio": float(env_corr["sync_ratio"]),
        "wavelength_phase_sites": wavelength_phase,
        "local_osc_active": local_osc_active,
        "wave_state": wave_state,
        "is_spiral_wave": is_spiral_wave,
        "is_global_sync": is_global_sync,
        "is_planar_wave": is_planar_wave,
    }

    snapshot: dict[str, np.ndarray] | None = None
    if capture_snapshot:
        n_frames = len(coop_field)
        lo = n_frames // 4
        hi = max(lo + 1, (3 * n_frames) // 4)
        snap_idx = lo + int(np.argmin(global_fc_rec[lo:hi]))
        coop_snap = coop_field[snap_idx].astype(np.float32)
        env_snap = env_field[snap_idx].astype(np.float32)

        phase_snap = np.full((side, side), np.nan, dtype=np.float32)
        vortex_snap = np.zeros((side, side), dtype=np.int8)
        if local_osc_active and analytic is not None and len(analytic) > 0:
            a_idx = min(max(0, snap_idx - guard), len(analytic) - 1)
            ph, _, charged, good_cells, _ = phase_metrics(analytic[a_idx : a_idx + 1])
            phase_snap = ph[0].astype(np.float32)
            vortex_snap = (charged[0] & good_cells[0]).astype(np.int8)
        snapshot = {
            "coop": coop_snap,
            "env": env_snap,
            "phase": phase_snap,
            "vortex": vortex_snap,
            "fc_trace": trace_full[-min(len(trace_full), 3000) :, 0].astype(np.float32),
            "env_trace": trace_full[-min(len(trace_full), 3000) :, 1].astype(np.float32),
        }
    return out, snapshot
