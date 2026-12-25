"""Run the current PGG notebook with the requested parameters and snapshot rounds."""

import json
from pathlib import Path
import tempfile
import time

import nbformat
import numba
import numpy as np


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "plot_spatial_snapshots.ipynb"
PARAMETERS = {
    "N": 10_000, "L": 100, "Max_t": 1_500_000, "T_steady": 20_000,
    "epsilon": 0.01, "alpha": 0.1, "theta": 1.0, "delta": 0.1,
    "D": 0.0, "r_min": 4.0, "r_max": 8.0, "c_cost": 1.0,
    "seed": 2026, "gamma": 0.9, "fc0": 0.5,
}
REQUESTED_ROUNDS = np.array([100_000, 110_000, 1_200_000, 1_300_000, 1_500_000], dtype=np.int64)
PHASE_INTERVAL = 250
CHUNK = 50_000
THREADS = 12


def run():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    model_code = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
    model = {}
    exec(compile(model_code, str(NOTEBOOK), "exec"), model)
    p = PARAMETERS
    n, end, seed = p["N"], p["Max_t"], p["seed"]

    numba.set_num_threads(min(THREADS, numba.config.NUMBA_NUM_THREADS))
    neigh = model["init_neighbor"](n, p["L"])
    np.random.seed(seed)
    model["seed_numba"](seed)
    Q, action, state, env = model["initialize_branch"](neigh, p["fc0"], seed)
    values = [p[key] for key in ("gamma", "theta", "delta", "D", "epsilon", "alpha", "r_min", "r_max", "c_cost")]
    advance = model["advance_at_gamma"]

    # Additional candidate maps are retained temporarily to locate high/low phases of this trajectory.
    captured_rounds = np.union1d(np.arange(PHASE_INTERVAL, end + 1, PHASE_INTERVAL), REQUESTED_ROUNDS)
    captured_action = np.empty((captured_rounds.size, n), dtype=np.uint8)
    captured_env = np.empty((captured_rounds.size, n), dtype=np.float64)
    traces = np.empty((4, end), dtype=np.float64)
    started = time.perf_counter()
    print(f"Running {end:,} rounds on {p['L']} × {p['L']} sites with {numba.get_num_threads()} threads.", flush=True)
    for start in range(0, end, CHUNK):
        stop = min(start + CHUNK, end)
        lo, hi = np.searchsorted(captured_rounds, [start, stop], side="right")
        target = captured_rounds[lo:hi] - start
        fc, s0, s2, nmean, amap, nmap = advance(
            Q, action, state, env, neigh, *values, stop - start, target,
        )
        traces[:, start:stop] = [fc, nmean, s0, s2]
        np.testing.assert_allclose(amap.mean(axis=1), fc[target - 1], atol=1e-13, rtol=0)
        np.testing.assert_allclose(nmap.mean(axis=1), nmean[target - 1], atol=1e-12, rtol=0)
        captured_action[lo:hi] = amap
        captured_env[lo:hi] = nmap
        if stop % 100_000 == 0 or stop == end:
            mean_c, mean_n = traces[:2, stop - p["T_steady"]:stop].mean(axis=1)
            print(f"{stop:>9,} / {end:,} | recent f_C {mean_c:.4f} | mean n {mean_n:.4f} | "
                  f"{time.perf_counter() - started:.1f} s", flush=True)

    indices = np.searchsorted(captured_rounds, REQUESTED_ROUNDS)
    np.testing.assert_array_equal(captured_rounds[indices], REQUESTED_ROUNDS)
    execution = {"threading_layer": numba.threading_layer(), "threads": numba.get_num_threads(),
                 "note": "NumPy initialization and the Numba caller were seeded; the parallel kernel uses thread-local RNGs."}
    trace_path = HERE / "trajectory.npz"
    with trace_path.with_suffix(".tmp").open("wb") as file:
        np.savez_compressed(
            file, fc=traces[0], env_time=traces[1], s0_frac=traces[2], s2_frac=traces[3],
            snapshot_times=REQUESTED_ROUNDS, action_snapshots=captured_action[indices],
            env_snapshots=captured_env[indices], init_fc=p["fc0"],
            parameters=json.dumps(p), execution=json.dumps(execution),
        )
    trace_path.with_suffix(".tmp").replace(trace_path)
    cache = Path(tempfile.mkdtemp(prefix="pgg-gamma09-maps-"))
    np.savez(cache / "candidate_maps.npz", times=captured_rounds, action=captured_action, env=captured_env)
    print(f"TRACE={trace_path}", flush=True)
    print(f"PHASE_CACHE={cache / 'candidate_maps.npz'}", flush=True)


if __name__ == "__main__":
    run()
