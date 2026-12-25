"""Matched interventions for the late cooperation drops in the archived PGG run."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time

import nbformat
import numpy as np
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
NOTEBOOK = HERE.parent / "plot_spatial_snapshots.ipynb"
CASES = ("full", "fixed_environment", "fixed_q", "fixed_neighbor_contributions")
DURATION = 180_000
BURN = 100_000
BRANCH_SEED = 2027
BLOCK = 250
EMPTY_TIMES = np.empty(0, dtype=np.int64)


def read_model(cut_neighbors=False, record_q=False):
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    source = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
    assert source.count("USE_PARALLEL = True") == 1
    source = source.replace("USE_PARALLEL = True", "USE_PARALLEL = False", 1)
    if cut_neighbors:
        line = "            reward[i] = share_sum * 0.2 - c_cost * action[i]\n"
        assert source.count(line) == 1
        source = source.replace(
            line,
            "            reward[i] = r_max * c_cost * (4.0 * (1.0 - epsilon / 2.0) + action[i]) * 0.2 - c_cost * action[i]\n",
            1,
        )
    if record_q:
        marker = "    for t in range(Max_t):\n"
        assert source.count(marker) == 1
        source = source.replace(
            marker,
            "    q_before = np.empty((snapshot_count, N, 2), dtype=np.float64)\n"
            "    reward_at = np.empty((snapshot_count, N), dtype=np.float64)\n\n"
            "    for t in range(Max_t):\n"
            "        if snapshot_idx < snapshot_count and t + 1 == snapshot_times[snapshot_idx]:\n"
            "            for i in range(N):\n"
            "                q_before[snapshot_idx, i, 0] = Q[i, state[i], 0]\n"
            "                q_before[snapshot_idx, i, 1] = Q[i, state[i], 1]\n",
            1,
        )
        marker = "            action_snapshots[snapshot_idx, :] = action\n"
        assert source.count(marker) == 1
        source = source.replace(marker, marker + "            reward_at[snapshot_idx, :] = reward\n", 1)
        marker = "    return fc, s0_frac, s2_frac, env_time, action_snapshots, env_snapshots"
        assert source.count(marker) == 1
        source = source.replace(marker, marker + ", q_before, reward_at", 1)
    model = {}
    exec(compile(source, str(NOTEBOOK), "exec"), model)
    return model


def settings(parameters, name):
    values = dict(parameters)
    if name in ("fixed_environment", "fixed_neighbor_contributions"):
        values["delta"] = 0.0
    if name == "fixed_q":
        values["alpha"] = 0.0
    return [values[key] for key in (
        "gamma", "theta", "delta", "D", "epsilon", "alpha", "r_min", "r_max", "c_cost")]


def warm_up(parameters):
    model = read_model()
    n, side, seed = (parameters[key] for key in ("N", "L", "seed"))
    neighbors = model["init_neighbor"](n, side)
    np.random.seed(seed)
    model["seed_numba"](seed)
    state = model["initialize_branch"](neighbors, parameters["fc0"], seed)
    for step in range(BURN, BURN + 100_001, 2_500):
        model["advance_at_gamma"](
            *state, neighbors, *settings(parameters, "full"),
            BURN if step == BURN else 2_500, EMPTY_TIMES,
        )
        q, _, s, env = state
        preference = q[np.arange(n), s, :]
        fraction = (preference[:, 1] > preference[:, 0]).mean()
        if (env == 1).all() and fraction >= .995:
            return state, neighbors, step, fraction
    raise RuntimeError("The warmup did not reach the requested healthy high-cooperation state")


def compute_branch(name, parameters, state, neighbors):
    model = read_model(cut_neighbors=name == "fixed_neighbor_contributions")
    model["seed_numba"](BRANCH_SEED)
    local = tuple(value.copy() for value in state)
    result = model["advance_at_gamma"](
        *local, neighbors, *settings(parameters, name), DURATION, EMPTY_TIMES,
    )
    if name == "fixed_q":
        np.testing.assert_array_equal(local[0], state[0])
    if name in ("fixed_environment", "fixed_neighbor_contributions"):
        np.testing.assert_array_equal(result[3], 1.0)
    return name, np.stack([result[0], result[3], result[1], result[2]])


def event_window(trace):
    raw = trace[0]
    f = raw.reshape(-1, BLOCK).mean(axis=1)
    periods, _ = find_peaks(-f, prominence=.10, distance=2_000 // BLOCK)
    candidates = periods[(periods >= 4) & (periods < len(f) - 60)]
    mid = int(candidates[0])
    before = np.flatnonzero(f[:mid] >= .99)[-1]
    after = mid + 1 + np.flatnonzero(f[mid + 1:] >= .99)[0]
    start, stop = max(0, mid * BLOCK - BLOCK), min(len(raw), (mid + 2) * BLOCK)
    trough = start + np.argmin(raw[start:stop]) + 1
    high = (before + 1) * BLOCK
    recovered = (after + 1) * BLOCK
    return np.array([high, trough, recovered], dtype=np.int64)


def replay_event(parameters, state, neighbors, trace):
    chosen = event_window(trace)
    high, trough, recovered = chosen
    rounds = np.unique(np.r_[np.arange(max(1, high - 750), recovered + 1, 25), chosen])
    model = read_model(record_q=True)
    model["seed_numba"](BRANCH_SEED)
    result = model["advance_at_gamma"](
        *(arr.copy() for arr in state), neighbors, *settings(parameters, "full"),
        int(rounds[-1]), rounds,
    )
    np.testing.assert_array_equal(result[0], trace[0, :rounds[-1]])
    np.testing.assert_allclose(result[4].mean(axis=1), trace[0, rounds - 1], rtol=0, atol=1e-13)
    q_before = result[6]
    actual_cooperation = result[4].mean(axis=1)
    greedy_defection = (q_before[:, :, 0] >= q_before[:, :, 1]).mean(axis=1)
    qgap = q_before[:, :, 1] - q_before[:, :, 0]
    positions = np.searchsorted(rounds, chosen)
    cohort = (qgap[positions[0]] > 0) & (qgap[positions[1]] <= 0)
    assert cohort.any()
    return {
        "rounds": rounds,
        "phase_rounds": chosen,
        "cohort_size": int(cohort.sum()),
        "cohort_qc": q_before[:, cohort, 1].mean(axis=1),
        "cohort_qd": q_before[:, cohort, 0].mean(axis=1),
        "cohort_reward": result[7][:, cohort].mean(axis=1),
        "greedy_defection": greedy_defection,
        "cooperation": actual_cooperation,
    }


def main():
    started = time.perf_counter()
    with np.load(HERE / "trajectory.npz", allow_pickle=False) as prior:
        parameters = json.loads(prior["parameters"].item())
    state, neighbors, warm_rounds, high_pref = warm_up(parameters)
    print(f"Fork at {warm_rounds:,} rounds with n=1 and {high_pref:.4%} greedy cooperation. "
          f"Elapsed {time.perf_counter() - started:.1f} s.", flush=True)

    traces = {}
    with ProcessPoolExecutor(max_workers=len(CASES)) as workers:
        jobs = [workers.submit(compute_branch, name, parameters, state, neighbors) for name in CASES]
        for job in as_completed(jobs):
            name, trace = job.result()
            traces[name] = trace
            f = trace[0].reshape(-1, BLOCK).mean(axis=1)
            dips, _ = find_peaks(-f, prominence=.10, distance=2_000 // BLOCK)
            print(f"{name}: f_C (250-round) {f.min():.5f} to {f.max():.5f}; "
                  f"{len(dips)} drops of at least 10 pp.", flush=True)

    q_data = replay_event(parameters, state, neighbors, traces["full"])
    np.savez_compressed(
        HERE / "mechanism_controls.npz", cases=CASES,
        traces=np.stack([traces[name] for name in CASES]),
        warm_rounds=warm_rounds, branch_seed=BRANCH_SEED, block=BLOCK, **q_data,
    )
    j = np.searchsorted(q_data["rounds"], q_data["phase_rounds"])
    for k in j:
        print("phase", warm_rounds + q_data["rounds"][k],
              "f_C", q_data["cooperation"][k], "greedy D", q_data["greedy_defection"][k],
              "Q_C", q_data["cohort_qc"][k], "Q_D", q_data["cohort_qd"][k],
              "payoff", q_data["cohort_reward"][k], flush=True)
    print(f"Recorded {q_data['cohort_size']} agents switching greedy preference at the replayed trough. "
          f"Elapsed {time.perf_counter() - started:.1f} s.", flush=True)


if __name__ == "__main__":
    main()
