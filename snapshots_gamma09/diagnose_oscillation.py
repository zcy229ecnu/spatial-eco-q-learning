"""Matched interventions for the late cooperation drops in the archived PGG run."""

from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import numpy as np
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
SRC_DIR = HERE.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from spatial_eco_pgg.legacy_compat import (  # noqa: E402
    advance_at_gamma,
    advance_at_gamma_intervention,
    init_neighbor,
    initialize_branch_legacy,
    seed_numba,
)

CASES = ("full", "fixed_environment", "fixed_q", "fixed_neighbor_contributions")
DURATION = 180_000
BURN = 100_000
BRANCH_SEED = 2027
BLOCK = 250
EMPTY_TIMES = np.empty(0, dtype=np.int64)


def settings(parameters, name):
    values = dict(parameters)
    if name in ("fixed_environment", "fixed_neighbor_contributions"):
        values["delta"] = 0.0
    if name == "fixed_q":
        values["alpha"] = 0.0
    return [values[key] for key in (
        "gamma", "theta", "delta", "D", "epsilon", "alpha", "r_min", "r_max", "c_cost")]


def warm_up(parameters):
    n, side, seed = (parameters[key] for key in ("N", "L", "seed"))
    neighbors = init_neighbor(n, side)
    np.random.seed(seed)
    seed_numba(seed)
    state = initialize_branch_legacy(neighbors, parameters["fc0"], seed)
    for step in range(BURN, BURN + 100_001, 2_500):
        advance_at_gamma(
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
    seed_numba(BRANCH_SEED)
    local = tuple(value.copy() for value in state)
    result = advance_at_gamma_intervention(
        *local, neighbors, *settings(parameters, name), DURATION, EMPTY_TIMES,
        name == "fixed_neighbor_contributions",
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
    seed_numba(BRANCH_SEED)
    result = advance_at_gamma_intervention(
        *(arr.copy() for arr in state), neighbors, *settings(parameters, "full"),
        int(rounds[-1]), rounds, False,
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
