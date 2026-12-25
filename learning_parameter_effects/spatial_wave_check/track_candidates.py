"""Track candidate phase singularities across consecutive spatial fields."""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from diagnose import HERE, local_field, narrow_band, phase_metrics, trough_indices, winding


TRACK_STEP = 2.5


def cores_in_frames(signal):
    for start in range(0, len(signal), 96):
        phase, _, _, good_cells, _ = phase_metrics(signal[start:start + 96])
        charges = winding(phase) * good_cells
        for frame in charges:
            coords = np.argwhere(frame)
            yield coords, frame[tuple(coords.T)]


def tracks(signal, side):
    """Associate same-sign cores on the torus with consecutive time samples."""
    paths = []
    previous = np.empty((0, 2), dtype=np.int64)
    previous_signs = np.empty(0, dtype=np.int8)
    previous_ids = np.empty(0, dtype=np.int64)
    for frame, (coords, signs) in enumerate(cores_in_frames(signal)):
        ids = np.full(len(coords), -1, dtype=np.int64)
        if len(previous) and len(coords):
            displacement = np.abs(previous[:, None, :] - coords[None, :, :])
            displacement = np.minimum(displacement, side - displacement)
            distances = np.linalg.norm(displacement, axis=-1)
            adjacent = (distances <= TRACK_STEP) & (previous_signs[:, None] == signs[None, :])
            old, new = linear_sum_assignment(np.where(adjacent, distances, 1e6))
            valid = adjacent[old, new]
            ids[new[valid]] = previous_ids[old[valid]]
        for pos, entry in enumerate(coords):
            if ids[pos] == -1:
                ids[pos] = len(paths)
                paths.append([])
            paths[ids[pos]].append((frame, *entry, signs[pos]))
        previous, previous_signs, previous_ids = coords, signs, ids
    return paths


def main():
    summaries = pd.read_csv(HERE / "time_resolved_phase_metrics.csv")
    candidates = summaries[summaries["maps_with_qualified_winding"] > 0]
    results, positions = [], []
    for window, candidates_in_window in candidates.groupby("window"):
        with np.load(HERE / f"{window}_fields.npz", allow_pickle=False) as data:
            alphas, seeds = data["alpha"], data["seed"]
            times, side, block = data["time"], int(data["side"]), int(data["block"])
            total_fc = data["cooperation"]
            fields = {
                "cooperation": ("cooperation_counts", block), "environment": ("environment", 1),
            }
            for name, group in candidates_in_window.groupby("field"):
                key, scale = fields[name]
                raw_field = data[key]
                for row in group.itertuples():
                    run, = np.flatnonzero((alphas == row.alpha) & (seeds == row.seed))
                    peaks = trough_indices(total_fc[run], block)
                    for sigma in (1.0, 2.0):
                        field = local_field(raw_field[run], side, scale, sigma)
                        analytic, offset, period = narrow_band(field, peaks, block)
                        paths = tracks(analytic, side)
                        largest = max(paths, key=len, default=[])
                        label = dict(window=window, field=name, alpha=row.alpha, seed=row.seed, sigma=sigma)
                        results.append(dict(
                            **label, period=period, candidates=len(paths), longest_frames=len(largest),
                            longest_rounds=len(largest) * block, longest_cycle_fraction=len(largest) * block / period,
                            from_round=int(times[offset + largest[0][0]]) if largest else np.nan,
                            to_round=int(times[offset + largest[-1][0]]) if largest else np.nan,
                        ))
                        if largest:
                            for i, y, x, sign in largest:
                                positions.append(dict(
                                    **label, round=int(times[offset + i]), y=y, x=x, winding=int(sign),
                                ))
                    print(window, name, row.alpha, row.seed, flush=True)
    table = pd.DataFrame(results)
    table.to_csv(HERE / "candidate_lifetimes.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(positions).to_csv(HERE / "longest_candidate_paths.csv", index=False, encoding="utf-8-sig")
    print(table.round(4).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
