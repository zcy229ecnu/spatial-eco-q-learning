"""Measure patch expansion during the verified cooperation cycles."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import label


HERE = Path(__file__).resolve().parent
WAVE_DIR = HERE.parent / "spatial_wave_check"
sys.path.insert(0, str(WAVE_DIR))
from diagnose import trough_indices


THRESHOLDS = (0.70, 0.75, 0.80)
PRIMARY_THRESHOLD = 0.75
HIGH_LEVEL = 0.92
ACTIVE_RANGE = (0.10, 0.80)
REFERENCE_AREA = 0.35
PERMUTATIONS = 32
CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=np.int8)


def neighbors(field):
    return np.roll(field, 1, -1), np.roll(field, -1, -1), np.roll(field, 1, -2), np.roll(field, -1, -2)


def bordering(mask):
    return ~mask & np.logical_or.reduce(neighbors(mask))


def connected(mask):
    """Label four-connected components on the periodic square lattice."""
    components, count = label(mask, structure=CROSS)
    parent = np.arange(count + 1)

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    for a, b in zip(np.r_[components[0, :], components[:, 0]], np.r_[components[-1, :], components[:, -1]]):
        if a and b and a != b:
            parent[root(a)] = root(b)
    representatives = np.array([root(index) for index in range(count + 1)])
    labels = representatives[components]
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    sizes[0] = 0
    return labels, sizes


def transitions(fc, block):
    peaks = trough_indices(fc, block)
    for p, center in enumerate(peaks[1:-1], start=1):
        left, right = (peaks[p - 1] + center) // 2, (center + peaks[p + 1]) // 2
        before = np.flatnonzero(fc[left:center] >= HIGH_LEVEL)
        after = np.flatnonzero(fc[center:right] >= HIGH_LEVEL)
        if len(before) and len(after):
            yield center, "decline", left + before[-1], center
            yield center, "recovery", center, center + after[0]


def boundary_metrics(scores, mask, max_score, record_components):
    """Compare observed edge additions with two contemporaneous references."""
    number_added = at_edge = observed_steps = isolated_additions = merges = 0
    expected_uniform = expected_matched = 0.0
    for index, (old, new) in enumerate(zip(mask[:-1], mask[1:])):
        added = new & ~old
        if not ACTIVE_RANGE[0] <= old.mean() <= ACTIVE_RANGE[1] or not added.any():
            continue
        edge = bordering(old)
        gained = int(added.sum())
        number_added += gained
        at_edge += (added & edge).sum()
        observed_steps += 1
        expected_uniform += gained * edge.sum() / (~old).sum()

        # Within each step, compare inactive sites at the same pre-existing score.
        current_score = scores[index]
        opportunities = np.bincount(current_score[~old], minlength=max_score + 1)
        edge_opportunities = np.bincount(current_score[edge], minlength=max_score + 1)
        gain_by_score = np.bincount(current_score[added], minlength=max_score + 1)
        edge_rate = np.divide(
            edge_opportunities, opportunities, out=np.zeros(max_score + 1), where=opportunities > 0,
        )
        expected_matched += np.dot(edge_rate, gain_by_score)

        if record_components:
            old_labels, _ = connected(old)
            new_labels, new_sizes = connected(new)
            overlap = old & new
            keys = np.unique(old_labels[overlap] * len(new_sizes) + new_labels[overlap])
            sources = np.bincount(keys % len(new_sizes), minlength=len(new_sizes))
            isolated_additions += (added & (sources[new_labels] == 0)).sum()
            merges += np.count_nonzero(sources >= 2)

    if number_added == 0:
        raise ValueError("The transition contains no additions in the measured coverage range.")
    return dict(
        steps=observed_steps,
        new_sites=number_added,
        fraction_at_edge=at_edge / number_added,
        fraction_edge_uniform=expected_uniform / number_added,
        fraction_edge_matched=expected_matched / number_added,
        edge_excess=(at_edge - expected_matched) / number_added,
        fraction_in_new_components=isolated_additions / number_added if record_components else np.nan,
        merger_events=merges if record_components else np.nan,
    )


def spatial_extent(mask, time, rng):
    """Compare a pre-merge snapshot with random masks at the same coverage."""
    areas = mask.mean(axis=(1, 2))
    sample = int(np.argmin(np.abs(areas - REFERENCE_AREA)))
    image = mask[sample]
    _, sizes = connected(image)
    reference = np.array([
        connected(rng.permutation(image.ravel()).reshape(image.shape))[1].max()
        for _ in range(PERMUTATIONS)
    ])
    largest = sizes.max()
    return dict(
        snapshot_round=int(time[sample]),
        coverage=areas[sample],
        largest_cluster=int(largest),
        largest_random_median=np.median(reference),
        largest_random_p95=np.quantile(reference, 0.95),
    )


def main():
    with np.load(WAVE_DIR / "late_fields.npz", allow_pickle=False) as data:
        side, block = int(data["side"]), int(data["block"])
        times, fc = data["time"], data["cooperation"]
        choices, seeds, settings = data["cooperation_counts"], data["seed"], data["alpha"]
    rng = np.random.default_rng(2031)
    rows = []
    for alpha, seed, total, counts in zip(settings, seeds, fc, choices):
        score = counts.reshape(-1, side, side).astype(np.int16)
        local = score + sum(neighbors(score))
        phases = list(transitions(total, block))
        for name, field, scale in (("site", score, block), ("five_site_group", local, 5 * block)):
            for threshold in THRESHOLDS:
                highest = field >= int(np.ceil(threshold * scale - 1e-8))
                for trough, stage, start, end in phases:
                    interval = highest[start:end + 1]
                    mask = ~interval if stage == "decline" else interval
                    measured = name == "site" and threshold == PRIMARY_THRESHOLD
                    rows.append(dict(
                        alpha=alpha, gamma=0.996, seed=int(seed), resolution=name, threshold=threshold, stage=stage,
                        trough_round=int(times[trough]), start_round=int(times[start]), end_round=int(times[end]),
                        **boundary_metrics(field[start:end + 1], mask, scale, measured),
                        **(spatial_extent(mask, times[start:end + 1], rng) if measured else {}),
                    ))
        print(f"Verified cluster statistics for alpha={alpha:g}, seed {seed}.", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(HERE / "cluster_growth_cycles.csv", index=False, encoding="utf-8-sig")
    subset = table[(table["resolution"] == "site") & (table["threshold"] == PRIMARY_THRESHOLD)]
    metrics = subset.groupby(["alpha", "stage"]).agg(
        cycles=("trough_round", "size"),
        edge=("fraction_at_edge", "median"),
        uniform=("fraction_edge_uniform", "median"),
        matched=("fraction_edge_matched", "median"),
        excess=("edge_excess", "median"),
        new_islands=("fraction_in_new_components", "median"),
        merges=("merger_events", "median"),
        coverage=("coverage", "median"),
        largest=("largest_cluster", "median"),
        random_largest=("largest_random_median", "median"),
    )
    print(metrics.round(4).to_string(), flush=True)
    print(subset.groupby(["alpha", "stage", "seed"])["edge_excess"].median().round(4).to_string(), flush=True)


if __name__ == "__main__":
    main()
