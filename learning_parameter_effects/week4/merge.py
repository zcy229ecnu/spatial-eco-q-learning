"""Join audited shards, then estimate paired effects with one vote per seed."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from measure import (BLOCK, CUTS, HORIZON, JOBS, MAIN, RADIUS, ROUNDS, TILE, analyze, require,
                     survival)
from simulate import HERE, SEEDS

RESULTS = HERE / "results"
KEY = ["side", "theta", "alpha", "gamma"]
SEED = 20261227
DRAWS = 10_000
MEASURES = ["cooperation_mean", "cooperation_span", "local_span", "synchrony",
            "coherence", "cross", "low", "gap", "low_time", "rate", "km_median",
            "rmst2000", "adjacent_next", "distant_next", "near_excess", "adjacent_same"]


def read(path):
    return pd.read_csv(path, float_precision="round_trip")


def read_parts(parts):
    runs, sensitivity, profiles, strips = [], [], [], []
    for part in parts:
        for file in sorted(part.glob("[0-9][0-9][0-9]/summary.csv")):
            folder = file.parent
            job = int(folder.name)
            row = read(file)
            require(len(row) == 1 and row.job.item() == job, str(file))
            cuts = read(folder/"thresholds.csv")
            require(cuts.job.eq(job).all() and list(zip(cuts.onset, cuts.recovery)) == CUTS, str(folder))
            base = cuts[(cuts.onset == MAIN[0]) & (cuts.recovery == MAIN[1])].iloc[0]
            with np.load(folder/"events.npz") as e:
                onset, duration, ok, tile = (e[k] for k in
                    ("onset_block", "observed_blocks", "recovered", "tile"))
            stop = ROUNDS // BLOCK
            start = analyze.late_start(ROUNDS) // BLOCK
            count = (row.side.item() // TILE)**2
            require(len(onset) == base.events and len(onset) - ok.sum() == base.censored,
                    "Event counts disagree")
            require(((onset >= start) & (onset + duration < stop) & (tile >= 0) & (tile < count)).all()
                    and (onset[ok == 0] + duration[ok == 0] == stop-1).all()
                    and (duration[ok == 1] >= 1).all(), "Invalid incident or censor time")
            np.testing.assert_allclose(survival(duration*BLOCK, ok), [base.km_median, base.rmst2000],
                                       equal_nan=True)
            keep = (onset >= start+RADIUS) & (onset < stop-RADIUS)
            require(keep.sum() == row.aligned.item(), "Different alignment cohorts")
            if keep.any():
                profile = read(folder/"profiles.csv")
                require(profile.job.eq(job).all(), "Mislabeled profile")
                np.testing.assert_array_equal(profile.lag, np.arange(-RADIUS, RADIUS+1)*BLOCK)
                # Count new spells outside the central tile and its four periodic neighbors.
                incidents = np.zeros((stop, count), dtype=np.int8)
                incidents[onset, tile] = 1
                total = incidents.sum(axis=1)
                t, i = onset[keep], tile[keep]
                distant = []
                for lag, adjacent in zip(profile.lag // BLOCK, profile.adjacent_onsets):
                    rest = (total[t+lag] - incidents[t+lag, i]).mean() - 4*adjacent
                    distant.append(max(0., rest/(count-5)))
                profile["distant_onsets"] = distant
                after = profile[profile.lag.between(50, 250)]
                row["distant_next"] = after.distant_onsets.sum()
                row["near_excess"] = row.adjacent_next - row.distant_next
                profiles.append(profile)
            if (folder/"transect.npz").exists():
                with np.load(folder/"transect.npz") as strip:
                    for i, values in enumerate(strip["fields"].transpose(1, 0, 2)):
                        strips.append(pd.DataFrame(values, columns=["cooperation", "cross", "low",
                                                                    "gap", "switch"]).assign(
                            end_round=strip["end_round"], tile=50+i, job=job))
            runs.append(row)
            sensitivity.append(cuts)
    return tuple(pd.concat(x, ignore_index=True).sort_values("job", kind="stable")
                 for x in (runs, sensitivity, profiles, strips))


def check(runs, cuts, profiles, strips):
    require(runs.job.tolist() == list(range(len(JOBS))), "Missing or duplicate runs")
    for r in runs.itertuples():
        require(JOBS[r.job] == (r.side, r.seed, r.theta, (r.alpha, r.gamma), r.S)
                and r.stream == r.seed + 50000 and r.rounds == ROUNDS
                and r.late_start == analyze.late_start(ROUNDS), "Incorrect run metadata")
    require(set(cuts.job) == set(runs.job) and cuts.set_index(["job", "onset", "recovery"]).index.is_unique and
            cuts.groupby("job").size().eq(len(CUTS)).all() and len(cuts) == len(runs)*len(CUTS)
            and set(zip(cuts.onset, cuts.recovery)) == set(CUTS), "Invalid threshold grid")
    require(profiles.set_index(["job", "lag"]).index.is_unique
            and set(profiles.lag) == set(np.arange(-RADIUS, RADIUS+1)*BLOCK)
            and set(profiles.job) == set(runs.loc[runs.aligned > 0, "job"])
            and profiles.groupby("job").size().eq(2*RADIUS+1).all(), "Missing event profiles")
    require(strips.set_index(["job", "tile", "end_round"]).index.is_unique
            and set(strips.job) == {0, 1} and set(strips.tile) == set(range(50, 60))
            and set(strips.end_round) == set(range(ROUNDS-199*BLOCK, ROUNDS+1, BLOCK))
            and len(strips) == 4000, "Missing spatial transect")
    require((runs.loc[runs.S == 0, "switch"] == 0).all(), "Single-row leakage")
    # Cross-check all 80 paired high-discount L=50 replays against Week 2.
    previous = read(HERE.parent/"week2_results/week2_fixed_trajectory.csv")
    old = previous[(previous.R == 1) & previous.theta.isin([.6, 1.])]
    new = runs[(runs.side == 50) & (runs.gamma == .996)]
    keys = ["seed", "theta", "S"]
    a, b = (df.set_index(keys).sort_index() for df in (new, old))
    require(a.index.equals(b.index), "Different Week 2 seeds")
    for name in ["q_sha256", "env_sha256", "action_sha256", "action_digest_sha256"]:
        require(a[name].equals(b[name]), "Week 2 mismatch in " + name)
    np.testing.assert_allclose(a.cooperation_mean, b.cooperation_mean, rtol=0, atol=1e-14)


def paired(data, keys, columns):
    """Drop undefined pairs per outcome only; never replace absent events with zero time."""
    rng = np.random.default_rng(SEED)
    draws = {n: rng.integers(n, size=(DRAWS, n)) for n in range(2, len(SEEDS)+1)}
    estimates = []
    for label, group in data.groupby(keys):
        left, right = [group[group.S == s].set_index("seed").sort_index() for s in (0, 1)]
        require(left.index.equals(right.index) and left.index.tolist() == list(SEEDS), "Unpaired seeds")
        for metric in columns:
            pairs = pd.concat([left[metric], right[metric]], axis=1).dropna().to_numpy()
            diff = pairs[:, 1] - pairs[:, 0]
            n = len(diff)
            lo = hi = np.nan
            if n > 1:
                lo, hi = np.quantile(diff[draws[n]].mean(axis=1), [.025, .975])
            estimates.append(dict(zip(keys, label), metric=metric, pairs=n,
                                  single=pairs[:, 0].mean() if n else np.nan,
                                  three=pairs[:, 1].mean() if n else np.nan,
                                  difference=diff.mean() if n else np.nan, ci_low=lo, ci_high=hi))
    return pd.DataFrame(estimates)


def moderators(full):
    """Contrast paired S effects directly within seeds, holding alpha at 0.5."""
    metrics = ["cooperation_mean", "cooperation_span", "local_span", "synchrony",
               "rate", "low_time", "near_excess"]
    frame = full[full.alpha == .5].set_index([*KEY, "seed", "S"])[metrics]
    effects = (frame.xs(1, level="S") - frame.xs(0, level="S")).reset_index()
    rows = []
    for label, axis, levels, keys in (
        ("L100-L50", "side", [50, 100], ["theta", "gamma"]),
        ("gamma0.996-gamma0", "gamma", [0., .996], ["side", "theta"]),
    ):
        subset = effects if axis == "side" else effects[effects.theta == .6]
        tmp = subset.assign(S=subset[axis].map(dict(zip(levels, [0, 1]))))
        contrast = paired(tmp, keys, metrics).rename(columns={"single": "effect_a", "three": "effect_b"})
        if axis == "gamma":
            contrast = contrast[contrast.metric != "near_excess"]
        rows.append(contrast.assign(comparison=label))
    return pd.concat(rows, ignore_index=True)


def aggregate(runs, cuts, profiles, strips, output):
    check(runs, cuts, profiles, strips)
    ids = runs[["job", *KEY, "seed", "S"]]
    events = cuts.merge(ids, on="job", validate="many_to_one")
    base = cuts[(cuts.onset == MAIN[0]) & (cuts.recovery == MAIN[1])]
    full = runs.merge(base, on="job", validate="one_to_one")
    summary = full.groupby(KEY+["S"])[MEASURES + ["switch", "return_age", "age0", "age1", "age2",
                                                   "window_check"]].mean()
    summary = summary.join(full.groupby(KEY+["S"])[["events", "censored", "aligned"]].sum())
    summary = summary.join(full.groupby(KEY+["S"])[["coherence", "km_median", "rmst2000"]]
                           .count().add_suffix("_seeds")).reset_index()
    contrasts = paired(full, KEY, MEASURES)
    sensitivity = paired(events, KEY+["onset", "recovery"], ["rate", "km_median", "rmst2000"])
    aligned = profiles.merge(ids, on="job", validate="many_to_one")
    columns = ["cooperation", "cross", "low", "gap", "switch", "return_age", "adjacent",
               "adjacent_onsets", "global_fc", "distant_onsets"]
    groups = aligned.groupby(KEY+["S", "lag"])
    means = groups[columns].mean().join(groups.size().rename("seeds")).reset_index()
    output.mkdir(parents=True, exist_ok=True)
    for name, data in (("runs", runs), ("thresholds", cuts), ("profiles", profiles),
                       ("transect", strips), ("summary", summary), ("paired", contrasts),
                       ("sensitivity", sensitivity), ("alignment", means),
                       ("moderators", moderators(full))):
        data.to_csv(output/f"{name}.csv", index=False)
    metadata = dict(seeds=list(SEEDS), block=BLOCK, rounds=ROUNDS, tile=TILE,
                    late_start=analyze.late_start(ROUNDS), main=MAIN, thresholds=CUTS,
                    alignment_radius_blocks=RADIUS, horizon=HORIZON,
                    bootstrap_seed=SEED, draws=DRAWS, exploration="seed + 50000, no reseeding")
    (output/"metadata.json").write_text(json.dumps(metadata, indent=2)+"\n", encoding="utf8")
    print("Validated", len(runs), "runs and 80 Week 2 replays")
    print(summary.round(5).to_string(index=False))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    inputs = p.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--part", type=Path, action="append")
    inputs.add_argument("--tables", type=Path)
    p.add_argument("--output", type=Path, default=RESULTS)
    a = p.parse_args()
    data = read_parts(a.part) if a.part else [
        read(a.tables/f"{name}.csv") for name in ("runs", "thresholds", "profiles", "transect")]
    aggregate(*data, a.output)


if __name__ == "__main__":
    main()
