"""Validate complete Week 3 shards and estimate seed-paired contrasts."""

import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

import analyze
import scan
from week1_reproduce import digest_array
from week3_confirm import ALPHA, CONDITIONS, GAMMA, HERE, PILOT, ROUNDS, SEEDS, THETAS

KEY = ["seed", "theta"]
BOOTSTRAP_SEED = 20261228
DRAWS = 10_000


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_arrays(part, frame):
    """Check raw archive identities, hashes and late statistics before pooling."""
    for row in frame.itertuples():
        path = part / f"{row.seed}_{row.theta:g}_{row.condition}.npz"
        with np.load(path, allow_pickle=False) as data:
            for field in ("seed", "theta", "condition", "rng_seed"):
                require(data[field].item() == getattr(row, field), f"{path} {field}")
            for field in ("q", "action", "state", "env", "action_digest", "trace"):
                require(digest_array(data[field]) == getattr(row, field + "_sha256"), f"{path} {field}")
            trace = data["trace"]
            require(trace.shape == (ROUNDS // scan.BLOCK, 2), f"{path} trace length")
            for key, value in analyze.measure(trace).items():
                if isinstance(value, (float, np.floating)):
                    np.testing.assert_allclose(getattr(row, key), value, atol=1e-14, rtol=1e-12)
                else:
                    require(getattr(row, key) == value, f"{path} {key}")


def check_week2(parts, runs, prior):
    """Audit the source of each branch and the full baseline block traces."""
    old = prior.set_index(KEY + ["R", "S"])
    new = runs.set_index(KEY + ["condition"])
    seen = set()
    for part, theta, (r, s) in product(parts, THETAS, [(0, 0), (1, 0), (1, 1)]):
        path = part / f"theta_{theta:g}_R{r}S{s}_0900k.npz"
        with np.load(path, allow_pickle=False) as data:
            require(data["theta"] == theta and data["rounds"] == ROUNDS, f"Wrong input {path}")
            fields = {name: data[name] for name in
                      ("q", "action", "env", "action_digest", "trace", "state")}
            for i, seed in enumerate(data["seed"]):
                key = (seed, theta, r, s)
                require(key not in seen, f"Duplicated input {key}")
                seen.add(key)
                for field in ("q", "action", "env", "action_digest"):
                    require(digest_array(fields[field][i]) == old.at[key, field + "_sha256"],
                            f"Wrong input {field} for {key}")
                if s:
                    for field in ("trace", "state"):
                        require(digest_array(fields[field][i]) ==
                                new.at[(seed, theta, "baseline_11"), field + "_sha256"],
                                f"Different baseline {field} for {key}")
                else:
                    require(np.all(fields["state"][i] == 2), f"Wrong input row for {key}")
                    copied = np.repeat(fields["q"][i, :, 2:3], 3, axis=1)
                    require(digest_array(copied) ==
                            new.at[(seed, theta, f"branch_{r}0"), "initial_q_sha256"],
                            f"Wrong trained Q for {key}")
    require(len(seen) == len(SEEDS) * len(THETAS) * 3, "Incomplete Week 2 inputs")


def validate(runs, pilots, prior):
    expected = set(product(SEEDS, THETAS))
    for data, keys, wanted, rounds in (
        (runs, KEY + ["condition"], set(product(SEEDS, THETAS, CONDITIONS)), ROUNDS),
        (pilots, KEY, expected, PILOT),
        (prior, KEY + ["R", "S"], set(product(SEEDS, THETAS, (0, 1), (0, 1))), ROUNDS),
    ):
        index = data.set_index(keys).index
        require(index.is_unique and set(index) == wanted, f"Incomplete or duplicate {keys}")
        require(data.rounds.eq(rounds).all() and data.late_start.eq(analyze.late_start(rounds)).all()
                and data.observed_rounds.eq(rounds - analyze.late_start(rounds)).all(),
                "Wrong analysis window")
        require(data.cooperation_mean.between(0, 1).all() and data.environment_mean.between(0, 1).all(),
                "Invalid trajectory means")

    for data in (runs, pilots):
        require(data[[f"visits_{i}" for i in range(3)]].sum(axis=1).eq(
            data.observed_rounds * scan.SIDE**2).all(), "Missing decisions")
        for i in range(3):
            visits = data[f"visits_{i}"]
            require(data[[f"n{i}{j}" for j in range(3)]].sum(axis=1).eq(visits).all(),
                    "Inconsistent transitions")
            np.testing.assert_allclose(data[f"fraction_{i}"], visits / (data.observed_rounds * scan.SIDE**2))
            exits = visits - data[f"n{i}{i}"]
            np.testing.assert_allclose(data[f"dwell_{i}"], visits / exits.where(exits > 0), equal_nan=True)

    require(pilots.calibration_seed.eq(pilots.seed + 1000).all()
            and pilots.rng_seed.eq(pilots.calibration_seed + 50_000).all(), "Pilot seed mismatch")
    require(runs.rng_seed.eq(runs.seed + 50_000 + runs.pretrain_rounds).all(), "Stream mismatch")
    require(runs.pretrain_rounds.eq(runs.condition.str.startswith("branch") * ROUNDS).all(),
            "Invalid branch duration")
    for (seed, theta), group in runs.groupby(KEY):
        order_seed = seed + 710_000 + round(theta * 100)
        order = np.random.default_rng(order_seed).permutation(CONDITIONS)
        ordered = group.sort_values("position")
        np.testing.assert_array_equal(ordered.position, np.arange(len(order)))
        np.testing.assert_array_equal(ordered.condition, order)
    exogenous = runs.condition.eq("external_11")
    require(runs.external_seed.notna().equals(exogenous), "Unexpected external stream")
    ext = runs[exogenous]
    np.testing.assert_array_equal(ext.external_seed, ext.seed + 900_000 + (ext.theta * 100).round())
    direct = runs[runs.pretrain_rounds.eq(0)]
    require(direct.groupby(KEY).initial_env_sha256.nunique().eq(1).all(), "Different initial environments")
    shared = direct.condition.str.startswith("shared")
    for group in (direct[shared], direct[~shared]):
        require(group.groupby(KEY).initial_q_sha256.nunique().eq(1).all(), "Different initial Q tables")
    require(runs.fixed_r.notna().equals(runs.condition.isin(
        ["mean_10", "mean_11", "shared_01", "branch_00", "branch_01"])), "Wrong payoff mode")
    require(runs.upper.isna().equals(runs.condition.isin(
        ["external_11", "mean_10", "branch_00", "branch_10"])), "Wrong state mode")
    local = runs[runs.upper.notna()]
    expected_upper = local.condition.map({"boundary_055": 0.55, "boundary_080": 0.80}).fillna(2/3)
    np.testing.assert_allclose(local.upper, expected_upper)
    require(runs.loc[runs.condition.isin(["shared_01", "branch_00", "branch_01"]), "fixed_r"]
            .eq(scan.R_MAX).all(), "Wrong R=0 multiplier")
    pilots = pilots.set_index(KEY).sort_index()
    np.testing.assert_allclose(pilots.calibrated_r, scan.R_MIN + (scan.R_MAX - scan.R_MIN) * pilots.pre_env)
    arms = {name: frame.set_index(KEY).sort_index() for name, frame in runs.groupby("condition")}
    for r in (0, 1):
        single, three = arms[f"branch_{r}0"], arms[f"branch_{r}1"]
        for field in ("initial_q_sha256", "initial_env_sha256", "rng_seed"):
            require(single[field].equals(three[field]), "Unpaired branch")
        source = prior[(prior.R == r) & (prior.S == 0)].set_index(KEY).sort_index()
        require(single.initial_env_sha256.equals(source.env_sha256), "Wrong branch environment")
    for s in (0, 1):
        np.testing.assert_allclose(arms[f"mean_1{s}"].fixed_r, pilots.calibrated_r)
    for name in ("branch_00", "branch_10", "mean_10"):
        require(arms[name].fraction_2.eq(1).all(), "Single-row leakage")
    for field in ("q_sha256", "action_sha256", "action_digest_sha256"):
        require(arms["branch_00"].groupby("seed")[field].nunique().eq(1).all(), "00 depends on theta")
    original = prior[(prior.R == 1) & (prior.S == 1)].set_index(KEY).sort_index()
    for field in ("q_sha256", "env_sha256", "action_sha256", "action_digest_sha256"):
        require(arms["baseline_11"][field].equals(original[field]), f"Week 2 mismatch in {field}")
    np.testing.assert_allclose(arms["baseline_11"].cooperation_mean, original.cooperation_mean,
                               rtol=0, atol=1e-14)


def contrasts(runs, prior):
    y = runs.pivot(index=KEY, columns="condition", values="cooperation_mean")
    old = prior.pivot(index=KEY, columns=["R", "S"], values="cooperation_mean")
    effects = pd.DataFrame(index=y.index)
    effects["local_gain"] = y.baseline_11 - old[1, 0]
    effects["baseline_I"] = effects.local_gain - (old[0, 1] - old[0, 0])
    effects["shared_gain"] = y.shared_11 - old[1, 0]
    effects["shared_I"] = effects.shared_gain - (y.shared_01 - old[0, 0])
    effects["branch_gain"] = y.branch_11 - y.branch_10
    effects["branch_fixed_gain"] = y.branch_01 - y.branch_00
    effects["branch_I"] = effects.branch_gain - effects.branch_fixed_gain
    effects["shared_I_minus_baseline"] = effects.shared_I - effects.baseline_I
    effects["branch_I_minus_baseline"] = effects.branch_I - effects.baseline_I
    effects["external_gain"] = y.external_11 - old[1, 0]
    effects["mean_gain"] = y.mean_11 - y.mean_10
    effects["local_minus_mean_gain"] = effects.local_gain - effects.mean_gain
    for name in ("shared_11", "external_11", "mean_11", "boundary_055", "boundary_080"):
        effects[name + "_minus_local"] = y[name] - y.baseline_11

    # Use the same seed indices for every column and every theta.
    indices = np.random.default_rng(BOOTSTRAP_SEED).integers(len(SEEDS), size=(DRAWS, len(SEEDS)))
    rows = []
    for theta in THETAS:
        data = effects.xs(theta, level="theta").loc[list(SEEDS)]
        for label, values in data.items():
            means = values.to_numpy()[indices].mean(axis=1)
            lo, hi = np.quantile(means, [0.025, 0.975])
            rows.append(dict(theta=theta, contrast=label, mean_difference=values.mean(),
                             ci95_low=lo, ci95_high=hi, seeds=len(values), positive=(values > 0).sum()))
    return effects.reset_index(), pd.DataFrame(rows)


def audit_visits(runs, pilots):
    rows = []
    for i in range(3):
        cols = [f"fraction_{i}", f"dwell_{i}"]
        frame = pd.DataFrame(index=pilots.set_index(KEY).index)
        for label, data in (("pilot", pilots), ("local", runs[runs.condition == "baseline_11"]),
                            ("external", runs[runs.condition == "external_11"])):
            frame[[label + "_fraction", label + "_dwell"]] = data.set_index(KEY)[cols]
        frame["state"] = i
        frame["fraction_error"] = frame.external_fraction - frame.pilot_fraction
        frame["dwell_relative_error"] = frame.external_dwell / frame.pilot_dwell - 1
        frame["fraction_minus_local"] = frame.external_fraction - frame.local_fraction
        frame["dwell_relative_to_local"] = frame.external_dwell / frame.local_dwell - 1
        rows.append(frame.reset_index())
    return pd.concat(rows, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--part", type=Path, action="append", required=True)
    parser.add_argument("--check-arrays", action="store_true")
    parser.add_argument("--week2-part", type=Path, action="append",
                        help="Optional Week 2 NPZ directory, repeat for disjoint seed ranges")
    parser.add_argument("--output", type=Path, default=HERE / "week3_results")
    args = parser.parse_args()

    def read(name):
        frames = []
        for part in args.part:
            frame = pd.read_csv(part / name, float_precision="round_trip")
            if args.check_arrays and name == "week3_trajectory.csv":
                check_arrays(part, frame)
            frames.append(frame)
        return pd.concat(frames, ignore_index=True)

    runs = read("week3_trajectory.csv").sort_values(KEY + ["condition"])
    pilots = read("week3_calibration.csv").sort_values(KEY)
    prior = pd.read_csv(HERE / "week2_results/week2_fixed_trajectory.csv", float_precision="round_trip")
    validate(runs, pilots, prior)
    if args.week2_part:
        check_week2(args.week2_part, runs, prior)
    effects, intervals = contrasts(runs, prior)
    visits = audit_visits(runs, pilots)
    summary = runs.groupby(["theta", "condition"], as_index=False).agg(
        cooperation_mean=("cooperation_mean", "mean"), environment_mean=("environment_mean", "mean"),
        cooperation_span=("cooperation_span", "mean"), window_check_passed=("window_check", "sum"),
        seeds=("seed", "size"))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, frame in (("trajectory", runs), ("calibration", pilots), ("summary", summary),
                        ("comparison_by_seed", effects), ("bootstrap", intervals), ("visits", visits)):
        frame.to_csv(args.output / f"week3_{name}.csv", index=False)
    metadata = dict(seeds=list(SEEDS), theta_values=THETAS, conditions=CONDITIONS, side=scan.SIDE,
                    alpha=ALPHA, gamma=GAMMA, epsilon=scan.EPSILON, delta=scan.DELTA, D=scan.DIFFUSION,
                    rounds=ROUNDS, block=scan.BLOCK, pilot_rounds=PILOT, calibration_seed_offset=1000,
                    bootstrap_replicates=DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
                    stream="seed + 50000 + pretrain_rounds", external="PCG64(seed + 900000 + round(theta*100))",
                    order="PCG64(seed + 710000 + round(theta*100))")
    (args.output / "week3_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(intervals.to_string(index=False))
    print("Max absolute visit and relative dwell errors by theta")
    print(visits[["fraction_error", "dwell_relative_error"]].abs().groupby(visits.theta).max())


if __name__ == "__main__":
    main()
