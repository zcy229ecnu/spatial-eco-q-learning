"""Exp C: Ecological & initial-condition parameters (theta, delta, D, n0, fc0, q_init_std) on oscillations & 2D spiral waves.

Runs BOTH:
  - Part C1 (L=50, 8 seeds): macroscopic oscillation amplitude/period AND spiral vs sync attractor
    basin selection at (alpha=0.1, gamma=0.996) and (alpha=0.5, gamma=0.996), comparing baseline
    theta=1.0 vs active eco-coupled theta=0.55 for delta and D!
  - Part C2 (L=100, 4 seeds, alpha=0.5, gamma=0.996): clean spiral-gas regime quantifying how
    theta, delta, D, and initial environment n0 modulate spiral vortex density rho_defect,
    coherence R, wavefront speed v, wavelength lambda, and correlation lengths xi_C & xi_n.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from run_nonlearning_osc_spirals_1 import (  # noqa: E402
    make_spec,
    run_spatial_spec_group,
    summarize_spatial,
)

OUT_DIR = HERE / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    all_rows: list[dict[str, Any]] = []
    all_snaps: dict[str, np.ndarray] = {}

    if args.smoke:
        s50 = [2026, 2027]
        specs = [
            make_spec("theta", "a05_g996", v, s, alpha=0.5, gamma=0.996, theta=v)
            for v in (0.55, 1.0) for s in s50
        ] + [
            make_spec("D", "a05_g996_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, diffusion=v)
            for v in (0.0, 0.05) for s in s50
        ] + [
            make_spec("n0", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, env_init=v)
            for v in ("uniform", 1.0) for s in s50
        ]
        r1, sn1 = run_spatial_spec_group(
            specs, side=20, total_rounds=24_000, record_start=12_000, chunk_size=8,
            snapshot_keys={("theta", "a05_g996", "0.55", 2026), ("D", "a05_g996_th055", "0.05", 2026)},
        )
        all_rows.extend(r1)
        all_snaps.update(sn1)
    else:
        seeds_50 = list(range(2026, 2034))   # 8 seeds
        seeds_100 = list(range(2026, 2030))  # 4 seeds

        theta_grid = [0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.0, 1.5, 2.5]
        delta_grid = [0.0, 0.005, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0]
        d_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
        n0_grid: list[float | str] = ["uniform", 0.0, 0.25, 0.5, 0.75, 1.0]
        fc0_grid = [0.1, 0.3, 0.5, 0.7, 0.9]
        qstd_grid = [0.0, 0.2, 1.0, 3.0, 10.0]

        # Group 1: L=50 at (alpha=0.1, gamma=0.996), total=900k, record last 300k
        specs_a01: list[dict[str, Any]] = []
        for v in theta_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("theta", "a01_g996", v, s, alpha=0.1, gamma=0.996, theta=v))
        for v in delta_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("delta", "a01_g996_th1", v, s, alpha=0.1, gamma=0.996, theta=1.0, delta=v))
                specs_a01.append(make_spec("delta", "a01_g996_th055", v, s, alpha=0.1, gamma=0.996, theta=0.55, delta=v))
        for v in d_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("D", "a01_g996_th1", v, s, alpha=0.1, gamma=0.996, theta=1.0, diffusion=v))
                specs_a01.append(make_spec("D", "a01_g996_th055", v, s, alpha=0.1, gamma=0.996, theta=0.55, diffusion=v))
        for v in n0_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("n0", "a01_g996_th1", v, s, alpha=0.1, gamma=0.996, theta=1.0, env_init=v))
        for v in fc0_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("fc0", "a01_g996_th1", v, s, alpha=0.1, gamma=0.996, theta=1.0, fc0=v))
        for v in qstd_grid:
            for s in seeds_50:
                specs_a01.append(make_spec("q_init_std", "a01_g996_th1", v, s, alpha=0.1, gamma=0.996, theta=1.0, q_init_std=v))

        print(f"Exp C Group 1 (L=50, a=0.1, g=0.996): {len(specs_a01)} runs...", flush=True)
        r1, sn1 = run_spatial_spec_group(
            specs_a01, side=50, total_rounds=900_000, record_start=600_000, chunk_size=24,
            snapshot_keys={
                ("theta", "a01_g996", "0.45", 2026),
                ("theta", "a01_g996", "0.55", 2026),
                ("theta", "a01_g996", "1.0", 2026),
                ("D", "a01_g996_th055", "0.0", 2026),
                ("D", "a01_g996_th055", "0.05", 2026),
                ("n0", "a01_g996_th1", "1.0", 2026),
            },
        )
        all_rows.extend(r1)
        all_snaps.update(sn1)

        # Group 2: L=50 at (alpha=0.5, gamma=0.996), total=600k, record last 180k
        specs_a05: list[dict[str, Any]] = []
        for v in theta_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("theta", "a05_g996", v, s, alpha=0.5, gamma=0.996, theta=v))
        for v in delta_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("delta", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, delta=v))
                specs_a05.append(make_spec("delta", "a05_g996_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, delta=v))
        for v in d_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("D", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, diffusion=v))
                specs_a05.append(make_spec("D", "a05_g996_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, diffusion=v))
        for v in n0_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("n0", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, env_init=v))
        for v in fc0_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("fc0", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, fc0=v))
        for v in qstd_grid:
            for s in seeds_50:
                specs_a05.append(make_spec("q_init_std", "a05_g996_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, q_init_std=v))

        print(f"Exp C Group 2 (L=50, a=0.5, g=0.996): {len(specs_a05)} runs...", flush=True)
        r2, sn2 = run_spatial_spec_group(
            specs_a05, side=50, total_rounds=600_000, record_start=420_000, chunk_size=24,
            snapshot_keys={
                ("theta", "a05_g996", "0.45", 2026),
                ("theta", "a05_g996", "0.55", 2026),
                ("theta", "a05_g996", "0.75", 2026),
                ("theta", "a05_g996", "1.0", 2026),
                ("D", "a05_g996_th055", "0.0", 2026),
                ("D", "a05_g996_th055", "0.02", 2026),
                ("D", "a05_g996_th055", "0.1", 2026),
                ("delta", "a05_g996_th055", "0.005", 2026),
                ("delta", "a05_g996_th055", "0.5", 2026),
                ("n0", "a05_g996_th1", "uniform", 2026),
                ("n0", "a05_g996_th1", "1.0", 2026),
            },
        )
        all_rows.extend(r2)
        all_snaps.update(sn2)

        # Group 3: L=100 spiral-gas regime at (alpha=0.5, gamma=0.996), total=450k, record last 150k
        specs_l100: list[dict[str, Any]] = []
        theta_100 = [0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 1.0, 1.5, 2.5]
        delta_100 = [0.0, 0.005, 0.02, 0.1, 0.2, 0.5, 1.0]
        d_100 = [0.0, 0.005, 0.01, 0.02, 0.05, 0.10, 0.20]
        n0_100: list[float | str] = ["uniform", 0.0, 0.5, 1.0]

        for v in theta_100:
            for s in seeds_100:
                specs_l100.append(make_spec("theta", "a05_g996_L100", v, s, alpha=0.5, gamma=0.996, theta=v))
        for v in delta_100:
            for s in seeds_100:
                specs_l100.append(make_spec("delta", "a05_g996_L100_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, delta=v))
        for v in d_100:
            for s in seeds_100:
                specs_l100.append(make_spec("D", "a05_g996_L100_th055", v, s, alpha=0.5, gamma=0.996, theta=0.55, diffusion=v))
        for v in n0_100:
            for s in seeds_100:
                specs_l100.append(make_spec("n0", "a05_g996_L100_th1", v, s, alpha=0.5, gamma=0.996, theta=1.0, env_init=v))

        print(f"Exp C Group 3 (L=100 spiral-gas, a=0.5, g=0.996): {len(specs_l100)} runs...", flush=True)
        r3, sn3 = run_spatial_spec_group(
            specs_l100, side=100, total_rounds=450_000, record_start=300_000, chunk_size=12,
            snapshot_keys={
                ("theta", "a05_g996_L100", "0.45", 2026),
                ("theta", "a05_g996_L100", "0.55", 2026),
                ("theta", "a05_g996_L100", "0.75", 2026),
                ("theta", "a05_g996_L100", "1.0", 2026),
                ("D", "a05_g996_L100_th055", "0.0", 2026),
                ("D", "a05_g996_L100_th055", "0.02", 2026),
                ("D", "a05_g996_L100_th055", "0.1", 2026),
                ("delta", "a05_g996_L100_th055", "0.005", 2026),
                ("delta", "a05_g996_L100_th055", "0.5", 2026),
            },
        )
        all_rows.extend(r3)
        all_snaps.update(sn3)

    df = pd.DataFrame(all_rows)
    summary = summarize_spatial(df)

    suffix = "_smoke" if args.smoke else ""
    df.to_csv(OUT_DIR / f"spirals_eco_init_per_seed{suffix}.csv", index=False)
    summary.to_csv(OUT_DIR / f"spirals_eco_init_summary{suffix}.csv", index=False)
    if all_snaps:
        np.savez_compressed(OUT_DIR / f"spirals_eco_init_snapshots{suffix}.npz", **all_snaps)

    print(
        f"Exp C DONE in {time.perf_counter() - t0:.1f}s | runs={len(df)} | snaps={len(all_snaps)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
