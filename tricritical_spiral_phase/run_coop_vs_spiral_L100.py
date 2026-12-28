"""Exp 4: Large-Scale L=100 Cooperation vs Spiral-Wave Phase Boundaries on (r_max, delta).

Eliminates finite-size L=50 spiral confinement (L_c ~ 40-50) to cleanly resolve the separate
phase boundaries of:
  1. Cooperation order parameter <f_C> & environment <n>
  2. Local coherent oscillation onset (sigma_local, local_spectral_conc)
  3. 2D spiral-wave & topological vortex density rho_defect, wavelength lambda, wave speed v
  4. Spatial correlation lengths xi_C, xi_n
across 9 deltas x 16 r_max at (alpha=0.5, gamma=0.996), saving 16 high-resolution L=100 snapshots.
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
ROOT = HERE.parent
for p in (str(HERE), str(ROOT / "src"), str(ROOT / "param_sweep_nonlearning")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import BASELINE  # noqa: E402
from run_coop_vs_spiral_L50 import run_2d_spatial_grid, summarize_spatial_2d  # noqa: E402

OUT_DIR = HERE / "results"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    def mk(d: float, rmx: float, s: int) -> dict[str, Any]:
        return {**BASELINE, "plane": "a05_g996_L100", "alpha": 0.5, "gamma": 0.996, "delta": d, "r_max": rmx, "seed": s}

    if args.smoke:
        specs = [mk(d, r, 2026) for d in (0.015, 0.10) for r in (4.5, 5.4)]
        rows, snaps = run_2d_spatial_grid(
            specs, side=24, total_rounds=24_000, record_start=12_000, chunk_size=4,
            snapshot_keys={("a05_g996_L100", 0.10, 5.4, 2026)},
        )
    else:
        deltas = [0.005, 0.015, 0.03, 0.05, 0.10, 0.20, 0.35, 0.60, 1.0]
        rmaxs = [3.6, 4.0, 4.3, 4.5, 4.65, 4.75, 4.85, 4.95, 5.05, 5.2, 5.4, 5.8, 6.5, 8.0, 10.0, 12.0]
        seeds = [2026, 2027, 2028]
        specs = [mk(d, r, s) for d in deltas for r in rmaxs for s in seeds]

        snap_keys = {
            # Cut 1: slow first-order delta = 0.015
            ("a05_g996_L100", 0.015, 4.3, 2026),
            ("a05_g996_L100", 0.015, 4.75, 2026),
            ("a05_g996_L100", 0.015, 5.05, 2026),
            ("a05_g996_L100", 0.015, 5.4, 2026),
            ("a05_g996_L100", 0.015, 8.0, 2026),
            # Cut 2: baseline continuous delta = 0.10
            ("a05_g996_L100", 0.10, 4.0, 2026),
            ("a05_g996_L100", 0.10, 4.65, 2026),
            ("a05_g996_L100", 0.10, 4.95, 2026),
            ("a05_g996_L100", 0.10, 5.2, 2026),
            ("a05_g996_L100", 0.10, 6.5, 2026),
            ("a05_g996_L100", 0.10, 10.0, 2026),
            # Cut 3: fast eco delta = 0.60
            ("a05_g996_L100", 0.60, 4.0, 2026),
            ("a05_g996_L100", 0.60, 4.65, 2026),
            ("a05_g996_L100", 0.60, 4.95, 2026),
            ("a05_g996_L100", 0.60, 5.4, 2026),
            ("a05_g996_L100", 0.60, 8.0, 2026),
        }
        rows, snaps = run_2d_spatial_grid(
            specs, side=100, total_rounds=360_000, record_start=240_000,
            chunk_size=16, snapshot_keys=snap_keys,
        )

    df = pd.DataFrame(rows)
    summ = summarize_spatial_2d(df)
    suffix = "_smoke" if args.smoke else ""
    df.to_csv(OUT_DIR / f"coop_vs_spiral_L100_per_seed{suffix}.csv", index=False)
    summ.to_csv(OUT_DIR / f"coop_vs_spiral_L100_summary{suffix}.csv", index=False)
    if snaps:
        np.savez_compressed(OUT_DIR / f"coop_vs_spiral_L100_snapshots{suffix}.npz", **snaps)
    print(f"Exp 4 (L=100) DONE in {time.perf_counter() - t0:.1f}s | runs={len(df)} | snaps={len(snaps)}", flush=True)


if __name__ == "__main__":
    main()
