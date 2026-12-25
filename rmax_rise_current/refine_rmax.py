"""Refine the rising part of the cooperation curve with r_min=4 and delta=1."""

import csv
from pathlib import Path
import sys
import time

import numpy as np
from numba import config, set_num_threads


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ratio_transition_current"))
import scan_ratio as scan


def main():
    # The same synchronous game and independent Q-learning kernel as the current notebook.
    scan.DELTA = 1.0
    scan.RUN = 520_000
    scan.WINDOW = 80_000
    set_num_threads(min(10, config.NUMBA_NUM_THREADS))
    rmax = np.arange(184, 197, dtype=np.float64) / 40
    seeds = [2026, 2027, 2028]
    start = time.perf_counter()
    print(f"Refining {len(rmax)} rmax values from {rmax[0]:.3f} to {rmax[-1]:.3f} "
          f"with {len(seeds)} seeds.", flush=True)
    rows = scan.run_grid(50, (rmax / scan.RMIN).tolist(), seeds, ["random"])
    for row in rows:
        row["r_max"] = round(row["r_max"], 6)
        row["delta"] = 1.0
        row["tail"] = 3 * scan.WINDOW
    with (HERE / "rmax_refined.csv").open("w", encoding="utf-8-sig", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for r in rmax:
        subset = [row for row in rows if abs(row["r_max"] - r) < 1e-8]
        values = [row["fc"] for row in subset]
        passes = sum(row["stable_windows"] for row in subset)
        print(f"rmax={r:.3f} mean={np.mean(values):.5f} "
              f"range={min(values):.5f}–{max(values):.5f} windows={passes}/{len(seeds)} "
              f"rounds[max]={max(row['rounds'] for row in subset):,}", flush=True)
    print(f"Finished in {time.perf_counter()-start:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
