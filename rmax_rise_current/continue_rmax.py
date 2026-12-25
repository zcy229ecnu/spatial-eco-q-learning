"""Replay the flagged rmax runs and continue them through a longer observation window."""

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
    set_num_threads(min(10, config.NUMBA_NUM_THREADS))
    scan.DELTA=1.0
    with (HERE/"rmax_refined.csv").open(encoding="utf-8-sig") as file:
        candidates=[row for row in csv.DictReader(file) if row["stable_windows"]=="False"]
    assert candidates and all(int(row["rounds"]) == 760_000 for row in candidates)
    neighbors=scan.init_neighbor(2500,50)
    rhos=np.array([float(row["rho"]) for row in candidates])
    upper=4*rhos
    seeds=np.array([int(row["seed"]) for row in candidates],dtype=np.int64)
    initial=[scan.start(neighbors,rho,"random",seed) for rho,seed in zip(rhos,seeds)]
    state=[np.stack(column) for column in zip(*initial)]
    started=time.perf_counter()
    print(f"Replaying {len(seeds)} window-flagged cases before continuation.",flush=True)
    replay=[]
    for rounds, offset in ((520_000,50_000),(120_000,150_000),(120_000,250_000)):
        replay.append(scan.block_run(*state,neighbors,upper,seeds+offset,rounds))
    replay=np.concatenate(replay,axis=1)
    np.testing.assert_allclose(replay[:,-240_000//scan.BLOCK:,0].mean(1),
                               [float(row["fc"]) for row in candidates],atol=1e-13,rtol=0)
    print("Replay matched. Measuring 600,000 further rounds.",flush=True)
    extended=scan.block_run(*state,neighbors,upper,seeds+350_000,600_000)
    scan.WINDOW=200_000
    stable,drift=scan.checks(extended)
    values=[]
    for k,(old, blocks) in enumerate(zip(candidates,extended)):
        f,n=blocks.T
        q5,q95=np.quantile(f,[.05,.95])
        row=dict(old)
        row.update(rounds=1_360_000,tail=600_000,stable_windows=bool(stable[k]),
                   fc=f.mean(),n=n.mean(),span_fc=q95-q5,min_fc=f.min(),max_fc=f.max(),
                   drift_f=drift[k,0],drift_n=drift[k,1])
        values.append(row)
        print(row["r_max"],row["seed"],f"f_C {float(old['fc']):.5f}→{f.mean():.5f} "
              f"drift {drift[k,0]:.5f} {drift[k,1]:.5f} pass {stable[k]}",flush=True)
    with (HERE/"rmax_extended.csv").open("w",encoding="utf-8-sig",newline="") as file:
        writer=csv.DictWriter(file,fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)
    print(f"Finished in {time.perf_counter()-started:.1f}s.",flush=True)


if __name__=="__main__":
    main()
