"""Change learning parameters from matched oscillatory checkpoints at theta=1 and delta=0.1."""

import csv
from pathlib import Path
import time

import numpy as np
from numba import config, set_num_threads

from periodic_search import BLOCK, SIDE, batch, init_neighbor, initial, measure, save_summary


HERE = Path(__file__).resolve().parent
CONTROL = [
    ("continue",0.100,0.996),
    ("gamma_010",0.100,0.100),
    ("gamma_050",0.100,0.500),
    ("gamma_070",0.100,0.700),
    ("gamma_090",0.100,0.900),
    ("alpha_025",0.025,0.996),
    ("alpha_030",0.300,0.996),
    ("alpha_070",0.700,0.996),
]
AFTER = 900_000
OBSERVED = 600_000


def main():
    set_num_threads(min(12,config.NUMBA_NUM_THREADS))
    started=time.perf_counter()
    with np.load(HERE/"screen_traces.npz",allow_pickle=False) as saved:
        ids=np.flatnonzero(saved["case"] == "r8_g996")
        seeds=saved["seed"][ids]
        base=saved["traces"][ids]
        parameters=saved["parameters"][ids]
    fc=base[:,:,0]
    ends=(np.arange(fc.shape[1])+1)*BLOCK
    suitable=np.flatnonzero((ends>950_000)&(fc.min(axis=0)<.66)&(fc.max(axis=0)>.955))
    step=int(ends[suitable[-1]]) if len(suitable) else int(ends[-1])
    print(f"Replaying the three original trajectories to round {step:,}.",flush=True)
    neigh=init_neighbor(SIDE*SIDE,SIDE)
    states=[np.stack(column) for column in zip(*(initial(neigh,seed) for seed in seeds))]
    replay=batch(*states,neigh,parameters,seeds+50_000,step)
    np.testing.assert_array_equal(replay,base[:,:step//BLOCK])
    q,a,s,n=states
    print("At the fork: cooperation",a.mean(axis=1),"environment",n.mean(axis=1),flush=True)

    all_branches=[(case,alpha,gamma,i,seed)
                  for case,alpha,gamma in CONTROL for i,seed in enumerate(seeds)]
    branch_ids=np.array([c[3] for c in all_branches],dtype=np.int64)
    branch_params=np.array([[4.,8.,c[1],c[2]] for c in all_branches])
    rng=np.array([c[4]+70_000 for c in all_branches],dtype=np.int64)
    print(f"Continuing {len(all_branches)} matched branches of {AFTER:,} rounds.",flush=True)
    branches=batch(*[field[branch_ids].copy() for field in states],neigh,branch_params,rng,AFTER)

    rows=[]
    for branch,history in zip(all_branches,branches):
        case,alpha,gamma,i,seed=branch
        row=dict(case=case,seed=seed,alpha=alpha,gamma=gamma,r_min=4.,r_max=8.,
                 theta=1.,delta=.1,switch_round=step,observed=OBSERVED,after=AFTER,
                 fork_fc=a[i].mean(),fork_n=n[i].mean(),**measure(history,OBSERVED))
        rows.append(row)
        print(case,seed,f"fc={row['fc']:.4f} span={row['span']:.4f} n={row['n']:.4f} "
              f"periodic={row['periodic']} falls={row['large_drops']} "
              f"stable={row['stationary_windows']}",flush=True)
    save_summary(HERE/"switch_summary.csv",rows)
    np.savez_compressed(
        HERE/"learning_switches.npz",traces=branches,case=[r["case"] for r in rows],
        seed=[r["seed"] for r in rows],parameters=branch_params,
        switch_round=step,block=BLOCK,observed=OBSERVED,
        before=replay,before_seeds=seeds,checkpoint_Q=q,checkpoint_actions=a,
        checkpoint_state=s,checkpoint_env=n,metrics=["cooperation","environment","crisis","healthy"],
    )
    print(f"Matched intervention complete in {time.perf_counter()-started:.1f} seconds.",flush=True)


if __name__ == "__main__":
    main()
