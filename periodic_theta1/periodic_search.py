"""Find repeatable late oscillations at theta=1 and delta=0.1 in the notebook model."""

import csv
from pathlib import Path
import time

import nbformat
import numpy as np
from numba import config, njit, prange, set_num_threads
from scipy.signal import find_peaks


HERE = Path(__file__).resolve().parent
BLOCK = 250
EMPTY = np.empty(0, dtype=np.int64)
SIDE = 50
THETA = 1.0
DELTA = 0.1
EPSILON = 0.01
SEEDS = (2026, 2027, 2028)
ROUNDS = 1_200_000
OBSERVED = 750_000
CASES = [
    ("r4_g996",4.0,5.1,0.10,0.996),
    ("r4_g990",4.0,5.1,0.10,0.990),
    ("r4_g930",4.0,5.1,0.10,0.930),
    ("r4_g920",4.0,5.1,0.10,0.920),
    ("atlas_g996",5.1/1.35,5.1,0.10,0.996),
    ("atlas_g930",5.1/1.35,5.1,0.10,0.930),
    ("r8_g996",4.0,8.0,0.10,0.996),
    ("r8_g100",4.0,8.0,0.10,0.100),
]

notebook = nbformat.read(HERE.parent / "plot_spatial_snapshots.ipynb", as_version=4)
source = next(cell.source for cell in notebook.cells if cell.cell_type == "code")
assert source.count("USE_PARALLEL = True") == 1
MODEL = {}
exec(compile(source.replace("USE_PARALLEL = True", "USE_PARALLEL = False", 1),
             "notebook_spatial_pgg", "exec"), MODEL)
advance = MODEL["advance_at_gamma"]
init_neighbor = MODEL["init_neighbor"]
initialize = MODEL["initialize_branch"]
seed_numba = MODEL["seed_numba"]


def initial(neigh, seed):
    np.random.seed(seed)
    return initialize(neigh, 0.5, seed)


@njit(parallel=True)
def batch(q, actions, state, env, neigh, settings, rng, rounds):
    """Run several replicas. Each replica updates its own arrays in place."""
    bins = rounds // BLOCK
    series = np.empty((len(rng), bins, 4), dtype=np.float64)
    for k in prange(len(rng)):
        seed_numba(rng[k])
        r_min, r_max, alpha, gamma = settings[k]
        f, s0, s2, n, _, _ = advance(
            q[k], actions[k], state[k], env[k], neigh,
            gamma, THETA, DELTA, 0.0, EPSILON, alpha, r_min, r_max, 1.0,
            rounds, EMPTY,
        )
        for j in range(bins):
            a, b = j*BLOCK, (j+1)*BLOCK
            series[k,j,0] = np.mean(f[a:b])
            series[k,j,1] = np.mean(n[a:b])
            series[k,j,2] = np.mean(s0[a:b])
            series[k,j,3] = np.mean(s2[a:b])
    return series


def periodicity(y):
    """Record dominant periods, spectral concentration and autocorrelation across three windows."""
    windows = np.split(y, 3)
    periods, power_share = [], []
    for z in windows:
        length = len(z)
        grid = np.linspace(-1.,1.,length)
        centered = z-z.mean()
        residual = centered - grid*((centered@grid)/(grid@grid))
        spectrum = np.abs(np.fft.rfft(residual*np.hanning(length),n=length*4))**2
        lower, upper = 12, 4*length//5
        idx = lower + np.argmax(spectrum[lower:upper+1])
        periods.append(4*length*BLOCK/idx)
        power_share.append(spectrum[idx-4:idx+5].sum()/max(1e-20,spectrum[1:].sum()))
    period = np.median(periods)
    lag = int(np.rint(period/BLOCK))
    x = y-y.mean()
    lag_acf = (x[:-lag]@x[lag:])/max(1e-20,x@x)
    ratio = max(periods)/min(periods)
    coherent = bool(ratio<=1.25 and min(power_share)>=.20 and lag_acf>=.30)
    return (coherent,float(period),float(ratio),float(min(power_share)),float(lag_acf),
            tuple(float(p) for p in periods))


def measure(history, observed):
    latest = history[-observed//BLOCK:]
    fc, n = latest[:,0], latest[:,1]
    bins = latest.reshape(3,-1,4)
    drift = np.ptp(bins.mean(axis=1),axis=0)
    qlo,qhi = np.quantile(bins,[.05,.95],axis=1)
    spread_drift=np.ptp(qhi-qlo,axis=0)
    stationary=bool(((drift<=[.02,.02,.025,.025]) &
                     (spread_drift<=[.04,.04,.05,.05])).all())
    low,high = np.quantile(fc,[.05,.95])
    nlow,nhigh = np.quantile(n,[.05,.95])
    regular,period,ratio,peak,acf,periods = periodicity(fc)
    troughs,_ = find_peaks(-fc,prominence=.10,distance=2_000//BLOCK)
    gaps = np.diff(troughs)*BLOCK
    regular_troughs,_ = find_peaks(-fc,prominence=.075,
        distance=max(1,int(.50*period/BLOCK)) if regular else 2_000//BLOCK)
    event_gaps=np.diff(regular_troughs)*BLOCK
    en_reg,en_period,en_ratio,en_peak,en_acf,_=periodicity(n)
    return dict(
        fc=fc.mean(), n=n.mean(), p05=low, p95=high, span=high-low,
        fc_min=fc.min(), fc_max=fc.max(), env_min=n.min(), env_max=n.max(), env_span=nhigh-nlow,
        periodic=bool(regular and high-low>=.10), period=period, windows_period_ratio=ratio,
        spectrum_min=peak, acf=acf, period_w1=periods[0],period_w2=periods[1],period_w3=periods[2],
        large_drops=len(troughs), dip_median=np.median(gaps) if len(gaps) else np.nan,
        dip_cv=gaps.std(ddof=1)/gaps.mean() if len(gaps)>1 else np.nan,
        counted_troughs=len(regular_troughs),
        trough_gap_median=np.median(event_gaps) if len(event_gaps) else np.nan,
        trough_gap_cv=event_gaps.std(ddof=1)/event_gaps.mean() if len(event_gaps)>1 else np.nan,
        periodic_environment=bool(en_reg and nhigh-nlow>=.005), env_period=en_period,
        mean_drift=drift[0], env_drift=drift[1],
        spread_drift=spread_drift[0], stationary_windows=stationary,
    )


def save_summary(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as fp:
        out=csv.DictWriter(fp,fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def main():
    set_num_threads(min(12,config.NUMBA_NUM_THREADS))
    work=[(*case,seed) for case in CASES for seed in SEEDS]
    neigh=init_neighbor(SIDE*SIDE,SIDE)
    starts=[initial(neigh,seed) for _,_,_,_,_,seed in work]
    arrays=[np.stack(column) for column in zip(*starts)]
    parameters=np.array([case[1:5] for case in work],dtype=np.float64)
    rng=np.array([case[5]+50_000 for case in work],dtype=np.int64)
    start=time.perf_counter()
    print(f"Screening {len(work)} runs of {ROUNDS:,} rounds.",flush=True)
    data=batch(*arrays,neigh,parameters,rng,ROUNDS)
    rows=[]
    for args,trace in zip(work,data):
        name,r_min,r_max,alpha,gamma,seed=args
        row=dict(case=name,r_min=r_min,r_max=r_max,alpha=alpha,gamma=gamma,theta=THETA,delta=DELTA,
                 seed=seed,rounds=ROUNDS,observed=OBSERVED,**measure(trace,OBSERVED))
        rows.append(row)
        print(name,seed,f"f_C={row['fc']:.3f} span={row['span']:.3f} n_span={row['env_span']:.3f} "
              f"P={row['period']:.0f} repeat={row['periodic']} ACF={row['acf']:.2f} "
              f"events={row['large_drops']} CV={row['trough_gap_cv']:.2f} "
              f"env_repeat={row['periodic_environment']} stable={row['stationary_windows']}",flush=True)
    save_summary(HERE/"screen_summary.csv",rows)
    np.savez_compressed(HERE/"screen_traces.npz",traces=data,case=[r["case"] for r in rows],
                        seed=[r["seed"] for r in rows],parameters=parameters,block=BLOCK,
                        rounds=ROUNDS,observed=OBSERVED,
                        metrics=["cooperation","environment","crisis","healthy"])
    print(f"Screen complete in {time.perf_counter()-start:.1f} seconds.",flush=True)


if __name__ == "__main__":
    main()
