"""Single-process, single-BLAS-thread cost supplement. No stored H at new points."""
import os
for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
from pathlib import Path
import csv
import argparse
import time
import numpy as np
from threadpoolctl import threadpool_limits
from rational import build, cardinal_update, sobol_points, rational_values, smooth_target

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "limited_eim_comparison"
METHODS = ("standard","stage","limited")


def eval_target(data, xnew, fnodes, kind, chunk):
    """One new RHS on new probe locations; no dense new-point observation matrix cached."""
    poles, scales, I, A, Hnodes, den = data
    if kind != "limited":
        c = np.linalg.solve(A[I], fnodes)
    out = []
    for start in range(0,len(xnew),chunk):
        x = xnew[start:start+chunk]
        V = rational_values(x,poles)/scales
        if kind != "limited":
            out.append(V@c)
        else:
            H = np.empty((len(x),0),dtype=complex)
            for j in range(len(I)):
                q = (V[:,j]-H@A[I[:j],j])/den[j]
                H, _, _ = cardinal_update(H,q,Hnodes[j,:j],j+1,True)
            out.append(H@fnodes)
    return np.concatenate(out)


def paths(seed, kind):
    with np.load(OUT/"rational"/f"rational_fresh_seed{seed:02d}_{kind}.npz") as w:
        return tuple(w[k].copy() for k in ("poles","scales"))+(w["rows_history"][-1].copy(),
            w["selected_grid"].copy(), w["h_at_pivot"].copy(), w["pivot_values"].copy())


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repeats',type=int,default=3)
    args=parser.parse_args()
    results=[]
    # Warm each path before timing; cyclic order across both seeds and repeat blocks.
    xq=sobol_points(32768,9001); f=smooth_target(sobol_points(1024,5001))
    model={m:paths(1,m) for m in METHODS}
    data={m:f[model[m][2]] for m in METHODS}
    ref=smooth_target(xq)
    for m in METHODS:
        build(1,m,8,0,1024,1.05)
        eval_target(model[m],xq[:256],data[m],m,256)
    with threadpool_limits(limits=1):
        for rep in range(args.repeats):
            for s in range(1,11):
                for j in range(3):
                    m=METHODS[(s-1+rep+j)%3]
                    _, _, _, _, rec = build(s,m,50,0,1024,1.05)
                    results.append(dict(mode="offline",seed=s,method=m,n=50,repeat=rep+1,
                        seconds=rec[-1]["offline_seconds"],relative_l2=""))
            for j in range(3):
                m=METHODS[(rep+j)%3]
                start=time.perf_counter()
                pred=eval_target(model[m],xq,data[m],m,2048)
                sec=time.perf_counter()-start
                err=np.linalg.norm(ref-pred)/np.linalg.norm(ref)
                results.append(dict(mode="online_new_points",seed=1,method=m,n=50,repeat=rep+1,
                                   seconds=sec,relative_l2=float(err)))
    with (OUT/"isolated_timing.csv").open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f, fieldnames=results[0]); w.writeheader(); w.writerows(results)
    for mode in ("offline","online_new_points"):
        for m in METHODS:
            a=[r["seconds"] for r in results if r["method"]==m and r["mode"]==mode]
            print(f"{mode:18s} {m:8s} N={len(a):2d} median={np.median(a):.6f}s")


if __name__ == "__main__":
    run()
