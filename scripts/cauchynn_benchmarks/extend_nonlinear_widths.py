"""Extend the existing nonlinear comparison without changing its training algorithm."""
from __future__ import annotations
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="2"
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
import run_nonlinear_cauchynn_matched as core

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/"results/nonlinear_width_sweep"
WIDTHS=(40,80,120,160,200)
ALPHAS=(1.,10.,50.)
SEEDS=tuple(range(1,11))
OLD=ROOT/"results/cauchynn_benchmarks/nonlinear_cauchynn_raw.csv"
EIM=Path(r"D:\Matlab Files\EINN\RandomizedPDEEIMFramework\results\rerun_nonlinear_randomized_eim_full.csv")


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):
    with p.open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def write(p,rows):
    with p.open("w",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def report():
    nn=read(OLD)
    assert len(nn)==60 and {int(r["n_real"]) for r in nn}=={200}
    for n in WIDTHS[:-1]:
        for a in ALPHAS:
            for s in SEEDS:nn+=read(OUT/f"n{n}_a{int(a)}_s{s}.csv")
    rows=[]
    for r in nn:
        rows.append(dict(n=int(r["n_real"]),alpha=float(r["alpha"]),method=r["method"],
                         seed=int(r["seed"]),relL2=float(r["relL2"]),relH1semi=float(r["relH1"])))
    for r in read(OUT/"eim_source.csv"):
        if int(r["rank"]) in WIDTHS:
            rows.append(dict(n=int(r["rank"]),alpha=float(r["alpha"]),method="eim",
                             seed=4,relL2=float(r["relL2"]),relH1semi=float(r["relH1"])))
    assert len(rows)==315 and len({(r["n"],r["alpha"],r["method"],r["seed"]) for r in rows})==315
    write(OUT/"raw.csv",rows)
    summary=[]
    for n in WIDTHS:
        for a in ALPHAS:
            for method in ("eim","cauchynn_pinn_adam","cauchynn_pinn_lbfgs"):
                rs=[r for r in rows if (r["n"],r["alpha"],r["method"])==(n,a,method)]
                assert len(rs)==(1 if method=="eim" else 10)
                r=dict(n=n,alpha=a,method=method,seeds=len(rs))
                for metric in ("relL2","relH1semi"):
                    v=np.array([r[metric] for r in rs])
                    assert np.isfinite(v).all() and (v>0).all()
                    r.update({metric+"_median":float(np.median(v)),metric+"_mean":float(v.mean()),
                              metric+"_std":float(v.std(ddof=1)) if len(v)>1 else 0.})
                summary.append(r)
    write(OUT/"summary.csv",summary)
    (OUT/"completion.json").write_text(json.dumps(dict(complete_verified=True,
        rows=len(rows),summary_rows=len(summary),widths=WIDTHS,alphas=ALPHAS,
        nn_seeds=SEEDS,eim_seed=4,epochs=3000,lbfgs_steps=300,
        H1_metric="gradient seminorm",old_n200_sha256=sha(OLD),
        eim_source_sha256=sha(OUT/"eim_source.csv")),indent=2),encoding="utf-8")
    print("COMPLETE: 315 raw rows, 45 summaries",flush=True)


def main():
    OUT.mkdir(exist_ok=True,parents=True)
    corefile=Path(core.__file__)
    protocol=dict(widths=WIDTHS,alphas=ALPHAS,seeds=SEEDS,epochs=3000,lbfgs_steps=300,
                  core_sha256=sha(corefile),existing_n200_sha256=sha(OLD),eim_source_sha256=sha(EIM),
                  eim_seed=4,metric_H1="relative gradient seminorm",
                  dictionaries="EIM radial rational; NN complex product-Cauchy; not an identical-dictionary ablation")
    pp=OUT/"protocol.json"
    if pp.exists():assert json.loads(pp.read_text())==json.loads(json.dumps(protocol))
    else:pp.write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    cp=OUT/"eim_source.csv"
    if not cp.exists():cp.write_bytes(EIM.read_bytes())
    assert sha(cp)==sha(EIM)
    torch.set_num_threads(2)
    x=core.make_interior_grid(55);ev=core.make_interior_grid(65)
    x=torch.as_tensor(x,device=core.DEVICE,dtype=torch.float64)
    ev=torch.as_tensor(ev,device=core.DEVICE,dtype=torch.float64)
    px=core.phi_unit_square(x);pe=core.phi_unit_square(ev)
    done=0
    for n in WIDTHS[:-1]:
        for a in ALPHAS:
            _,_,_,f=core.exact_nonlinear_diffusion(x,a)
            for s in SEEDS:
                p=OUT/f"n{n}_a{int(a)}_s{s}.csv"
                seal=p.with_suffix(".json")
                if p.exists():
                    assert seal.exists() and json.loads(seal.read_text())["sha256"]==sha(p)
                else:
                    r=core.train_one(a,n,s,x,px,f,ev,pe,3000,300)
                    write(p,r)
                    seal.write_text(json.dumps(dict(sha256=sha(p),n=n,alpha=a,seed=s,
                         core_sha256=sha(corefile),epochs=3000,lbfgs_max_iter=300)),encoding="utf-8")
                done+=1
                print(f"{done}/120 new models: n={n}, alpha={a:g}, seed={s}",flush=True)
                (OUT/"progress.json").write_text(json.dumps(dict(completed=done,total=120,n=n,alpha=a,seed=s)),encoding="utf-8")
    report()


if __name__=="__main__":main()
