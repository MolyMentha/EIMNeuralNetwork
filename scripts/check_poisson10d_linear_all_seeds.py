"""Extend the n=240 independent quadrature check to all three arms and ten seeds."""
from __future__ import annotations

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_poisson10d_linear_stage import ARMS, METRICS, ROOT, SEEDS, TARGETS, js, require, rows, sha
from check_poisson10d_linear_quadrature import evaluate, poles


def save(path, records):
    with path.open("w",encoding="utf-8",newline="") as stream:
        wr=csv.DictWriter(stream,fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)


def run_seed(args):
    out,seed,block,wait = args
    deadline=time.monotonic()+wait
    while not all((out/f"{tag}_{seed}.done.json").is_file() for tag in ARMS):
        require(time.monotonic()<deadline,f"Missing completed fit(s) for seed {seed}")
        time.sleep(4)
    models, original = {}, {}
    for tag in ARMS:
        pf=f"{tag}_{seed}"
        f=out/f"{pf}.npz"
        rfile=out/f"{pf}_raw.csv"
        seal=js(out/f"{pf}.done.json")
        for path in (f,rfile):
            require(sha(path)==seal["sha256"][path.name],f"changed primary {path.name}")
        with np.load(f) as z:
            w=poles(z["params"])
            c=z["coefficients"][:,-2:]
            require(w.shape==(240,10) and c.shape==(480,2),f"n=240 missing for {pf}")
            models[tag]=(f,w,c[0::2]-1j*c[1::2])
        endpoint=[r for r in rows(rfile) if r["method"]==tag and int(r["n"])==240 and int(r["seed"])==seed]
        require(sorted(r["target"] for r in endpoint)==sorted(TARGETS),pf)
        original.update({(tag,r["target"]):r for r in endpoint})
    with threadpool_limits(limits=1):
        refined=evaluate(models,16,99101,block)
    recs=[]
    for (tag,tgt), e in refined.items():
        old=original[tag,tgt]
        record=dict(method=tag,seed=seed,target=tgt,n=240,primary_points=32768,primary_scramble_seed=40101,
                    refined_points=65536,refined_scramble_seed=99101,model_sha256=sha(models[tag][0]))
        for i,m in enumerate(METRICS):
            record["primary_"+m]=float(old[m])
            record["refined_"+m]=e[i]
        recs.append(record)
    print(f"Refined seed {seed}: three fixed-coefficient paths",flush=True)
    return recs


def main(out,block,workers,wait):
    require(1<=workers<=2 and block>=1,"at most two one-thread workers; block must be positive")
    old_meta=js(out/"quadrature_check.json")
    require(old_meta["quadrature_check_sha256"]==sha(out/"quadrature_check.csv") and
            old_meta["source_sha256"]==sha(Path(__file__).with_name("check_poisson10d_linear_quadrature.py"))
            and old_meta["evaluator_sha256"]==sha(Path(__file__).with_name("audit_poisson10d_linear_stage.py")),
            "first-seed evidence changed")
    rec=rows(out/"quadrature_check.csv")
    for row in rec:
        tag,seed=row["method"],int(row["seed"])
        folder=out/"fixed" if seed==0 else out
        require(sha(folder/f"{tag}_{seed}.npz")==row["model_sha256"],"reused checkpoint changed")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for new in pool.map(run_seed,[(out,seed,block,wait) for seed in SEEDS if seed!=101]):
            rec.extend(new)
    arms=("tensor2","tensor3",*ARMS)
    data={(r["method"],int(r["seed"]),r["target"]):r for r in rec}
    complete={(m,s,t) for m in arms for s in (SEEDS if m in ARMS else (0,)) for t in TARGETS}
    require(len(data)==len(rec)==64 and set(data)==complete,"incomplete quadrature check")
    summary, orders = [], {}
    for t in TARGETS:
        for m in METRICS[:2]:
            cell={}
            for tag in arms:
                seeds=SEEDS if tag in ARMS else [0]
                rr=dict(target=t,metric=m,method=tag,n=240,paths=len(seeds))
                for endpoint in ("primary","refined"):
                    a=np.array([float(data[tag,s,t][endpoint+"_"+m]) for s in seeds])
                    q1,med,q3=np.quantile(a,[.25,.5,.75])
                    rr.update({endpoint+"_median":med,endpoint+"_q25":q1,endpoint+"_q75":q3})
                cell[tag]=rr
                summary.append(rr)
            levels=("primary","refined")
            ranks={e:sorted(arms,key=lambda tag:cell[tag][e+"_median"]) for e in levels}
            match=0
            for s in SEEDS:
                pair={e:sorted(ARMS,key=lambda tag:float(data[tag,s,t][e+"_"+m])) for e in levels}
                match+=pair["primary"]==pair["refined"]
            orders[t,m]={**ranks,"unchanged":ranks["primary"]==ranks["refined"],
                         "seeds_with_unchanged_order_among_three_A":match}
    save(out/"quadrature_all_seeds.csv",[data[k] for k in sorted(data)])
    save(out/"quadrature_all_summary.csv",summary)
    metadata=dict(rank=240,fresh_seeds=list(SEEDS),fixed_paths=2,random_paths=30,targets=list(TARGETS),
                  no_refit=True,rankings={f"{t}/{m}":r for (t,m),r in orders.items()},
                  primary_sobol=[32768,40101],refined_sobol=[65536,99101],workers=workers,blas_threads_per_worker=1,
                  blocksize=block,quadrature_check_sha256=old_meta["quadrature_check_sha256"],
                  files_sha256={f:sha(out/f) for f in ("quadrature_all_seeds.csv","quadrature_all_summary.csv")},
                  source_sha256=sha(Path(__file__)))
    (out/"quadrature_all_meta.json").write_text(json.dumps(metadata,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(metadata["rankings"],indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_linear_stage")
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--block",type=int,default=512)
    p.add_argument("--wait",type=int,default=900,help="maximum seconds to wait for each model group to be sealed")
    a=p.parse_args()
    main(a.output,a.block,a.workers,a.wait)
