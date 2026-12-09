"""Evaluate missing Table 6 ranks from sealed, previously selected atom paths.

No selection is rerun and no existing experiment file is overwritten.
The original strong-LSQ solve and analytic L2/full-H1 evaluator are imported.
Run before rendering/recompiling the manuscript.
"""
from __future__ import annotations
import os
for name in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits
from run_poisson10d_10param import (D, ROOT, GRID_SEED, FIT_N, TEST_N, TARGETS,
    poles10, sobol, reference, truth, fit, error)

PRIMARY=ROOT/"results/poisson10d_linear_stage"
DEST=PRIMARY/"table6_step20"
REQUESTED=tuple(range(20,241,20))
MISSING=(20,140,180,220)
CONTROL=(40,240)
EVAL_RANKS=tuple(sorted((*MISSING,*CONTROL)))
FIXED=("tensor2","tensor3")
ARMS=("linear_A0p5","linear_A2","linear_A8")
SEEDS=tuple(range(101,111))
FIELDS=("relL2","relH1","relH1semi","test_residual","fit_residual")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        return list(csv.DictReader(stream))


def write(p,rows):
    with p.open("w",encoding="utf-8",newline="") as stream:
        w=csv.DictWriter(stream,fieldnames=rows[0]); w.writeheader(); w.writerows(rows)


def seal(p):
    return json.loads(p.read_text(encoding="utf-8"))


_CACHE=None
def designs():
    global _CACHE
    if _CACHE is None:
        xf=sobol(FIT_N,D,30000+GRID_SEED)
        xt=sobol(TEST_N,D,40000+GRID_SEED)
        t,a=reference()
        _,f,_=truth(xf,poles10(t),a)
        u,ft,du=truth(xt,poles10(t),a,True)
        _CACHE=xf,xt,f,u,ft,du
    return _CACHE


def task(job):
    method,seed,out=job
    key=f"{method}_{seed}"
    dest=out/(key+"_raw.csv")
    cp=out/(key+".npz")
    marker=out/(key+".done.json")
    folder=PRIMARY/"fixed" if method in FIXED else PRIMARY
    source=folder/(key+".npz")
    records_file=folder/("raw.csv" if method in FIXED else key+"_raw.csv")
    evidence=seal(folder/("audit.json" if method in FIXED else key+".done.json"))
    assert evidence["sha256"][source.name]==sha(source)
    assert evidence["sha256"][records_file.name]==sha(records_file)
    if marker.exists():
        saved=seal(marker)
        assert saved["source_checkpoint_sha256"]==sha(source)
        assert saved["source_script_sha256"]==sha(Path(__file__))
        for p in (cp,dest):
            assert saved["sha256"][p.name]==sha(p)
        return read(dest)
    original={(int(r["n"]),r["target"]):r for r in read(records_file) if r["method"]==method}
    with np.load(source) as z:
        params=z["data" if method in FIXED else "params"].copy()
    assert params.shape==(240,10)
    with threadpool_limits(limits=1):
        xf,xt,f,u,ft,du=designs()
        w=poles10(params)
        C,diags=fit(xf,f,w,EVAL_RANKS)
        errors=error(xt,u,ft,du,w,C)
    rows=[]
    control_max=0.
    for j,n in enumerate(EVAL_RANKS):
        rank,condition,fr=diags[j]
        for i,target in enumerate(TARGETS):
            e=errors[2*j+i]
            assert np.isfinite(e).all() and (e>0).all()
            values=dict(relL2=e[0],relH1=e[1],relH1semi=e[2],test_residual=e[3],fit_residual=fr[i])
            if n in CONTROL:
                old=original[n,target]
                for name in FIELDS:
                    rel=abs(values[name]/float(old[name])-1)
                    assert rel<2e-8,(method,seed,n,name,rel)
                    control_max=max(control_max,rel)
            rows.append(dict(method=method,seed=seed,target=target,n=n,real_directions=2*n,
                             **values,rank=rank,scaled_condition=condition,
                             source_checkpoint_sha256=sha(source),
                             provenance="overlap_control" if n in CONTROL else "newly_evaluated"))
    np.savez_compressed(cp,params=params,coefficients=C,ranks=EVAL_RANKS)
    write(dest,rows)
    marker.write_text(json.dumps(dict(source_checkpoint_sha256=sha(source),
        source_script_sha256=sha(Path(__file__)),source_checkpoint=str(source),
        no_selection_rerun=True,control_max_relative_difference=control_max,
        sha256={p.name:sha(p) for p in (cp,dest)}),indent=2),encoding="utf-8")
    print(f"{key}: 4 missing ranks + 2 controls evaluated; max control difference={control_max:.2e}",
          flush=True)
    return rows


def report(out,new):
    old=read(PRIMARY/"comparison_raw.csv")
    wanted={(r["method"],int(r["seed"]),r["target"],int(r["n"])):r
            for r in old if int(r["n"]) in REQUESTED}
    for r in new:
        if int(r["n"]) in MISSING:
            k=r["method"],int(r["seed"]),r["target"],int(r["n"])
            assert k not in wanted
            wanted[k]=r
    assert len(wanted)==32*len(REQUESTED)*2
    columns=("method","seed","target","n","real_directions",*FIELDS,"rank","scaled_condition")
    write(out/"comparison_raw.csv",[{c:r[c] for c in columns} for r in wanted.values()])
    summary=[]
    for target in TARGETS:
        for n in REQUESTED:
            for m in (*FIXED,*ARMS):
                seeds=(0,) if m in FIXED else SEEDS
                rows=[wanted[m,s,target,n] for s in seeds]
                entry=dict(method=m,target=target,n=n,seeds=len(seeds))
                for name in ("relL2","relH1"):
                    v=np.array([float(r[name]) for r in rows])
                    q=np.quantile(v,(.25,.5,.75))
                    entry.update({name+"_median":q[1],name+"_q25":q[0],
                                  name+"_q75":q[2],name+"_mean":v.mean(),
                                  name+"_std":v.std(ddof=1) if len(v)>1 else ""})
                summary.append(entry)
    write(out/"summary.csv",summary)
    lookup={(r["method"],r["target"],r["n"]):r for r in summary}
    methods=(*FIXED,*ARMS)
    lines=[]
    for n in REQUESTED:
        values=[lookup[m,"rational_mixture",n][norm+"_median"]
                for norm in ("relL2","relH1") for m in methods]
        lines.append(" & ".join([str(n)]+[f"{x:.5f}" for x in values])+r" \\")
    (out/"table_rows.tex").write_text("\n".join(lines)+"\n",encoding="utf-8")
    sig={f:sha(Path(__file__).with_name(f)) for f in
         ("run_poisson10d_seim.py","run_poisson10d_10param.py")}
    primary=seal(PRIMARY/"protocol.json")
    assert all(sig[f]==primary["source_sha256"][f] for f in sig)
    markers=[seal(p) for p in sorted(out.glob("*.done.json"))]
    proof=dict(complete_verified=True,requested_ranks=REQUESTED,
               newly_evaluated_ranks=MISSING,overlap_control_ranks=CONTROL,
               models=32,new_or_control_records=len(new),table_records=len(wanted),
               control_max_relative_difference=max(p["control_max_relative_difference"] for p in markers),
               no_selection_rerun=True,fit_points=FIT_N,test_points=TEST_N,
               design_seeds=[30101,40101],source_sha256=sig,
               script_sha256=sha(Path(__file__)),
               sources={f"{p['source_checkpoint']}":p["source_checkpoint_sha256"] for p in markers},
               sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".tex")})
    (out/"audit.json").write_text(json.dumps(proof,indent=2),encoding="utf-8")
    print("COMPLETE",len(wanted),"rows;",len(summary),"summaries; controls verified",flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=DEST)
    parser.add_argument("--workers",type=int,default=2)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(m,0,args.output) for m in FIXED]+[(m,s,args.output) for s in SEEDS for m in ARMS]
    if args.workers==1:
        rows=[r for job in jobs for r in task(job)]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows=[r for result in pool.map(task,jobs) for r in result]
    report(args.output,rows)


if __name__=="__main__":
    main()
