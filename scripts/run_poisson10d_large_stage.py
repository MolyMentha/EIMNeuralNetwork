"""d=p=10 Stage-S-EIM budget extension; GPU complex128 batch scores."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from scipy import linalg as la
from threadpoolctl import threadpool_limits

from run_poisson10d_10param import (
    D,P,RHO,SPAN,GRID_SEED,TAU,TARGETS,SELECT_N,FIT_N,TEST_N,SEEDS,WIDTHS,ROOT,
    sobol,poles10,matrix,fit,error,reference,truth,maxvol,csv_write,sha
)

NMAX=240
LARGE=8192
RANKS=WIDTHS+(100,120,160,200,240)
SMALL_NAME="extended_small_batch"
LARGE_NAME="large_batch"
MODES=(LARGE_NAME,SMALL_NAME)
CHECKS=(1,2,5,40,80,120,160,200,240)
BASE=ROOT/"results/poisson10d_10param"


def replay_batch(seed,k,n):
    # Each step uses a separate stream. The smaller batch is a prefix of
    # the larger batch at the same (seed,k), independently of prior choices.
    return np.random.default_rng(np.random.SeedSequence([20261206,seed,k])).uniform(-1,1,(n,P))


def gpu_values(x,t):
    """Complex128 GPU values, normalized by the same grid maximum."""
    z=torch.as_tensor(poles10(t),device=x.device)
    y=torch.ones((len(x),len(z)),dtype=torch.complex128,device=x.device)
    for j in range(D):
        a=x[:,j,None]
        y.mul_(4*a*(1-a)/(a-z[:,j]))
    y.div_(torch.abs(y).amax(dim=0))
    return y


def choose(x,seed,label,ranks,large):
    nmax=max(ranks)
    xg=torch.from_numpy(x).to("cuda")
    Q=np.empty((len(x),nmax),complex,order="F")
    H=np.empty((len(x),0),complex)
    p=np.empty(0,int)
    params=np.empty((nmax,P))
    sites=np.full((nmax,nmax),-1,int)
    trace=[]
    total,swaps=0,0
    torch.cuda.reset_peak_memory_stats()
    for k in range(1,nmax+1):
        size=large if label==LARGE_NAME else max(32,2*k)
        batch=replay_batch(seed,k,size)
        v=gpu_values(xg,batch)
        if k>1:
            pg=torch.as_tensor(p,device="cuda")
            Hg=torch.as_tensor(np.ascontiguousarray(H),device="cuda")
            v.sub_(Hg@v[pg])
        # At step one every candidate has norm one by definition: select
        # its first column exactly instead of letting rounding break ties.
        if k==1:
            j=0
            i=int(torch.abs(v[:,j]).argmax().item())
        else:
            i,j=divmod(int(torch.abs(v).argmax().item()),size)
        r=v[:,j].cpu().numpy()
        peak=float(abs(r[i]))
        assert peak>1e-13 and i not in p, (label,seed,k,peak)
        cpu_defect=None
        if k in CHECKS:
            # Deliberately score a subset including the selected column
            # with the original double-precision CPU implementation.
            ids=np.unique(np.r_[j,np.linspace(0,size-1,min(48,size),dtype=int)])
            cv=matrix(x,batch[ids])
            if k>1:
                cv-=H@cv[p]
            cj=int(np.searchsorted(ids,j))
            cpu_defect=float(la.norm(r-cv[:,cj],np.inf)/peak)
            assert cpu_defect<4e-8
            assert abs(cv).max()/peak<=1+4e-8
        del v
        if k>1: del pg,Hg
        z=r/r[i]
        z[p]=0
        Q[:,k-1]=z
        H=np.column_stack((H-z[:,None]*H[i],z))
        H,p,s=maxvol(Q[:,:k],H,np.r_[p,i])
        params[k-1]=batch[j]
        sites[k-1,:k]=p
        assert abs(H).max()<=TAU*(1+1e-9) and np.unique(p).size==k
        total+=size
        swaps+=s
        trace.append(dict(seed=seed,method=label,n=k,batch_size=size,
          batch_sha256=hashlib.sha256(batch.tobytes()).hexdigest(),
          winning_index=j,pivot_site=i,pivot=peak,lambda_grid=float(abs(H).sum(axis=1).max()),
          hmax=float(abs(H).max()),stage_checked=True,swaps=s,cumulative_swaps=swaps,
          cumulative_scores=total,cpu_probe_relative_defect=cpu_defect))
        if k in (80,160,nmax):
            print(f"{label} seed={seed} k={k}: pivot={peak:.3e}, lambda={trace[-1]['lambda_grid']:.2f}, "
                  f"swaps={swaps}",flush=True)
    memory=torch.cuda.max_memory_allocated()
    return params,sites,trace,memory


def run_one(seed,label,ranks,large,out,smoke):
    ns,nf,nt=(256,512,1024) if smoke else (SELECT_N,FIT_N,TEST_N)
    x=sobol(ns,D,20000+GRID_SEED)
    t,sites,trace,mem=choose(x,seed,label,ranks,large)
    h,a=reference()
    w=poles10(t)
    xf,xt=sobol(nf,D,30000+GRID_SEED),sobol(nt,D,40000+GRID_SEED)
    _,f,_=truth(xf,poles10(h),a)
    u,ft,g=truth(xt,poles10(h),a,True)
    C,diag=fit(xf,f,w,ranks)
    E=error(xt,u,ft,g,w,C)
    rows=[]
    for j,n in enumerate(ranks):
        rank,cond,fr=diag[j]
        for i,tgt in enumerate(TARGETS):
            e=E[2*j+i]
            assert np.isfinite(e).all() and min(e[:3])>0
            rows.append(dict(method=label,seed=seed,target=tgt,n=n,real_directions=2*n,
                relL2=e[0],relH1=e[1],relH1semi=e[2],test_residual=e[3],fit_residual=fr[i],
                rank=rank,scaled_condition=cond,candidate_scores=trace[n-1]["cumulative_scores"],
                gpu_selection_peak_tensor_bytes=mem))
    key=f"{label}_{seed}"
    csv_write(out/f"{key}_raw.csv",rows)
    csv_write(out/f"{key}_steps.csv",trace)
    np.savez_compressed(out/f"{key}.npz",params=t,sites=sites,coefficients=C)
    verification=dict(seed=seed,mode=label,sha256={f:sha(out/f) for f in
                                 (f"{key}_raw.csv",f"{key}_steps.csv",f"{key}.npz")})
    (out/f"{key}.done.json").write_text(json.dumps(verification,indent=2),encoding="utf-8")
    print(f"{key} evaluated: n={ranks[-1]}, rational {E[-2,0]:.4e}/{E[-2,1]:.4e}, "
          f"sine {E[-1,0]:.4e}/{E[-1,1]:.4e}",flush=True)


def read(p):
    with p.open(newline="",encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main(out,resume,smoke):
    assert torch.cuda.is_available(), "A CUDA device is required by this runner."
    seeds,ranks,large=((101,),(1,4,8,12),128) if smoke else (SEEDS,RANKS,LARGE)
    protocol=dict(d=D,p=P,rho=RHO,span=SPAN,tau=TAU,mode="smoke" if smoke else "full",
        seeds=list(seeds),ranks=list(ranks),modes=list(MODES),large_batch=large,
        small_batch="max(32,2*k)",per_step_seed="SeedSequence([20261206,seed,k])",
        selector="fresh iid uniforms, candidate-and-residual scoring in GPU complex128; "
                 "CPU complex128 point exchanges in every updated space",
        first_step="All dictionary atoms have norm one after normalization; pick the first.",
        baseline_audit_sha256=sha(BASE/"audit.json"),core_10p_sha256=
          sha(Path(__file__).with_name("run_poisson10d_10param.py")),
        core_eim_sha256=sha(Path(__file__).with_name("run_poisson10d_seim.py")),
        source_sha256=sha(Path(__file__)),device=torch.cuda.get_device_name(),
        numpy=np.__version__,torch=str(torch.__version__))
    if resume:
        assert json.loads((out/"protocol.json").read_text(encoding="utf-8"))==protocol
    else:
        out.mkdir(parents=True,exist_ok=False)
        (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    for s in seeds:
        # The larger requested arm starts first for every seed.
        for label in MODES:
            key=f"{label}_{s}"
            done=out/f"{key}.done.json"
            if done.exists():
                for p,h in json.loads(done.read_text(encoding="utf-8"))["sha256"].items():
                    assert sha(out/p)==h
                continue
            run_one(s,label,ranks,large,out,smoke)
    raw,trace=[],[]
    for s in seeds:
        for label in MODES:
            key=f"{label}_{s}"
            raw.extend(read(out/f"{key}_raw.csv"))
            trace.extend(read(out/f"{key}_steps.csv"))
    csv_write(out/"raw.csv",raw)
    csv_write(out/"steps.csv",trace)
    print(f"Complete: {len(raw)} accuracy rows, {len(trace)} stage checks.",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_large_stage")
    p.add_argument("--resume",action="store_true")
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    with threadpool_limits(limits=3),torch.no_grad():
        main(a.output,a.resume,a.smoke)
