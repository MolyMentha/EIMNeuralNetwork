"""Thm 3.5: fixed d=p=10 Poisson protocol, independent N_k=ceil(A*k) pools.

The two target columns share one selected space. Candidate RNG streams are
paired across A but independently seeded at each (seed, k); there is no batch
floor, no oracle evaluation and no adaptive search of A.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from math import ceil
from pathlib import Path
import numpy as np
import torch
from scipy import linalg as la
from threadpoolctl import threadpool_limits

from run_poisson10d_10param import (
    D, P, RHO, SPAN, GRID_SEED, TAU, TARGETS, SELECT_N, FIT_N, TEST_N,
    SEEDS, ROOT, sobol, poles10, matrix, fit, error, reference, truth, maxvol,
    csv_write, sha,
)
from run_poisson10d_large_stage import RANKS, CHECKS, gpu_values, replay_batch, read

SLOPES = {"linear_A0p5":0.5, "linear_A2":2., "linear_A8":8.}


def choose(x,seed,label,ranks):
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
        size=ceil(SLOPES[label]*k)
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
        if k==nmax:
            print(f"{label} seed={seed} k={k}: pivot={peak:.3e}, lambda={trace[-1]['lambda_grid']:.2f}, "
                  f"swaps={swaps}",flush=True)
    memory=torch.cuda.max_memory_allocated()
    return params,sites,trace,memory


def run_one(seed,label,ranks,out,smoke):
    ns,nf,nt=(256,512,1024) if smoke else (SELECT_N,FIT_N,TEST_N)
    x=sobol(ns,D,20000+GRID_SEED)
    t,sites,trace,mem=choose(x,seed,label,ranks)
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


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_linear_stage")
    parser.add_argument("--smoke",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    out,smoke=args.output,args.smoke
    seeds,ranks=((101,),(1,4,8,12)) if smoke else (SEEDS,RANKS)
    if not torch.cuda.is_available():
        raise RuntimeError("The frozen scoring backend requires a CUDA device.")
    src=Path(__file__).parent
    files=(Path(__file__).name,"run_poisson10d_large_stage.py","run_poisson10d_10param.py","run_poisson10d_seim.py","run_poisson10d_large_stage_fixed.py")
    ns,nf,nt=(256,512,1024) if smoke else (SELECT_N,FIT_N,TEST_N)
    protocol=dict(mode="smoke" if smoke else "full",d=D,p=P,seeds=list(seeds),ranks=list(ranks),
        targets=list(TARGETS),tau=TAU,rho=RHO,span=SPAN,A_by_method=SLOPES,
        selection_points=ns,fit_points=nf,test_points=nt,spatial_seed=GRID_SEED,
        spatial_grid_seeds=[20101,30101,40101],
        selector="complex128 grid-normalized product Cauchy; per-stage maxvol check",
        budget="ceil(A*k) from stage 1; fresh conditional iid uniform on [-1,1]^10",
        per_step_seed="SeedSequence([20261206,seed,k]); candidate prefixes paired across A",
        first_step="first normalized atom (exact tie)",
        fixed="full standard EIM, exhaustive fixed tensor2/tensor3, no point exchanges",
        fit="same scaled strong LSQ with QR and rank-revealing least squares, cutoff 1e-12",
        errors="relative L2, full H1 via analytic first derivatives; test Sobol design",
        source_sha256={f:sha(src/f) for f in files},device=torch.cuda.get_device_name(),
        numpy=np.__version__,torch=str(torch.__version__))
    out.mkdir(exist_ok=True,parents=True)
    pp=out/"protocol.json"
    if args.resume:
        if json.loads(pp.read_text(encoding="utf-8"))!=protocol:
            raise RuntimeError("resume protocol mismatch")
    else:
        if any(f.name!="fixed" for f in out.iterdir()):
            raise FileExistsError("Use a new directory, or --resume with identical protocol")
        with pp.open("x",encoding="utf-8") as f:
            json.dump(protocol,f,indent=2)
    raw,trace=[],[]
    for seed in seeds:
        for label in SLOPES:
            key=f"{label}_{seed}"
            done=out/f"{key}.done.json"
            if done.exists():
                for fname,h in json.loads(done.read_text(encoding="utf-8"))["sha256"].items():
                    if sha(out/fname)!=h: raise ValueError(f"{fname}: nonmatching hash")
            else:
                run_one(seed,label,ranks,out,smoke)
            raw.extend(read(out/f"{key}_raw.csv"))
            trace.extend(read(out/f"{key}_steps.csv"))
    csv_write(out/"raw.csv",raw)
    csv_write(out/"steps.csv",trace)
    print(f"Finished {len(raw)} fresh accuracy rows and {len(trace)} stage checks.",flush=True)


if __name__=="__main__":
    with threadpool_limits(limits=3),torch.no_grad():
        main()

