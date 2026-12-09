"""Fully ten-dimensional parameter box: tensor-grid EIM vs fresh Stage-S-EIM."""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import psutil
from scipy import linalg as la
from scipy.linalg.blas import zgeru
from threadpoolctl import threadpool_limits

from run_poisson10d_seim import (D,ROOT,TAU,RHO,SPAN,PIVOT_MIN,SVD_RTOL,SEEDS,WIDTHS,
    TARGETS,SELECT_N,FIT_N,TEST_N,field,truth,fit,error,maxvol,csv_write)

P = D
GRID_SEED = 101
STAGE = "fresh_stage"
TENSORS = ("tensor2","tensor3")
BLOCK = 2048


def sobol(n,d,seed):
    from scipy.stats import qmc
    assert n>0 and (n&(n-1))==0
    return qmc.Sobol(d=d,scramble=True,seed=seed).random_base2(int(n).bit_length()-1)


def poles10(t):
    t=np.asarray(t)
    assert t.ndim==2 and t.shape[1]==P
    # Injective diagonal map: one independent real parameter per coordinate.
    return .5+SPAN*t+1j*RHO


def tensor_param(m):
    return np.array(list(itertools.product(np.linspace(-1,1,m),repeat=P)),dtype=float)


def matrix(x,t):
    a=field(x,poles10(t))
    a/=abs(a).max(axis=0)
    return a


def tensor_select(x,t,nmax):
    npt=len(x)
    R=np.empty((npt,len(t)),complex,order="F")
    for a in range(0,len(t),BLOCK):
        sl=slice(a,min(a+BLOCK,len(t)))
        R[:,sl]=matrix(x,t[sl])
    nodes=np.full((nmax,nmax),-1,int)
    H=np.empty((npt,0),complex)
    ids=[]
    trace=[]
    for k in range(1,nmax+1):
        peak=-1.
        for l in range(0,len(t),BLOCK):
            part=abs(R[:,l:l+BLOCK])
            flat=int(np.argmax(part))
            if part.flat[flat]>peak:
                ii,jj=np.unravel_index(flat,part.shape)
                peak,i,j=float(part[ii,jj]),int(ii),int(jj+l)
        assert peak>PIVOT_MIN and j not in ids and i not in nodes[k-2,:k-1]
        ids.append(j)
        z=R[:,j].copy()/R[i,j]
        if k>1:
            p=nodes[k-2,:k-1]
            z[p]=0
            nodes[k-1,:k-1]=p
        nodes[k-1,k-1]=i
        H=np.column_stack((H-z[:,None]*H[i],z))
        R=zgeru(-1,z,R[i].copy(),a=R,overwrite_a=1)
        R[:,j]=0
        trace.append(dict(n=k,chosen_index=j,pivot_index=i,pivot=peak,
          batch=len(t),candidate_scores=k*len(t),stage_checked=False,
          swaps=0,cumulative_swaps=0,hmax=float(abs(H).max()),
          lambda_grid=float(abs(H).sum(axis=1).max())))
    return t[ids],nodes,trace,np.array(ids)


def fresh_select(x,seed,nmax):
    rng=np.random.default_rng(91000+seed)
    q=np.empty((len(x),nmax),complex,order="F")
    h=np.empty((len(x),0),complex)
    p=np.empty(0,int)
    nodes=np.full((nmax,nmax),-1,int)
    cand,sel,trace=[],[],[]
    used=swaps=0
    for k in range(1,nmax+1):
        t=rng.uniform(-1,1,(max(32,2*k),P))
        v=matrix(x,t)
        r=v-h@v[p] if k>1 else v
        i,j=np.unravel_index(abs(r).argmax(),r.shape)
        peak=float(abs(r[i,j]))
        assert peak>PIVOT_MIN and i not in p
        z=r[:,j].copy()/r[i,j]
        z[p]=0
        q[:,k-1]=z
        h=np.column_stack((h-z[:,None]*h[i,:],z))
        h,p,s=maxvol(q[:,:k],h,np.r_[p,i])
        assert abs(h).max()<=TAU*(1+1e-9)
        nodes[k-1,:k]=p
        used+=len(t)
        swaps+=s
        cand.append(t)
        sel.append(t[j])
        trace.append(dict(n=k,chosen_index=int(j),pivot_index=int(i),pivot=peak,batch=len(t),
          candidate_scores=used,stage_checked=True,swaps=s,cumulative_swaps=swaps,
          hmax=float(abs(h).max()),lambda_grid=float(abs(h).sum(axis=1).max())))
    return np.array(sel),nodes,trace,np.concatenate(cand)


def reference():
    t=2*sobol(64,P,50001)-1
    a=np.random.default_rng(50101).normal(size=len(t))
    a/=la.norm(a,1)
    return t,a


def run(item):
    m,seed,out,widths,ns,nf,nt=item
    key=f"{m}_{seed}"
    nsmax=max(widths)
    x=sobol(ns,D,20000+GRID_SEED)
    with threadpool_limits(limits=2):
        if m==STAGE:
            t,nodes,trace,aux=fresh_select(x,seed,nsmax)
        else:
            dictionary=np.load(out/f"{m}_dictionary.npy")
            t,nodes,trace,aux=tensor_select(x,dictionary,nsmax)
        mem=psutil.Process().memory_info()
        w=poles10(t)
        hidden,a=reference()
        xf,xt=sobol(nf,D,30000+GRID_SEED),sobol(nt,D,40000+GRID_SEED)
        _,f,_=truth(xf,poles10(hidden),a)
        u,ft,g=truth(xt,poles10(hidden),a,True)
        C,diag=fit(xf,f,w,widths)
        E=error(xt,u,ft,g,w,C)
    rows=[]
    for j,n in enumerate(widths):
        rank,cond,fr=diag[j]
        for k,name in enumerate(TARGETS):
            e=E[2*j+k]
            rows.append(dict(method=m,seed=seed,target=name,n=n,real_directions=2*n,
                       relL2=e[0],relH1=e[1],relH1semi=e[2],test_residual=e[3],
                       fit_residual=fr[k],rank=rank,scaled_condition=cond,
                       candidate_scores=trace[n-1]["candidate_scores"]))
    np.savez_compressed(out/f"{key}.npz",data=t,nodes=nodes,aux=aux,coefficients=C)
    trace=[dict(method=m,seed=seed,**r) for r in trace]
    footprint=dict(method=m,seed=seed,sole_complex_value_block_bytes=16*ns*max(r["batch"] for r in trace),
          process_peak_selection_rss_bytes=int(getattr(mem,"peak_wset",0)))
    print(f"{key}: n={nsmax}, rational errors {E[-2,0]:.4e}/{E[-2,1]:.4e}, "
          f"sine errors {E[-1,0]:.4e}/{E[-1,1]:.4e}, "
          f"peak selection {footprint['process_peak_selection_rss_bytes']/2**20:.1f} MiB",flush=True)
    return rows,trace,footprint


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def audit(out,raw,steps,tensors,seeds,widths,ns):
    nmax=max(widths)
    R={(r["method"],r["seed"],r["target"],r["n"]):r for r in raw}
    S={(r["method"],r["seed"],r["n"]):r for r in steps}
    keys=[(m,0) for m in tensors]+[(STAGE,s) for s in seeds]
    assert len(raw)==len(R)==len(keys)*len(widths)*len(TARGETS)
    assert len(steps)==len(S)==len(keys)*nmax
    x=sobol(ns,D,20000+GRID_SEED)
    hidden,a=reference()
    direct=0
    fixed_pts=set()
    for m in tensors:
        t=np.load(out/f"{m}_dictionary.npy")
        np.testing.assert_array_equal(t,tensor_param(int(m[-1])))
        fixed_pts.update(map(tuple,t))
    assert not fixed_pts.intersection(map(tuple,hidden))
    for m,seed in keys:
        with np.load(out/f"{m}_{seed}.npz") as z:
            selected,aux,nodes,C=[z[k] for k in ("data","aux","nodes","coefficients")]
            assert selected.shape==(nmax,P) and np.all(abs(selected)<=1)
            assert C.shape==(2*nmax,2*len(widths)) and np.isfinite(C).all()
            assert len(np.unique(selected,axis=0))==nmax
            if m==STAGE:
                assert len(aux)==len(np.unique(aux,axis=0))
                assert not fixed_pts.intersection(map(tuple,aux))
                assert not set(map(tuple,hidden)).intersection(map(tuple,aux))
                rng=np.random.default_rng(91000+seed)
            else:
                t=np.load(out/f"{m}_dictionary.npy")
                np.testing.assert_array_equal(t[aux],selected)
            count=0
            for k in range(1,nmax+1):
                r=S[m,seed,k]
                assert np.unique(nodes[k-1,:k]).size==k and r["pivot"]>0
                if m==STAGE:
                    b=aux[count:count+r["batch"]]
                    np.testing.assert_array_equal(b,rng.uniform(-1,1,b.shape))
                    np.testing.assert_array_equal(b[r["chosen_index"]],selected[k-1])
                    assert r["stage_checked"] and r["hmax"]<=TAU*(1+1e-9)
                    if k<=12:
                        v=matrix(x,b)
                        if k>1:
                            J=matrix(x,selected[:k-1]); q=nodes[k-2,:k-1]
                            v-=J@la.solve(J[q],v[q],check_finite=False)
                        i,j=np.unravel_index(abs(v).argmax(),v.shape)
                        assert (i,j)==(r["pivot_index"],r["chosen_index"])
                        np.testing.assert_allclose(abs(v[i,j]),r["pivot"],rtol=1e-8)
                        direct+=1
                else:
                    assert not r["stage_checked"] and aux[k-1]==r["chosen_index"]
                count+=r["batch"]
                assert count==r["candidate_scores"]
            for n in widths:
                for target in TARGETS:
                    r=R[m,seed,target,n]
                    assert r["real_directions"]==2*n and 0<r["rank"]<=2*n
                    assert all(np.isfinite(r[k]) and r[k]>0 for k in ("relL2","relH1","relH1semi"))
    return dict(complete_verified=True,raw_rows=len(raw),step_rows=len(steps),
        fresh_stage_checks=sum(r["stage_checked"] for r in steps),
        independent_raw_atom_stage_checks=direct,
        max_stage_cardinal_amplitude=max(r["hmax"] for r in steps if r["stage_checked"]),
        sha256={q.name:sha(q) for q in (out/"raw.csv",out/"steps.csv",out/"memory.csv",
                 out/"protocol.json",*sorted(out.glob("*.np[yz]")))})


def main(out,workers,smoke):
    out.mkdir(parents=True,exist_ok=False)
    tensors=("tensor2",) if smoke else TENSORS
    seeds=(SEEDS[0],) if smoke else SEEDS
    widths=(1,4,8,12) if smoke else WIDTHS
    ns,nf,nt=(256,512,1024) if smoke else (SELECT_N,FIT_N,TEST_N)
    for m in tensors:
        np.save(out/f"{m}_dictionary.npy",tensor_param(int(m[-1])))
    protocol=dict(d=D,p=P,pole_map="0.5 + 0.28 * t_j + 0.30i per coordinate",
        block_size=BLOCK,selection_points=ns,fit_points=nf,test_points=nt,spatial_seed=GRID_SEED,
        stopping_threshold=PIVOT_MIN,lsq_cutoff=SVD_RTOL,tau=TAU,fixed_tensor_resolutions=[int(m[-1]) for m in tensors],
        fresh_seeds=seeds,targets=TARGETS,n_list=widths,fresh_draws="iid U([-1,1]^10), max(32,2*k) per round",
        rss="process peak working set on Windows, sampled immediately after selection; includes startup overhead",
        notes="No continuous sufficient batch-size claim. Fixed standards are deterministic given grids.",
        source_sha256=sha(Path(__file__)),shared_core_sha256=sha(Path(__file__).with_name("run_poisson10d_seim.py")))
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2),encoding="utf-8")
    key=[(m,0) for m in tensors]+[(STAGE,s) for s in seeds]
    args=[(m,s,out,widths,ns,nf,nt) for m,s in key]
    with ProcessPoolExecutor(max_workers=workers,max_tasks_per_child=1) as ex:
        packages=list(ex.map(run,args))
    rows=[r for a,_,_ in packages for r in a]
    steps=[r for _,a,_ in packages for r in a]
    csv_write(out/"raw.csv",rows)
    csv_write(out/"steps.csv",steps)
    csv_write(out/"memory.csv",[a for _,_,a in packages])
    with threadpool_limits(limits=2):
        evidence=audit(out,rows,steps,tensors,seeds,widths,ns)
    (out/"audit.json").write_text(json.dumps(evidence,indent=2),encoding="utf-8")
    print(f"Complete: {len(rows)} accuracy records, {evidence['fresh_stage_checks']} stabilization checks.",
          flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_10param")
    p.add_argument("--workers",type=int,default=3)
    p.add_argument("--smoke",action="store_true")
    a=p.parse_args()
    main(a.output,a.workers,a.smoke)
