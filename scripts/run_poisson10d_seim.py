"""Paired d=10, p=2 Poisson experiment with exact finite-pool greedy diagnostics.

Use the same finite pool and the same discretized LSQ problem for all selectors.
The continuous supporting law is uniform on [-1,1]^2, but finite-pool maxima
are not evidence about exact continuous maxima or the theorem's batch budget.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy import linalg as la
from scipy.linalg.blas import zgeru
from scipy.stats import qmc
from threadpoolctl import threadpool_limits

D, P = 10, 2
RHO, SPAN = .30, .28
TAU, PIVOT_MIN, SVD_RTOL = 1.05, 1e-13, 1e-12
SEEDS = tuple(range(101, 111))
WIDTHS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 60, 80)
ORACLE_STEPS = (8, 16, 24, 32, 40, 60, 80)
METHODS = (("full", None, False), ("rand32", 32, False), ("stage32", 32, True),
           ("rand128", 128, False), ("stage128", 128, True), ("rfm", 1, False))
TARGETS = ("rational_mixture", "sine_product")
POOL_N, SELECT_N, FIT_N, TEST_N = 2048, 1024, 8192, 32768
ROOT = Path(__file__).resolve().parents[1]


def sample(size, dim, seed):
    assert size > 0 and size & (size-1) == 0
    x = qmc.Sobol(d=dim, scramble=True, seed=seed).random_base2(size.bit_length()-1)
    assert np.all((x > 0) & (x < 1)), "Avoid endpoints for analytic ratio formulas."
    return x


def poles(t):
    j = np.arange(D)[:,None] + .5
    g = np.cos(np.pi*j*np.arange(1, P+1)/D)
    g /= np.abs(g).sum(axis=1,keepdims=True)
    return .5 + SPAN*(t@g.T) + 1j*RHO


def field(x, w, lap=False):
    """Tensor product with analytic -Laplace, at interior points only."""
    y = np.ones((len(x),len(w)),complex)
    d2 = np.zeros_like(y) if lap else None
    for j in range(x.shape[1]):
        a = x[:,j,None]
        z = a-w[None,:,j]
        b = 4*a*(1-a)
        y *= b/z
        if lap:
            d2 += -8/b - 2*(4-8*a)/(b*z) + 2/z**2
    return (y, -y*d2) if lap else y


def gradient(x, w, y, axis):
    a = x[:,axis,None]
    return y * ((1-2*a)/(a*(1-a)) - 1/(a-w[None,:,axis]))


def realcols(b):
    c = np.empty((len(b),2*b.shape[1]))
    c[:,::2] = b.real
    c[:,1::2] = b.imag
    return c


def truth(x, w, alpha, grad=False, target_lap=True):
    if target_lap:
        v,a = field(x,w,lap=True)
    else:
        v,a = field(x,w),None
    s = np.sin(np.pi*x)
    u = np.column_stack(((v@alpha).real, np.prod(s,axis=1)))
    f = None if a is None else np.column_stack(((a@alpha).real,D*np.pi**2*u[:,1]))
    derivatives = None
    if grad:
        derivatives = [np.column_stack(((gradient(x,w,v,j)@alpha).real,
                           u[:,1]*np.pi*np.cos(np.pi*x[:,j])/s[:,j])) for j in range(D)]
    return u,f,derivatives


def maxvol(q, h, ids):
    """Refactor after determinant-increasing single-point exchanges."""
    h = np.array(h,order="F",copy=True)
    ids = np.array(ids,copy=True)
    exchanges = 0
    while True:
        i,j = np.unravel_index(int(abs(h).argmax()),h.shape)
        if abs(h[i,j]) <= TAU:
            h = la.solve(q[ids].T, q.T, check_finite=False).T
            if abs(h).max()<=TAU*(1+1e-10):
                return h,ids,exchanges
            i,j = np.unravel_index(int(abs(h).argmax()),h.shape)
        v = h[:,j].copy()/h[i,j]
        row = h[i].copy()
        row[j] -= 1
        h = zgeru(-1,v,row,a=h,overwrite_a=1)
        ids[j] = i
        exchanges += 1
        if exchanges%24 == 0:
            h = np.array(la.solve(q[ids].T,q.T,check_finite=False).T,order="F")
        assert exchanges<2000


def choose(a, draws, method, oracle_steps, nmax, rng):
    name, batch, stage = method
    if name == "rfm":
        sel = rng.permutation(a.shape[1])[:nmax]
        return sel,np.empty(0,int),[],[]
    isfull = name=="full"
    h = np.empty((len(a),0),complex)
    q = np.empty((len(a),nmax),complex,order="F")
    if isfull:
        resid_full = a.copy(order="F")
    point_ids = np.empty(0,int)
    selected, history, snapshots = [],[],[]
    scores_so_far, draws_so_far, total_swaps = 0,0,0
    for k in range(1,nmax+1):
        if isfull:
            idx = np.arange(a.shape[1])
            resid = resid_full
            draws_so_far += len(idx)
        else:
            raw = draws[k-1,:batch]
            idx = np.unique(raw)
            resid = a[:,idx]
            if k>1:
                resid = resid-h@a[np.ix_(point_ids,idx)]
            draws_so_far += len(raw)
        scores_so_far += len(idx)
        score = abs(resid)
        if selected:
            score[:,np.isin(idx,selected)] = 0
        i,j = np.unravel_index(int(score.argmax()),score.shape)
        pivot = score[i,j]
        if not pivot>PIVOT_MIN:
            raise ArithmeticError(f"{name}: pivot stop {k}, abs pivot={pivot:.3e}")
        rid = int(idx[j])
        sig = None
        if k in oracle_steps:
            if isfull:
                sig = pivot
            else:
                rr = a-h@a[point_ids] if k>1 else a
                ss = np.max(abs(rr),axis=0)
                ss[selected] = 0
                sig = float(ss.max())
            if not pivot/sig <= 1+2e-6:
                raise ArithmeticError(f"oracle discrepancy {name}/{k}: {pivot/sig}")
        z = resid[:,j].copy()/resid[i,j]
        if k>1:
            z[point_ids] = 0
        q[:,k-1] = z
        h = np.column_stack((h-z[:,None]*h[i,:],z))
        point_ids = np.r_[point_ids,i]
        selected.append(rid)
        assert len(set(selected))==k and len(set(point_ids))==k
        if stage:
            h,point_ids,swaps = maxvol(q[:,:k],h,point_ids)
            assert abs(h).max()<=TAU*(1+1e-9)
        else:
            swaps = 0
        if isfull:
            # Interpolate the remaining columns by an incremental rank-one update.
            resid_full = zgeru(-1,z,resid_full[i].copy(),a=resid_full,overwrite_a=1)
        total_swaps += swaps
        history.append(dict(n=k,selected=rid,pivot_site=int(i),pivot=float(pivot),
                    pool_max_at_state=sig,pivot_ratio=None if sig is None else float(pivot/sig),
                    lambda_grid=float(abs(h).sum(axis=1).max()),hmax=float(abs(h).max()),
                    point_swaps=swaps,cumulative_swaps=total_swaps,
                    draws=draws_so_far,unique_scores=scores_so_far))
        snapshots.append(point_ids.copy())
    return np.array(selected),point_ids,history,snapshots


def fit(x,f,w,widths):
    a = realcols(field(x,w,lap=True)[1])
    scales = la.norm(a,axis=0)
    scaled = a/scales
    q,r = la.qr(scaled,mode="economic",check_finite=False)
    y = q.T@f
    coefs = np.zeros((len(scales),len(widths)*f.shape[1]))
    diag = []
    for j,n in enumerate(widths):
        p = 2*n
        c,_,rank,s = la.lstsq(r[:p,:p],y[:p],cond=SVD_RTOL,check_finite=False)
        c /= scales[:p,None]
        coefs[:p,2*j:2*j+2] = c
        e = la.norm(a[:,:p]@c-f,axis=0)/la.norm(f,axis=0)
        diag.append((rank,float(s[0]/s[-1]),e))
    return coefs,diag


def error(x,u,f,du,w,coefs):
    y,a = field(x,w,lap=True)
    k = coefs.shape[1]//2
    sq = lambda zz: np.sum(zz**2,axis=0)
    e0 = sq(realcols(y)@coefs-np.tile(u,(1,k)))
    rr = sq(realcols(a)@coefs-np.tile(f,(1,k)))
    v0 = sq(u)
    e1 = np.zeros_like(e0)
    v1 = np.zeros_like(v0)
    for j in range(D):
        e1 += sq(realcols(gradient(x,w,y,j))@coefs-np.tile(du[j],(1,k)))
        v1 += sq(du[j])
    return np.stack((np.sqrt(e0/np.tile(v0,k)),np.sqrt((e0+e1)/np.tile(v0+v1,k)),
                     np.sqrt(e1/np.tile(v1,k)),np.sqrt(rr/np.tile(sq(f),k))),axis=1)


def csv_write(p, rows):
    with p.open("w",encoding="utf-8",newline="") as out:
        wr = csv.DictWriter(out,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def seed_run(task):
    seed,out,smoke = task
    with threadpool_limits(limits=2):
        return compute(seed,out,smoke)


def compute(seed,out,smoke):
    widths = (1,4,8,12) if smoke else WIDTHS
    pool_n,sel_n,fit_n,test_n = (256,256,512,1024) if smoke else (POOL_N,SELECT_N,FIT_N,TEST_N)
    nmax = max(widths)
    pset = 2*sample(pool_n,P,10000+seed)-1
    wpool = poles(pset)
    sel_x = sample(sel_n,D,20000+seed)
    fit_x = sample(fit_n,D,30000+seed)
    test_x = sample(test_n,D,40000+seed)
    wref = poles(2*sample(64,P,50001)-1)
    a = np.random.default_rng(50101).normal(size=64)
    a /= la.norm(a,1)
    _,f_train,_ = truth(fit_x,wref,a)
    u_test,f_test,du_test = truth(test_x,wref,a,True)
    val = field(sel_x,wpool)
    val /= abs(val).max(axis=0)
    draws = np.random.default_rng(60000+seed).integers(0,pool_n,(nmax,128))
    raw, steps, data = [],[],dict(pool=pset,draws=draws,widths=widths)
    for method in METHODS:
        name = method[0]
        sel,_,traj,snap = choose(val,draws,method,ORACLE_STEPS,nmax,
                                   np.random.default_rng(70000+seed))
        data[name+"_ids"] = sel
        if snap:
            point_history = np.full((nmax,nmax),-1,int)
            for k,v in enumerate(snap): point_history[k,:len(v)] = v
            data[name+"_sites"] = point_history
        steps.extend(dict(seed=seed,method=name,**r) for r in traj)
        w = wpool[sel]
        C,diag = fit(fit_x,f_train,w,widths)
        E = error(test_x,u_test,f_test,du_test,w,C)
        data[name+"_coeffs"] = C
        assert np.isfinite(E).all()
        for j,n in enumerate(widths):
            r = traj[n-1] if traj else {}
            rank,cond,res = diag[j]
            for t,target in enumerate(TARGETS):
                e = E[2*j+t]
                raw.append(dict(seed=seed,method=name,target=target,n=n,nominal_real_dim=2*n,
                    numerical_rank=rank,scaled_lsq_cond=cond,relL2=e[0],relH1=e[1],relH1semi=e[2],
                    test_residual=e[3],fit_residual=res[t],draws=r.get("draws",n),
                    unique_scores=r.get("unique_scores",0),point_swaps=r.get("cumulative_swaps",0)))
        print(f"seed={seed} {name:8s} n={nmax:2d} | L2={E[-2,0]:.3e}/{E[-1,0]:.3e} "
              f" H1={E[-2,1]:.3e}/{E[-1,1]:.3e}",flush=True)
    csv_write(out/f"seed_{seed}_raw.csv",raw)
    csv_write(out/f"seed_{seed}_steps.csv",steps)
    np.savez_compressed(out/f"seed_{seed}.npz",**data)
    return raw,steps


def main(out,smoke,workers):
    out.mkdir(parents=True,exist_ok=False)
    seeds = (SEEDS[0],) if smoke else SEEDS
    args = [(s,out,smoke) for s in seeds]
    if workers==1:
        packs = [seed_run(a) for a in args]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            packs = list(ex.map(seed_run,args))
    csv_write(out/"raw.csv",[r for a,_ in packs for r in a])
    csv_write(out/"steps.csv",[r for _,a in packs for r in a])
    info = dict(d=D,p=P,rho=RHO,span=SPAN,tau=TAU,svd_rtol=SVD_RTOL,pivot_min=PIVOT_MIN,
          seeds=seeds,methods=METHODS,targets=TARGETS,smoke=smoke,oracle_steps=ORACLE_STEPS,
          widths=(1,4,8,12) if smoke else WIDTHS,finite_pool_size=256 if smoke else POOL_N,
          selection_points=256 if smoke else SELECT_N,lsq_points=512 if smoke else FIT_N,
          test_points=1024 if smoke else TEST_N,
          sampling="scrambled Sobol frozen pool per seed; uniform iid indices with replacement; "
          "deduplicate within each batch; stage and standard use same candidate-index stream",
          scoring="logical candidate residual scores. Oracle probes and shared full-pool cache are "
          "diagnostic/setup overhead, not included in scoring curves; not an end-to-end speed claim.",
          source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    (out/"protocol.json").write_text(json.dumps(info,indent=2),encoding="utf-8")


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_stage_seim")
    p.add_argument("--smoke",action="store_true")
    p.add_argument("--workers",type=int,default=3)
    a = p.parse_args()
    main(a.output,a.smoke,a.workers)
