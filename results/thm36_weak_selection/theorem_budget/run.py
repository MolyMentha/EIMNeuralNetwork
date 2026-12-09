"""Direct execution of both budget prescriptions of Thm. 3.6, not a grid proxy.

Parameters and physical domain are both [0,1].  Piecewise-affine construction
gives the exact suprema, interpolation operators, stopping and all conditionals.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from decimal import Decimal, localcontext
from fractions import Fraction as F
from functools import lru_cache
from math import ceil, factorial, prod, sqrt
from pathlib import Path
import gzip
import hashlib
import json
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
RANK = 6
TAU = F(21,20)
ZETA = F(1,20)
THETAS = (F(4,5),F(9,10))
ARMS = ("eighth", "quarter", "eq_3_13", "a_priori_eq_3_13")
REPEATS = 1600
ROOT_SEED = 36471313
WIDTH = F(1,14)
LIPSCHITZ = F(14)
CENTERS = tuple(F(j,6) for j in range(RANK))
SCALES = (F(1), F(82,100), F(65,100), F(52,100), F(40,100), F(31,100))
LOG_UP = F(4787492,10**6)
LOG_LOW = F(4787491,10**6)
assert sum(LOG_UP**i / factorial(i) for i in range(41)) > RANK/ZETA
last_term = LOG_LOW**41/factorial(41)
assert sum(LOG_LOW**i/factorial(i) for i in range(41))+last_term/(1-LOG_LOW/42) < RANK/ZETA

# Rows are spatial knots 0,1/6,...,1, corresponding to I1,I2,...,I6,I0.
# This tie order makes the initial two-column EIM instability reproducible.
PEAKS = tuple(tuple(SCALES[j] * (1 if i==j or i==RANK else -1 if j<i else 0)
                    for j in range(RANK)) for i in range(RANK+1))
DET_PEAK_COORDS = prod(SCALES)
SUPPORT_MASS = (WIDTH,)+(2*WIDTH,)*(RANK-1)
OMEGA6_LOWER = F(27,6)  # pi > 3; only used to lower-bound the RHS of (3.14).


def inv(a):
    n=len(a)
    t=[list(row)+[F(i==j) for j in range(n)] for i,row in enumerate(a)]
    for k in range(n):
        pivot=next(i for i in range(k,n) if t[i][k])
        t[k],t[pivot]=t[pivot],t[k]
        piv=t[k][k]
        t[k]=[ak/piv for ak in t[k]]
        for i in range(n):
            if i!=k and t[i][k]:
                f=t[i][k]
                t[i]=[u-f*v for u,v in zip(t[i],t[k])]
    return [r[n:] for r in t]


def matmul(a,b):
    return [[sum(x*y for x,y in zip(row,col)) for col in zip(*b)] for row in a]


@lru_cache(maxsize=None)
def analyze(selected, nodes):
    if not selected:
        return PEAKS,SCALES,F(0),F(1),F(0),None
    A=[[row[j] for j in selected] for row in PEAKS]
    H=matmul(A,inv([A[i] for i in nodes]))
    res=tuple(tuple(a-b for a,b in zip(row,v)) for row,v in
              zip(PEAKS,matmul(H,[PEAKS[i] for i in nodes])))
    peaks=tuple(max(map(abs,col)) for col in zip(*res))
    lmb=max(sum(map(abs,row)) for row in H)
    i,j=max(((i,j) for i in range(RANK+1) for j in range(len(nodes))),
            key=lambda ij:abs(H[ij[0]][ij[1]]))
    return res,peaks,lmb,1+lmb,abs(H[i][j]),(i,j)


@lru_cache(maxsize=None)
def advance(selected,nodes,j):
    res,peaks,*_=analyze(selected,nodes)
    assert peaks[j]>0
    pivot=max(range(RANK+1),key=lambda i:abs(res[i][j]))
    assert pivot not in nodes
    nxt=selected+(j,)
    yn=nodes+(pivot,)
    swaps=[]
    while True:
        _,_,lm,gm,v,pos=analyze(nxt,yn)
        if v<=TAU:
            assert lm<=TAU*len(nxt)
            return nxt,yn,tuple(swaps)
        i,k=pos
        assert i not in yn
        yn=yn[:k]+(i,)+yn[k+1:]
        swaps.append(v)
        assert len(swaps)<100


def dump(path,rows):
    open_fn=gzip.open if path.suffix==".gz" else open
    with open_fn(path,"wt",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_json(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")


def budget(theta,arm,k,sigma,gamma):
    rho=min(F(1),(1-theta)*sigma/(gamma*LIPSCHITZ))
    rho_prior=min(F(1),(1-theta)*sigma/((1+TAU*(k-1))*LIPSCHITZ))
    denom=rho_prior if arm=="a_priori_eq_3_13" else rho
    assert rho_prior<=rho
    scale={"eighth":F(1,8),"quarter":F(1,4)}.get(arm,F(1))
    N=ceil(scale*LOG_UP/denom)
    assert ceil(scale*LOG_LOW/denom)==N, "verify the upward-rounded ceiling"
    assert scale!=1 or N*rho>=LOG_UP
    return N,rho,rho_prior


def mass(heights,z):
    return sum(w*(1-z/h) for w,h in zip(SUPPORT_MASS,heights) if h>z)


def dec(a):
    return Decimal(a.numerator)/Decimal(a.denominator)


@lru_cache(maxsize=None)
def exact_path_probability(theta,arm,sel=(),nodes=()):
    if len(sel)==RANK:
        return Decimal(1)
    _,hs,_,gamma,*_=analyze(sel,nodes)
    sigma=max(hs)
    N,rho,_=budget(theta,arm,len(sel)+1,sigma,gamma)
    t=theta*sigma
    K=sorted({t, *(h for h in hs if h>t)})
    probs=defaultdict(Decimal)
    for a,b in zip(K,K[1:]):
        active=[(j,w/h) for j,(w,h) in enumerate(zip(SUPPORT_MASS,hs)) if h>=b]
        V=dec(F(1)-mass(hs,b))**N-dec(F(1)-mass(hs,a))**N
        slope=sum(s for _,s in active)
        for j,s in active:
            probs[j]+=V*dec(s/slope)
    q=mass(hs,t)
    assert q>=rho
    p_hit=1-dec(1-q)**N
    assert abs(sum(probs.values())-p_hit)<Decimal("1e-58")
    return sum(p*exact_path_probability(theta,arm,*advance(sel,nodes,j)[:2])
               for j,p in probs.items())


def wilson(x,n):
    z=1.959963984540054; p=x/n
    c=(p+z*z/(2*n))/(1+z*z/n)
    h=z*sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return max(0.,c-h),min(1.,c+h)


def draw_winner(rng,N,heights):
    u=rng.random(N)
    ids=np.minimum(np.floor(u*RANK+.5).astype(np.int8),RANK-1)
    factors=np.maximum(0.,1-np.abs(u-np.asarray(CENTERS,dtype=float)[ids])/float(WIDTH))
    score=np.asarray(heights,dtype=float)[ids]*factors
    i=int(np.argmax(score))
    return int(ids[i]),float(u[i]),float(score[i])


def main():
    protocol=dict(physical_domain="[0,1]",physical_representation="piecewise linear on 7 exact rational knots; supremum evaluated exactly at knots",
                  parameter_domain="[0,1]",parameter_law="uniform; fresh IID per step",
                  kappa=1,p=1,r0=1,L=14,n=RANK,zeta=str(ZETA),tau=str(TAU),
                  theta=list(map(str,THETAS)),replicates_per_arm=REPEATS,seed_root=ROOT_SEED,
                  proposed_batches=list(ARMS),width=str(WIDTH),centers=list(map(str,CENTERS)),
                  scales=list(map(str,SCALES)),peak_values=[list(map(str,r)) for r in PEAKS],
                  exact_entropy_check="C[0,1] real-valued, epsilon lower by crosspolytope volume and delta>=1, pi>3",
                  zero_batch_residual="record as failed run; do not resample or discard",
                  independence="replicates/arms use distinct reproducible streams")
    write_json(HERE/"protocol.json",protocol)
    steps=[]; paths=[]; summary=[]
    for ii,theta in enumerate(THETAS):
        for ai,arm in enumerate(ARMS):
            with localcontext() as ctx:
                ctx.prec=70
                true_p=exact_path_probability(theta,arm)
            if arm in ARMS[-2:]:
                assert true_p>=1-dec(ZETA)
            hit=swapped=zero_count=0
            min_rhs_ratios=[]
            counts=defaultdict(list)
            budget_path=[]
            for rep in range(REPEATS):
                rng=np.random.default_rng(np.random.SeedSequence([ROOT_SEED,ii,ai,rep]))
                sel=nodes=()
                gs=[]; qs=[]; ns=[]
                passed=True; nswaps=0; terminal=False
                terminal_sigma=rhs=None
                for k in range(1,RANK+1):
                    _,heights,lam,gamma,hmax,_=analyze(sel,nodes)
                    sigma=max(heights)
                    assert sigma>0 and gamma<=1+TAU*(k-1)
                    N,rho,prior=budget(theta,arm,k,sigma,gamma)
                    q=mass(heights,theta*sigma)
                    assert q>=rho>=prior
                    j,t,score=draw_winner(rng,N,heights)
                    weak=score>=float(theta*sigma)
                    if abs(score-float(theta*sigma)) < 1e-12:
                        v=heights[j]*max(F(0),1-abs(F(t)-CENTERS[j])/WIDTH)
                        weak=v>=theta*sigma
                    passed=passed and weak
                    gs.append(gamma);qs.append(q);ns.append(N);counts[k].append(N)
                    if k==RANK:
                        terminal_sigma=sigma
                        # nth-power of a proven LOWER bound on the RHS in (3.14).
                        rhs=(gamma/(2*theta))**RANK*prod(gs[1:])*OMEGA6_LOWER*DET_PEAK_COORDS
                        if passed:
                            assert sigma**RANK <= rhs
                            min_rhs_ratios.append(float(rhs/sigma**RANK)**(1/RANK))
                    stop=(score==0.)
                    old=",".join(map(str,nodes))
                    if not stop:
                        sel,nodes,sw=advance(sel,nodes,j)
                        nswaps+=len(sw)
                    else:
                        sw=()
                    steps.append(dict(theta=float(theta),arm=arm,replicate=rep,step=k,N=N,
                        sigma_exact=str(sigma),gamma_exact=str(gamma),lambda_exact=str(lam),
                        max_previous_cardinal=str(hmax),rho_exact=str(rho),rho_a_priori=str(prior),
                        q_exact=str(q),conditional_failure=float(1-q)**N,selected_t=t,
                        winner_atom=j,winning_score=score,weak_ratio=score/float(sigma),
                        step_success=int(weak),old_nodes=old,new_nodes=",".join(map(str,nodes)),
                        swaps=len(sw),stop_no_progress=int(stop)))
                    if stop:
                        terminal=True
                        assert not passed
                        break
                zero_count+=terminal
                hit+=passed
                swapped+=nswaps>0
                budget_path.append(sum(ns))
                paths.append(dict(theta=float(theta),arm=arm,replicate=rep,steps=len(gs),
                                  all_steps_success=int(passed),total_budget=sum(ns),swaps=nswaps,
                                  stopped_no_progress=int(terminal),
                                  terminal_error_exact=str(terminal_sigma) if terminal_sigma else "",
                                  entropy_rhs_lower_to_n=str(rhs) if rhs else ""))
            lo,hi=wilson(hit,REPEATS)
            summary.append(dict(theta=float(theta),arm=arm,successes=hit,trials=REPEATS,
                hit_rate=hit/REPEATS,wilson95_low=lo,wilson95_high=hi,exact_path_hit=float(true_p),
                theorem_target_hit=(1-float(ZETA) if arm in ARMS[-2:] else ""),
                min_total_candidates=min(budget_path),median_total_candidates=float(np.median(budget_path)),
                max_total_candidates=max(budget_path),paths_with_exchange=swapped,
                zero_batch_residual_paths=zero_count,
                minimum_entropy_rhs_lower_over_error=min(min_rhs_ratios,default=None)))
            print(summary[-1],flush=True)
    dump(HERE/"steps.csv.gz",steps)
    dump(HERE/"paths.csv",paths)
    dump(HERE/"summary.csv",summary)
    sha=lambda p:hashlib.sha256((HERE/p).read_bytes()).hexdigest()
    write_json(HERE/"run_record.json",dict(rows=len(steps),paths=len(paths),python=sys.version.split()[0],
         numpy=np.__version__, distinct_interpolants=analyze.cache_info().currsize,
         sha256={p:sha(p) for p in ("run.py","protocol.json","steps.csv.gz","paths.csv","summary.csv")}))


if __name__=="__main__":
    main()
