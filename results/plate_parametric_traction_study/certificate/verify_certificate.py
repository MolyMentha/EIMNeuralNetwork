"""Independent collocation checks on all stored witnesses; 70-digit spot checks."""
import os
for env in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"): os.environ[env]="1"
import csv,json,hashlib
from pathlib import Path
import h5py
import mpmath as mp
import numpy as np
from scipy.linalg import solve
from certify_boundary import certify

BASE=Path(__file__).resolve().parent; RES=BASE.parents[1]
def cvec(data): return (data['real']+data['imag']*1j).ravel()
def getface(f,t):
    if f==0:return 1+1j*(2*t-1)
    if f==1:return -1+1j*(2*t-1)
    if f==2:return 2*t-1+1j
    if f==3:return 2*t-1-1j
    return (1j**(f-4))*(1+1j*t)/(1-1j*t)/5
def mpc(z): return mp.mpc(float(z.real),float(z.imag))
def main():
    mp.mp.dps=70; data=BASE/'data_final'
    with (data/'continuous_bounds.csv').open() as f:rows=list(csv.DictReader(f))
    selected=json.loads((data/'selected_rows_matlab1.json').read_text())
    checked=[];test_cases=0
    for r in rows:
        typ=r['grid'];seed=int(r['seed']);method=r['method']; prefix='stage' if method=='Stage-S-EIM' else 'standard'
        path=RES/('stabilized_eim_plate_hole_full'+('_boundary_enriched' if typ=='enriched' else ''))/f'seed_{seed}.mat'
        with h5py.File(path) as inp:
            z=cvec(inp['pair/z'][()]); poles=cvec(inp[f'pair/{prefix}/poles'][()])
        ids=np.array(selected[f'{typ}/{seed}/{method}'])-1; nodes=z[ids];xm=mp.mpf(float(r['witness_t']))
        where=getface(int(r['witness_face']),xm); w=complex(where)
        C=1/(nodes[:,None]-poles)
        h=solve(C.T,1/(w-poles)); val=np.sum(np.abs(h))
        lb=float(r['lower']);ub=float(r['upper']);gap=abs(val-lb)/max(1,lb)
        assert gap<3e-7 and val<=ub*(1+1e-9),(r,gap)
        dif=None
        if seed==2028 and method in ('Standard EIM','Stage-S-EIM','Strong RRQR'):
            # Independent all-complex formula at 70 digits; neither absolute
            # interval arithmetic nor any collocation LU result enters this.
            x=list(map(mpc,nodes));p=list(map(mpc,poles))
            mult=mp.fprod(where-u for u in x)/mp.fprod(where-u for u in p)
            hmp=[mult*mp.fprod(ui-v for v in p)/
                 (mp.fprod(ui-v for j,v in enumerate(x) if j!=i)*(where-ui))
                 for i,ui in enumerate(x)]
            valmp=float(sum(map(abs,hmp))); dif=abs(val-valmp)/max(1,valmp)
            assert lb<=valmp<=ub and dif<1e-8,(r,valmp,dif)
            test_cases+=1
        checked.append(dict(grid=typ,seed=seed,method=method,collocation=val,
                            collocation_minus_lower_relative=gap,complex70_relative_discrepancy=dif))
    # Independent analytic n=1 tests: far square-side pole and hole-interior
    # pole. In both cases Lambda equals |x-p|/dist(p,closed material).
    tests=[]
    for p,dist in [(1.35+0.27j,.35),(.03+.04j,.15)]:
        node=np.array([-.717+.378j]); l,h,*_=certify(node,np.array([p]),.001)
        exact=abs(node[0]-p)/dist
        assert l<=exact<=h
        tests.append(dict(p=str(p),exact=exact,lower=l,upper=h))
    with (data/'witness_verification.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=checked[0]);w.writeheader();w.writerows(checked)
    stats=[]
    for typ,m in dict.fromkeys((r['grid'],r['method']) for r in rows):
        group=[r for r in rows if (r['grid'],r['method'])==(typ,m)]
        stats.append(dict(grid=typ,method=m,seeds=len(group),
            median_lower=np.median([float(r['lower']) for r in group]),
            median_upper=np.median([float(r['upper']) for r in group]),
            max_relative_width=max(float(r['relative_width']) for r in group)))
    with (data/'summary.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=stats[0]); w.writeheader();w.writerows(stats)
    (data/'verification.json').write_text(json.dumps(dict(status='passed',full_direct_collocation_checks=len(checked),
        complex_70digit_checks=test_cases,analytic_rank_one=tests,
        max_high_precision_witness_discrepancy=max(t['complex70_relative_discrepancy'] or 0 for t in checked),
        max_collocation_vs_lower_relative=max(t['collocation_minus_lower_relative'] for t in checked),
        validation_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()),indent=2))
    print((data/'verification.json').read_text())
if __name__=='__main__': main()
