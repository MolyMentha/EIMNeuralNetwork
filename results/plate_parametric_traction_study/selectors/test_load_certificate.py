"""Independent analytic and high-precision checks for the traction certificates."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from fractions import Fraction
import json,csv
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.linalg import solve
from scipy.optimize import minimize_scalar
from load_certificate import certify,sha,ROOT

def check():
    z=np.linspace(-1,1,2001); w=Fraction(1,8);x=Fraction(1,2)
    # Bubble and centered Lorentz both decrease to the right of 0 on [0,1].
    exact=(x*x+w*w)/((1-x*x)**2*w*w)
    one=certify(np.array([float(x)]),np.array([[0.,float(w)]]),z)
    assert Fraction(one['lambda_lower'])<=exact<=Fraction(one['lambda_upper'])
    assert Fraction(one['max_cardinal_lower'])<=exact<=Fraction(one['max_cardinal_upper'])
    cases=[(1,5,'standard'),(2,30,'post'),(3,20,'stage'),(4,40,'qdeim'),(5,40,'srrqr')]
    inp=ROOT.parent/'data';d=np.load(inp/'design.npz')
    ops=json.loads((inp/'operators.json').read_text()); csvfile=ROOT/'load_certificate.csv'
    with csvfile.open() as f: table=list(csv.DictReader(f))
    results=[];mp.mp.dps=70
    for seed,n,name in cases:
        op=next(o for o in ops if (o['seed'],o['n'],o['method'])==(seed,n,name))
        rr=next(q for q in table if (int(q['seed']),int(q['n']),q['method'])==(seed,n,name))
        params=d['train'+str(seed)][op['cols']]; nodes=d['x'][op['rows']]
        c,w=params.T
        def snapped(xx):
            xx=np.asarray(xx).reshape(-1,1)
            return (1-xx**2)**2/(1+((xx-c)/w)**2)
        inv=solve(snapped(nodes),np.eye(n))
        pmp=[(mp.mpf(float(ci)),mp.mpf(float(wi))) for ci,wi in params]
        def mp_row(t): return [(1-t*t)**2/(1+((t-ci)/wi)**2) for ci,wi in pmp]
        Binv=mp.matrix([mp_row(mp.mpf(float(t))) for t in nodes])**-1
        # Independent 8193-point uniform scan, local scalar optimizations, then
        # recompute the resulting witness at 70 decimal digits and a new inverse.
        grid=np.linspace(-1,1,8193);H=abs(snapped(grid)@inv)
        for tag,vals,normid in (('lambda',H.sum(axis=1),0),('max_cardinal',H.max(axis=1),1)):
            maxima=np.flatnonzero((vals[1:-1]>=vals[:-2]) & (vals[1:-1]>=vals[2:]))+1
            f=lambda t: -float((np.sum if normid==0 else np.max)(abs(snapped(t)@inv)))
            optim=[minimize_scalar(f,method='bounded',bounds=(grid[i-1],grid[i+1]),options={'xatol':1e-14}) for i in maxima]
            best=min(optim,key=lambda r:r.fun)
            hm=mp.matrix([mp_row(mp.mpf(float(best.x)))])*Binv
            peak=float((sum if normid==0 else max)(abs(v) for v in hm))
            lo,hi=map(float,(rr[tag+'_lower'],rr[tag+'_upper']))
            # Upper is universal. Lower may in principle exceed a numerical witness;
            # for these independent test cases a near-global witness was found.
            assert lo-1e-12<=peak<=hi+1e-12,(name,n,tag,lo,peak,hi)
            results.append(dict(seed=seed,n=n,method=name,quantity=tag,
                                independent_lower_witness=peak,cert_lower=lo,cert_upper=hi))
    return dict(status='passed',analytic_one_node_exact=str(exact),actual_cases=results,
                certificate_csv_sha256=sha(csvfile))
if __name__=='__main__':
    a=check();(ROOT/'load_certificate_validation.json').write_text(json.dumps(a,indent=2)+'\n')
    print(a['status'],a['analytic_one_node_exact'],len(a['actual_cases']))
