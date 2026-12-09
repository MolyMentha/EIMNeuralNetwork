"""Continuous top-edge certificates for scalar Cauchy traction cardinal operators.

Run after ../run_traction.py prepare. No FE solve needed. Bounds target the
exact rational formula on the FULL interval with binary64 parameters and nodes
treated as exact. See LOAD_CERTIFICATE.md for the numerical arithmetic model.
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,csv,json,hashlib
import numpy as np
import scipy.linalg as sla
ROOT=Path(__file__).resolve().parent
EPS=np.finfo(float).eps
def sha(f): return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def phi(x,p):
    a=np.asarray(x)[:,None]; c,w=p.T
    return ((1-a)*(1+a))**2*(w*w)/((a-c)**2+w*w)

def certify(x,p,z,rtol=.0001):
    n=len(x); c,w=p.T
    # Scope of roundoff/curvature envelope below; binary64-scale compact inputs.
    assert np.all(abs(x)<=1) and np.all(abs(c)<=.81) and np.all((w>=.07)&(w<=.36)) and n<=40
    B=phi(x,p); X=sla.solve(B,np.eye(n),check_finite=False)
    guard=4096*(n+1)*EPS
    # This entrywise absolute l1 sum handles both max-entry and row-sum metrics.
    # Large conservative guard also covers reductions and scalar enclosure arithmetic.
    delta=guard*(1+np.sum(abs(X)))
    R=abs(np.eye(n)-B@X)
    # Residual row-sum correction Delta above; residual column sums use n*Delta.
    # Sharper per-column sum correction valid because every |b_j|<=1, thus
    # column i of a single residual row costs guard*(1+sum_j |X[j,i]|).
    rho=np.array([R.sum(axis=1).max()+delta,
                  R.sum(axis=0).max()+guard*n*(1+abs(X).sum(axis=0).max())])*(1+guard)
    assert max(rho)<.0005
    m2=8+8/w+2/w**2
    curvature=np.array([sum(m2*abs(X).sum(axis=1)),max(m2@abs(X))])*(1+guard)
    def approximate(a):
        HH=abs(phi(a,p)@X)
        return np.column_stack((HH.sum(axis=1),HH.max(axis=1)))
    # Parameterized bisection: all new endpoints are dyadic, hence their
    # midpoint and difference are exact for the subinterval depths used.
    ends=np.linspace(-1.,1.,129)
    y=approximate(ends)
    low=np.maximum(1.,((y.max(axis=0)-delta)/(1+rho))*(1-guard))
    a,b=ends[:-1],ends[1:]
    l,r=y[:-1],y[1:]
    evaluated=len(ends);leaf=0;terminal=np.array([0.,0.])
    for depth in range(30):
        upper=((np.maximum(l,r)+delta+((b-a)**2/8)[:,None]*curvature)/(1-rho))*(1+guard)
        active=(upper>(1+rtol)*low).any(axis=1)
        if (~active).any():
            terminal=np.maximum(terminal,upper[~active].max(axis=0))
            leaf+=np.count_nonzero(~active)
        if not np.any(active): break
        a,b,l,r=a[active],b[active],l[active],r[active]
        mid=(a+b)*.5;assert np.all((a<mid)&(mid<b))
        m=approximate(mid); evaluated+=len(mid)
        low=np.maximum(low,((m.max(axis=0)-delta)/(1+rho))*(1-guard))
        a,b=np.r_[a,mid],np.r_[mid,b]
        l,r=np.vstack((l,m)),np.vstack((m,r))
    else: raise RuntimeError("Exceeded allowed analytic bisection depth")
    assert np.all(terminal>=low) and np.all(terminal<=(1+rtol+1e-12)*low)
    # Held-out probes evaluated in the original solve independently of bisection.
    H=abs(sla.solve(B.T,phi(z,p).T,check_finite=False).T)
    probe=np.array([H.sum(axis=1).max(),H.max()])
    assert np.all(probe<terminal+1e-10)
    # Evaluate the complete candidate set separately in caller to check consistency.
    return dict(lambda_lower=low[0],lambda_upper=terminal[0],
                max_cardinal_lower=low[1],max_cardinal_upper=terminal[1],
                delta=delta,rho_inf=rho[0],rho_one=rho[1],
                evaluated_points=evaluated,final_cells=leaf,max_depth=depth,
                probe_lambda=probe[0],probe_max_cardinal=probe[1])
def main(path,rtol):
    d=np.load(path/'design.npz'); ops=json.loads((path/'operators.json').read_text())
    rows=[]
    for op in ops:
        x=d['x'][op['rows']];p=d['train'+str(op['seed'])][op['cols']]
        bounds=certify(x,p,d['z'],rtol)
        assert op['cardinal_max']<bounds['max_cardinal_upper']+1e-9 and op['lambda_candidate']<bounds['lambda_upper']+1e-9
        rows.append(dict(**{k:op[k] for k in ('seed','n','method')},**bounds,
                         candidate_lambda=op['lambda_candidate'],candidate_max_cardinal=op['cardinal_max']))
    assert len(rows)==175 and len({(q['seed'],q['method'],q['n']) for q in rows})==175
    out=ROOT/'load_certificate.csv'
    with out.open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    a=dict(status='passed',certified_operators=len(rows),rtol=rtol,
           design_sha256=sha(path/'design.npz'),operators_sha256=sha(path/'operators.json'),
           source_sha256=sha(Path(__file__)),result_sha256=sha(out),
           interval_covered=[-1,1],physical_quantity='scalar applied traction readout (not stress, FEM, or KM potential)',
           max_lambda_relative_width=max(r['lambda_upper']/r['lambda_lower']-1 for r in rows),
           max_entry_relative_width=max(r['max_cardinal_upper']/r['max_cardinal_lower']-1 for r in rows),
           max_inverse_residual_upper=max(max(r['rho_inf'],r['rho_one']) for r in rows),
           min_final_cells=int(min(r['final_cells'] for r in rows)),max_final_cells=int(max(r['final_cells'] for r in rows)))
    (ROOT/'load_certificate_audit.json').write_text(json.dumps(a,indent=2)+'\n')
    print(json.dumps(a,indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,default=ROOT.parent/'data')
    parser.add_argument('--rtol',type=float,default=.0001)
    opts=parser.parse_args();main(opts.data,opts.rtol)
