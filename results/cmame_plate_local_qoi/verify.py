"""Read-only independent cross-check of casewise predictions, sensor gains, coverage, and comparisons."""
import sys, os
sys.dont_write_bytecode=True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
import csv,gzip,hashlib,json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent; P=H.parent/'plate_parametric_traction_study'
def rows(p):
    with (gzip.open(p,'rt',newline='') if p.suffix=='.gz' else p.open(newline='')) as f:
        yield from csv.DictReader(f)
def k(r):return r['mesh'],int(r['seed']),int(r['n']),r['method']
def f(x,a):
    return (1-x[:,None]**2)**2 / (1+((x[:,None]-a[:,0])/a[:,1])**2)
def filesha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
d=np.load(P/'data/design.npz');ops=json.loads((P/'data/operators.json').read_text())
mesh={m:np.load(H/f'{m}.npz') for m in ('native','refined')}
truth={m:np.mean(M['component_baseline'])+M['component_weights'].mean(axis=0)@f(M['x'],d['test']) for m,M in mesh.items()}
cases={}; raw={k(r):r for r in rows(H/'by_operator.csv')}; arc={k(r):r for r in rows(P/'data/by_operator.csv')}
assert len(raw)==350 and set(raw)==set(arc)
maxerr=0.
for r in rows(H/'case_errors.csv.gz'):
    ky=k(r);i=int(r['case']);g=cases.setdefault(ky,[[],[]]);assert i==len(g[0])
    g[0].append(float(r['reconstructed_local_stress']));g[1].append(float(r['signed_error']))
    maxerr=max(maxerr,abs(float(r['full_local_stress'])-truth[r['mesh']][i]))
for o in ops:
    s,n,m=o['seed'],o['n'],o['method'];pars=d['train'+str(s)][o['cols']]
    ix=o['rows'];xx=d['x'][ix]; y=f(xx,d['test'])
    for name,M in mesh.items():
        ky=name,s,n,m
        r=raw[ky]; yp,err=map(np.asarray,cases[ky]);rho=M['component_weights'].mean(axis=0)
        # Interpolate into all quadrature points first, apply load-to-stress map second.
        C=np.linalg.solve(f(xx,pars).T, f(M['x'],pars).T).T
        weights=rho@C
        j=np.mean(M['component_baseline'])+rho@(C@y)
        assert j.size==231 and err.size==231 and yp.size==231
        maxerr=max(maxerr,float(abs(yp-j).max()),float(abs(j-truth[name]-err).max()),
            abs(float(abs(weights).sum())-float(r['local_gain'])),
            abs(float(r['local_clean_rmse'])-float(np.sqrt(np.mean((j-truth[name])**2)))),
            abs(float(r['arc_clean_rmse'])-float(arc[ky]['clean_rmse'])),abs(float(r['arc_gain'])-float(arc[ky]['gain'])))
assert set(cases)==set(raw) and maxerr<1e-9
aud=json.loads((H/'audit.json').read_text())
assert aud['case_evaluations']==sum(len(p[0]) for p in cases.values())==80850
assert aud['source_sha256']==filesha(H/'run.py') and aud['status']=='verified'
direct=0.
for name in mesh:
    info=json.loads((H/f'{name}.json').read_text())
    assert info['direct_test_rhs_excluding_baseline_or_adjoints']==116
    for c in info['direct_checks']:
        row=raw[name,c['seed'],c['n'],c['method']];i=c['case']
        j=float(cases[name,c['seed'],c['n'],c['method']][0][i])
        direct=max(direct,abs(c['direct_gain']-float(row['local_gain'])),abs(c['direct_clean']-j),abs(c['direct_true']-truth[name][i]),c['max_discrepancy'])
assert direct<1e-9
print('Verified',len(raw),'operator/mesh records,',aud['case_evaluations'],'case predictions; max independent reconstruction discrepancy',maxerr,'direct check',direct)
