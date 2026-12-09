"""Continuous lower bound on the optimal n-node interpolation norm of a frozen KM pole span.

Search uses binary64 only to propose witnesses. Verification of every lower bound uses
Fraction with integer square roots. See README.md. py run.py [--verify-only]
"""
import sys, os
sys.dont_write_bytecode = True
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[key]='1'
from pathlib import Path
from fractions import Fraction as F
from math import isqrt, ceil
import argparse, csv, hashlib, json
import numpy as np
import h5py
HERE=Path(__file__).resolve().parent
CERT=HERE.parent/'certificate'
RESULTS=HERE.parent.parent
sys.path.insert(0,str(CERT))
import certify_boundary as archived
ND=1<<70
R=F(1,5)
def rlo(x):
    assert x>=0
    return F(isqrt((x.numerator*ND**2)//x.denominator),ND)
def rhi(x): return rlo(x)+F(1,ND)
def xy(z): return (F(float(z.real)),F(float(z.imag)))
def d2(x,y): return sum((a-b)**2 for a,b in zip(x,y))
def clip(x): return min(F(1),max(F(-1),x))
def icoord(p,lo,hi):
    l,u=sorted([R*p/lo,R*p/hi])
    return (l,u)
def shell(p):
    centers=np.where(abs(p)<.2,.2*p/abs(p),np.clip(p.real,-1.,1.)+1j*np.clip(p.imag,-1.,1.))
    d=abs(p-centers)
    c=np.where(abs(p)<.2,abs(p)/.2,1.)
    return centers,d,d/np.sqrt(c)
def point(face,k):
    t=k/2048.-1.
    return [1+1j*t,-1+1j*t,t+1j,t-1j][face]
def discover(p):
    y,d,b=shell(p); n=len(p)
    dst=abs(y[:,None]-y[None,:]);np.fill_diagonal(dst,np.inf)
    upper=np.hypot(1,np.min(dst/(b[:,None]+b[None,:])))
    assert upper>1
    yd=abs(y[:,None]-p[None,:]); winner=None;best=1.
    for face in range(4):
        side=[p.real>1,p.real< -1,p.imag>1,p.imag< -1][face]
        ids=np.flatnonzero(side); grid=point(face,np.arange(4097))
        gp=abs(grid[:,None]-p[ids]); pairs=set()
        for j in range(len(ids)):
            pairs.update(tuple(sorted([j,k])) for k in np.argsort(abs(y[ids]-y[ids[j]]))[1:7])
        for j,k in sorted(pairs):
            a,bb=int(ids[j]),int(ids[k]); ds=gp[:,j]*gp[:,k];l=int(ds.argmin()); P=ds[l]
            def valid(L):
                rr=b*np.sqrt((L-1)*(L+1))
                return np.min(np.maximum(d[a],yd[:,a]-rr)*np.maximum(d[bb],yd[:,bb]-rr))>L*P
            if not valid(best):continue
            low=best; high=upper
            for it in range(28):
                mid=(low+high)/2
                if valid(mid): low=mid
                else:high=mid
            if low>best:best=low;winner=(a,bb,face,l)
    assert winner is not None and best>1.000001
    # Truncate down, leaving a slight margin to avoid equality.
    L=int((1+(best-1)*.99999)*1.e8)
    return dict(L_numerator=L,L_denominator=100000000,pair_zero_based=list(winner[:2]),face=winner[2],grid_index=winner[3])
def exact_verify(p,spec):
    p=list(map(xy,p)); n=len(p);L=F(spec['L_numerator'],spec['L_denominator'])
    assert n==100 and len(set(p))==n and L>1
    center=[];rad=[];dlo=[]
    for a in p:
        psq=d2(a,(F(0),F(0)))
        if psq<R*R:
            lo,hi=rlo(psq),rhi(psq); assert lo>0 and hi<R
            coords=[icoord(q,lo,hi) for q in a]
            g=tuple(F(round(((l+u)/2)*ND),ND) for l,u in coords)
            e=sum(max(abs(v-l),abs(v-u)) for v,(l,u) in zip(g,coords))
            dl=R-hi;du=R-lo; c=lo/R
        else:
            assert max(map(abs,a))>1
            g=tuple(map(clip,a)); e=F(0);dl=rlo(d2(g,a));du=rhi(d2(g,a));c=F(1)
        center.append(g);rad.append(rhi((L*L-1)*du**2/c)+e);dlo.append(dl)
    min_margin=None
    for j in range(n):
        for k in range(j):
            m=rlo(d2(center[j],center[k]))-rad[j]-rad[k]
            if min_margin is None or min_margin>m:min_margin=m
    assert min_margin>0
    a,b=spec['pair_zero_based']; assert a!=b and 0<=a<n and 0<=b<n
    face=spec['face'];k=spec['grid_index']; assert 0<=face<4 and 0<=k<=4096
    z0=xy(point(face,k)); assert max(map(abs,z0))==1
    p0sq=d2(z0,p[a])*d2(z0,p[b])
    ratio_sq=None
    for yy,r in zip(center,rad):
        dlprod=max(dlo[a],rlo(d2(yy,p[a]))-r)*max(dlo[b],rlo(d2(yy,p[b]))-r)
        ratio=dlprod**2/(L*L*p0sq)
        if ratio_sq is None or ratio<ratio_sq:ratio_sq=ratio
    assert ratio_sq>1
    return float(min_margin),float(ratio_sq-1)
def upper_row(z,p,ids,U):
    # Data rows on an analytic boundary may round into the hole. Their radial
    # corrections are bounded exactly, the remaining perturbation by Cauchy.
    x=z[ids]; bad=0;delta=F(0)
    for loc in map(xy,x):
        assert max(map(abs,loc))<=1
        s=d2(loc,(F(0),F(0)))
        if s<R**2:
            bad+=1;delta=max(delta,R-rlo(s))
    if not bad:return 0,0.,0.,float(np.nextafter(U,np.inf))
    r=2.**-18
    assert delta<F(1,2**46)
    assert np.min(abs(x[:,None]-p[None,:]))>4*r
    M=float(archived.ProductBasis(x,p).evaluate(x,np.full(len(x),r))[1].max())
    assert M<4
    eps=4*delta/(F(r)-delta); assert eps<F(1,1000000)
    upper=F(U)/(1-eps)
    return bad,float(M),float(eps),float(np.nextafter(float(upper),np.inf))
def fp(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def rows(path):
    with path.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def write_csv(path,entries):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=entries[0]);w.writeheader();w.writerows(entries)
def run(verify_only):
    dest=HERE/'witnesses.json'
    witnesses=json.loads(dest.read_text()) if verify_only else {}
    reference=CERT/'data_final'
    frozen=rows(reference/'continuous_bounds.csv'); ids_by_key=json.loads((reference/'selected_rows_matlab1.json').read_text())
    spaces=[]; operators=[]; hashes={}
    for grid,folder in [('interior','stabilized_eim_plate_hole_full'),('enriched','stabilized_eim_plate_hole_full_boundary_enriched')]:
        for seed in range(2028,2033):
            path=RESULTS/folder/f'seed_{seed}.mat'; hashes[f'{folder}/{path.name}']=fp(path)
            with h5py.File(path) as f:
                z=archived.matc(f['pair/z']).ravel()
                for state in ['standard','stage']:
                    p=archived.matc(f[f'pair/{state}/poles']).ravel();key=f'{grid}/{seed}/{state}'
                    if not verify_only:witnesses[key]=discover(p)
                    w=witnesses[key]; sep,margin=exact_verify(p,w); L=w['L_numerator']/w['L_denominator']
                    spaces.append(dict(grid=grid,seed=seed,space=state,n=len(p),witness_count=len(p)+1,certified_lower=L,
                        pair_min_ball_gap=sep,product_min_squared_relative_margin=margin))
                    for row in frozen:
                        method=row['method']
                        if row['grid']!=grid or int(row['seed'])!=seed or (state=='stage')!=(method=='Stage-S-EIM'):continue
                        ids=np.array(ids_by_key[f'{grid}/{seed}/{method}'],int)-1
                        nproj,M,eps,U=upper_row(z,p,ids,float(row['upper']))
                        bound=F(U)/F(w['L_numerator'],w['L_denominator'])
                        operators.append(dict(grid=grid,seed=seed,space=state,method=method,n=len(p),certified_lower_optimum=L,
                            archive_upper=row['upper'],hole_radial_corrections=nproj,circle_majorant=M,transfer_eps=eps,
                            admissible_upper=U,certified_instance_factor_upper=np.nextafter(float(bound),np.inf)))
                    print(key,'certified',L,'verified with exact rational inequalities',flush=True)
    assert len(spaces)==20 and len(operators)==50 and min(r['certified_lower'] for r in spaces)>1
    if verify_only:
        audit=json.loads((HERE/'audit.json').read_text())
        assert audit['archive_sha256']==hashes and audit['upper_certificate_sha256']==fp(reference/'continuous_bounds.csv')
        assert audit['selected_rows_sha256']==fp(reference/'selected_rows_matlab1.json')
        assert audit['certifier_sha256']==fp(CERT/'certify_boundary.py') and audit['program_sha256']==fp(Path(__file__))
        assert len(witnesses)==20
        for filename,generated in [('space_bounds.csv',spaces),('operator_bounds.csv',operators)]:
            on_disk=rows(HERE/filename); assert len(on_disk)==len(generated)
            assert all({k:str(v) for k,v in r.items()}==o for o,r in zip(on_disk,generated))
        return
    dest.write_text(json.dumps(witnesses,indent=2)+'\n')
    write_csv(HERE/'space_bounds.csv',spaces);write_csv(HERE/'operator_bounds.csv',operators)
    (HERE/'audit.json').write_text(json.dumps(dict(archive_sha256=hashes,upper_certificate_sha256=fp(reference/'continuous_bounds.csv'),
        selected_rows_sha256=fp(reference/'selected_rows_matlab1.json'),certifier_sha256=fp(CERT/'certify_boundary.py'),
        program_sha256=fp(Path(__file__)),spaces=len(spaces),operators=len(operators),full_closed_domain=True,
        exact_fraction_lower_verifier=True,search_faces=['right','left','top','bottom'],radius='1/5'),indent=2)+'\n')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true')
    run(parser.parse_args().verify_only)
