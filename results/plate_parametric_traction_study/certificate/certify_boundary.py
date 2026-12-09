"""Continuous-domain enclosures for frozen Cauchy spans (not KM stress).

Python 3 + NumPy, SciPy, h5py. IEC 60559 binary64 round-to-nearest with
correctly rounded sqrt, no fast-math; see README for roundoff proof.
No BLAS solution enters the enclosures (only the Post row replay/audit).
"""
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS"): os.environ[k]="1"
from pathlib import Path
import csv, json, hashlib, argparse
import numpy as np
from scipy.linalg import solve, qr
import h5py
ROOT=Path(__file__).resolve().parent
RESULTS=ROOT.parents[1]
PAD=2.**-40
REL=2.**-36

def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def matc(d):
    a=d[()]
    return (a["real"]+1j*a["imag"]).T
def border(face,t):
    # real coordinates in [-1,1]; circle represented by rational quarter arcs
    if face==0:return 1+1j*(2*t-1)
    if face==1:return -1+1j*(2*t-1)
    if face==2:return (2*t-1)+1j
    if face==3:return (2*t-1)-1j
    return 1j**(face-4)*0.2*((1-t*t)+1j*(2*t))/(1+t*t)
def distances(x,y):
    dx=x[:,None].real-y.real;dy=x[:,None].imag-y.imag
    return np.sqrt(dx*dx+dy*dy)
def prod(a):
    # Assert the 100-factor product and every nonzero partial product remain
    # many orders of magnitude from either floating point range limit.
    assert np.all(np.isfinite(a)) and a.min()>=0
    assert np.min(np.prod(np.where(a>0,np.minimum(1,a),1.),axis=1))>1e-220
    assert np.max(np.prod(np.maximum(1,a),axis=1))<1e100
    return np.prod(a,axis=1)
def deleted_products(a):
    # Safe at a node: omit the smallest distance first. No 0/0.
    b=a.copy();m=np.argmin(b,axis=1);ii=np.arange(len(b))
    small=b[ii,m].copy(); b[ii,m]=1
    zero=b==0
    b[zero]=1
    common=prod(b)
    vals=common[:,None]*(small[:,None]/b)
    vals[ii,m]=common
    # Two or more original zero distances imply all deleted products are zero.
    vals[np.any(zero,axis=1)]=0
    return vals

class ProductBasis:
    def __init__(self,x,p):
        self.x=np.asarray(x);self.p=np.asarray(p)
        assert len(x)==len(p) and len(x)<=100
        assert len(np.unique(x))==len(x) and len(np.unique(p))==len(p)
        assert max(np.max(np.abs(x)),np.max(np.abs(p)))<8
        # A pole must lie outside the closed plate with margin against rounding.
        assert np.all((np.maximum(abs(p.real),abs(p.imag))>1+PAD)|(np.abs(p)<.2-PAD))
        d=distances(x,p); q=distances(x,x);np.fill_diagonal(q,1.)
        assert min(d.min(),q.min())>10*PAD
        qlo=q-PAD;qhi=q+PAD
        np.fill_diagonal(qlo,1.);np.fill_diagonal(qhi,1.)
        self.lo=prod(d-PAD)/prod(qhi)*(1-REL)
        self.hi=prod(d+PAD)/prod(qlo)*(1+REL)
        assert min(self.lo)>1e-50 and max(self.hi)<1e50
    def evaluate(self,c,radius):
        dx=distances(c,self.x); dp=distances(c,self.p)
        # Point lower at the true point border(face,t) despite rounded c;
        # cell upper via Euclidean enclosure of its entire geometric image.
        low=deleted_products(np.maximum(0,dx-PAD))@self.lo/prod(dp+PAD)*(1-REL)
        den=dp-(PAD+radius[:,None])
        hi=np.full(len(c),np.inf);ok=den.min(axis=1)>PAD
        if np.any(ok):
            hi[ok]=(deleted_products(dx[ok]+PAD+radius[ok,None])@self.hi/
                    prod(den[ok])*(1+REL))
        return low,hi
    def test_nominal(self,c):
        return self.evaluate(c,np.zeros(len(c)))

def certify(x,p,tol):
    b=ProductBasis(x,p)
    # cell parameters are exactly representable dyadic numbers
    cells=[(f,np.arange(128),7) for f in range(8)]
    count=0;lb=0.;ub_final=0.;peakface=-1;peakt=0.
    for f in range(8):
        v,_=b.test_nominal(border(f,np.array([0.,1.])))
        k=v.argmax()
        if v[k]>lb: lb=float(v[k]); peakface=f;peakt=float(k)
    while cells:
        nextcells=[]
        for f,idx,lev in cells:
            assert lev<=40
            for j in range(0,len(idx),512):
                ids=idx[j:j+512]; t=(ids+.5)/(2**lev)
                rad=np.full(len(t),(1. if f<4 else .25)*2.**(-lev))
                # speed <=2 on lines, <=2/5 on circle rational quarter arc.
                l,u=b.evaluate(border(f,t),rad);count+=len(t)
                k=l.argmax()
                if l[k]>lb:lb=float(l[k]);peakface=f;peakt=float(t[k])
                finished=u<=lb*(1+tol-1e-12)
                if finished.any():ub_final=max(ub_final,float(u[finished].max()))
                ids=ids[~finished]
                if len(ids):nextcells.append((f,np.ravel(np.column_stack((2*ids,2*ids+1))),lev+1))
        cells=nextcells
    assert lb<=ub_final<=lb*(1+tol)
    return lb,ub_final,peakface,peakt,count

def replay(q,orig,tau):
    ids=orig.copy(); count=0
    while True:
        h=solve(q[ids].T,q.T,check_finite=False).T
        j=np.argmax(abs(h).max(axis=0));k=np.argmax(abs(h[:,j]))
        if abs(h[k,j])<=tau*(1+1e-12): return ids,count
        ids[j]=k;count+=1;assert count<1000
def full(a):
    out=a.output;out.mkdir(parents=True,exist_ok=True)
    src=RESULTS
    entries=[]; source_hash={};selected={}
    specs=[('interior','stabilized_eim_plate_hole_full'),
           ('enriched','stabilized_eim_plate_hole_full_boundary_enriched')]
    for label,folder in specs:
        for seed in (2028,2029,2030,2031,2032):
            filename=f'seed_{seed}.mat';diag=f'seed_{seed}_diagnostics.csv'
            pth=src/folder/filename;dp=src/folder/diag
            source_hash[f'{folder}/{filename}']=digest(pth);source_hash[f'{folder}/{diag}']=digest(dp)
            with dp.open(encoding='utf-8-sig') as fd:
                ref={r['selector']:r for r in csv.DictReader(fd) if int(r['n'])==100}
            with h5py.File(pth) as mat:
                z=matc(mat['pair/z']).ravel()
                assert mat['cfg/r'][0,0]==.2 and mat['cfg/L'][0,0]==1
                for method,state in [('Standard EIM','standard'),('Post-S-EIM','standard'),('Stage-S-EIM','stage'),
                                     ('Q-DEIM','standard'),('Strong RRQR','standard')]:
                    f=mat[f'pair/{state}'];p=matc(f['poles']).ravel()
                    ids=mat[f['pivotHistory'][0,-1]][()].ravel().astype(int)-1
                    assert np.array_equal(ids,f['rows'][()].ravel()-1)
                    if method=='Post-S-EIM':
                        ids,nex=replay(matc(f['Q']),ids,1.05);assert nex==int(ref[method]['exchanges'])
                    if method in ('Q-DEIM','Strong RRQR'):
                        orth=qr(matc(f['Q']),mode='economic',check_finite=False)[0]
                        ids=qr(orth.conj().T,mode='economic',pivoting=True,check_finite=False)[2][:100]
                        if method=='Strong RRQR':
                            ids,_=replay(orth,ids,1.05)
                            assert np.max(abs(solve(orth[ids].T,orth.T).T))<=1.05*(1+5e-12)
                    selected[f'{label}/{seed}/{method}']=(ids+1).tolist()
                    x=z[ids];b=ProductBasis(x,p)
                    train_low=0.;train_high=0.
                    for j in range(0,len(z),256):
                        l,h=b.test_nominal(z[j:j+256]);train_low=max(train_low,float(l.max()));train_high=max(train_high,float(h.max()))
                    archived=archprobe=None
                    if method in ref:
                        archived=float(ref[method]['lambdaTrain']);archprobe=float(ref[method]['lambdaTest'])
                        assert train_low-1e-5*archived<=archived<=train_high+1e-5*archived,(archived,train_low,train_high)
                    l,h,face,t,count=certify(x,p,a.rel_gap)
                    if archprobe is not None: assert archprobe<=h*(1+1e-8)
                    entries.append(dict(grid=label,seed=seed,method=method,n=len(x),tau=1.05,
                        lower=l,upper=h,relative_width=h/l-1,witness_face=face,
                        witness_t=t,branch_cells=count,archived_heldout=archprobe,
                        archived_train=archived,product_train_lower=train_low,product_train_upper=train_high,
                        row_hash=hashlib.sha256((ids+1).astype('<i8').tobytes()).hexdigest()))
                    print(label,seed,method,f'{l:.8g} <= L <= {h:.8g}',count,flush=True)
    assert len(entries)==50
    with (out/'continuous_bounds.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=entries[0]);w.writeheader();w.writerows(entries)
    (out/'selected_rows_matlab1.json').write_text(json.dumps(selected,indent=1))
    (out/'audit.json').write_text(json.dumps(dict(operators=50,recovered_archived=30,new_controls=20,archived_grids=2,n=100,
        analytic_circle_radius='1/5',bound='relative enclosure of continuum maximum',
        requested_relative_gap=a.rel_gap,max_relative_gap=max(r['relative_width'] for r in entries),
        script_sha256=digest(Path(__file__)),source_hash=source_hash),indent=2))
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT/'data_final')
    parser.add_argument('--rel-gap',type=float,default=.001)
    args=parser.parse_args();assert 1e-7<args.rel_gap<.2;full(args)
