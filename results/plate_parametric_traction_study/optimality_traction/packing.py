"""A posteriori continuous lower bound for the BEST n observation points.

Search is numerical; the verifier certificates use integer arithmetic only.
Usage: py packing.py [--ranks 5 10 ...] [--seeds 1 ...]
"""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
from pathlib import Path
import argparse,csv,json,hashlib,math
from fractions import Fraction as F
import numpy as np
from scipy.linalg import solve_triangular
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data'
CERT=HERE.parent/'selectors'/'load_certificate.csv'
S=1<<27
DEN=100000
def digest(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def atom(x,p):
    x=x[:,None];c,w=p.T
    return ((1-x)*(1+x))**2*w**2/((x-c)**2+w**2)
def seq(y,N):
    # y is defined on equidistant search grid. Use disjoint interval hulls,
    # sufficient (not necessary) for disjoint superlevel sets.
    def pick(q):
        hit=y>q
        lo=np.argmax(hit,axis=0);hi=len(y)-1-np.argmax(hit[::-1],axis=0)
        ids=[];last=-1
        for j in np.argsort(hi,kind='stable'):
            if lo[j]>last:
                ids.append(j);last=hi[j]
                if len(ids)==N:break
        return ids
    a=.05;b=1.-1e-12
    for _ in range(14):
        m=(a+b)/2
        if len(pick(m))>=N:b=m
        else:a=m
    return pick(b),b
def propose(p):
    n=len(p); t=np.linspace(-1,1,1025); B=atom(t,p)
    trial=np.linspace(-.995,.995,257)
    cols=[]
    # Signed reproducing kernels, with three offline trial measures;
    # rotations and signs have no bearing on verification.
    for w in (np.ones(len(t)), .15+np.sqrt(1-t**2),1/np.sqrt(.08+1-t**2)):
        _,R=np.linalg.qr(B*np.sqrt(w[:,None]),mode='reduced')
        W=solve_triangular(R.T,atom(trial,p).T,lower=True)
        C=solve_triangular(R,W);cols.append(C)
    cols.append(np.eye(n))
    C=np.column_stack(cols)
    y=abs(B@C);y/=y.max(axis=0)
    ids,q=seq(y,n+1)
    if len(ids)<n+1: raise RuntimeError('failed to find n+1 trial functions')
    C=C[:,ids]; C/=abs(C).max(axis=0)
    return np.rint(C*(1<<25)).astype(np.int64)
def floor_table(p,N):
    """At x=-1+2k/N return floor(S phi_i(x)) exactly for binary64 c,w."""
    assert N>0 and N&(N-1)==0
    tab=np.empty((N+1,len(p)),dtype=np.int64)
    M=[]
    for j,(c,w) in enumerate(p):
        c,w=F(float(c)),F(float(w));den=max(c.denominator,w.denominator,N)
        assert all(den%d==0 for d in (c.denominator,w.denominator,N))
        C=int(c*den);W=int(w*den); d2=den**2;d4=d2*d2
        W2=W**2;A=S*W2; step=(2*den)//N
        tab[:,j]=[(A*(d2-x*x)**2)//(d4*((x-C)**2+W2)) for x in range(-den,den+1,step)]
        M.append(math.ceil(8+8/w+2/(w*w)))
    assert tab.min()>=0 and tab.max()<=S
    return tab,M
def verify(p,C,N):
    """Upper bound endpoint magnitude + linear-chord second-derivative remainder."""
    n=len(p);assert C.shape==(n,n+1)
    tab,M=floor_table(p,N)
    mass=abs(C).sum(axis=0)
    # NumPy int64 arithmetic below is exact under these *a priori* limits.
    assert 2*S*int(mass.max()) < 2**62
    Y=abs(tab@C)
    peaks=np.maximum(0,Y.max(axis=0)-mass);assert peaks.min()>0
    curvs=[sum(int(M[i])*abs(int(C[i,j])) for i in range(n)) for j in range(n+1)]
    e=np.array([(S*k+2*N*N-1)//(2*N*N) for k in curvs],dtype=np.int64)
    assert (S+1)*int(mass.max())+int(e.max())<2**63
    upper=np.maximum(Y[1:],Y[:-1])+mass+e
    # Float chooses a candidate bound; the returned claim is verified exactly.
    worst=np.partition(upper/peaks,-2,axis=1)[:,-2].max()
    k=int(np.floor(DEN/worst))
    while k>DEN:
        lim=np.array([int(v)*DEN//k for v in peaks],dtype=np.int64)
        if ((upper>lim).sum(axis=1)<=1).all(): break
        k-=1
    return max(k,DEN)
def load():
    d=np.load(DATA/'design.npz')
    ops=json.loads((DATA/'operators.json').read_text())
    with CERT.open() as f: U={(int(r['seed']),int(r['n']),r['method']):float(r['lambda_upper']) for r in csv.DictReader(f)}
    return d,ops,U
def main(ranks,seeds,N):
    d,ops,U=load()
    out=HERE/'witnesses';out.mkdir(exist_ok=True)
    rows=[]; cache={}
    for op in ops:
        s,n,m=op['seed'],op['n'],op['method']
        if s not in seeds or n not in ranks: continue
        cols=tuple(op['cols']);key=(s,cols)
        if key not in cache:
            p=d['train'+str(s)][list(cols)]
            C=propose(p)
            k=verify(p,C,N)
            file=out/f"s{s}_n{n}_{m}.json"
            payload=dict(seed=s,n=n,columns=list(cols),N=N,integer_weights=C.tolist(),
                         bound_numerator=k,bound_denominator=DEN,design_sha256=digest(DATA/'design.npz'))
            file.write_text(json.dumps(payload,separators=(',',':'))+'\n',encoding='utf8')
            cache[key]=(k,file.name)
            print(s,n,m,'L=',k/DEN,flush=True)
        k,file=cache[key];L=k/DEN
        rows.append(dict(seed=s,n=n,method=m,witness=file,lambda_star_lower=L,
                         lambda_selector_upper=U[s,n,m],ratio_upper=math.nextafter(float(F(U[s,n,m])/F(k,DEN)),math.inf)))
    name='bounds' if len(rows)==175 else 'bounds_'+'-'.join(map(str,ranks))+'_s'+'-'.join(map(str,seeds))
    with (HERE/f'{name}.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=rows[0]);wr.writeheader();wr.writerows(rows)
    print('unique seed/spaces',len(cache),'operator rows',len(rows),flush=True)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--ranks',nargs='+',type=int,default=[5,10,15,20,25,30,40])
    ap.add_argument('--seeds',nargs='+',type=int,default=[1,2,3,4,5]);ap.add_argument('--cells',type=int,default=16384)
    a=ap.parse_args();main(a.ranks,a.seeds,a.cells)
