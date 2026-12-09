"""An orthonormal Q-DEIM stress test, not the old unorthogonalized EIM example."""
import sys,os,json,csv,hashlib
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
import numpy as np
from scipy.linalg import qr
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[1]/'scripts'))
from stabilized_eim_exchange import stabilize_points
def frame(n):
    s,c=24/25,7/25
    d=s**np.arange(n); w=1.-np.arange(n)/(100*n)
    N=np.eye(n)-c*np.triu(np.ones((n,n)),1)
    T=d[:,None]*N*w[None,:]
    b=np.zeros(n);b[-1]=.90*d[-1]*w[-1]
    X=np.column_stack([T,b])
    # t > ||X||_2^2 by construction (including room for rounding).
    t=1.1*np.linalg.norm(X,ord=2)**2
    F=np.linalg.cholesky(t*np.eye(n)-X@X.T)
    k=int(np.ceil(t/(.86*d[-1]*w[-1])**2))
    A=np.column_stack([X,np.tile(F/np.sqrt(k),(1,k))]).T/np.sqrt(t)
    assert max(np.linalg.norm((F/np.sqrt(k)).T,axis=1)) < .87*d[-1]*w[-1]
    return A,b,w,k
def run():
    out=[]; suites={}
    for n in [4,8,12,16,20,24,28,32]:
        A,b,w,k=frame(n)
        gram=np.linalg.norm(A.T@A-np.eye(n),2)
        Q=qr(A,mode='economic')[0]
        ids=qr(Q.T,pivoting=True,mode='economic')[2][:n]
        assert np.array_equal(ids,np.arange(n))
        H=np.linalg.solve(Q[ids].T,Q.T).T
        bounds=np.abs(H).sum(axis=1); lam=bounds.max()
        wbound=.90*w[-1]/w[0]*(1.+7/25)**(n-1)
        assert np.max(np.abs(Q.T@Q-np.eye(n)))<1e-12 and gram<1e-11 and bounds[n]>=wbound*(1-1.e-10)
        res=stabilize_points(Q,ids,1.05)
        HH=np.linalg.solve(A[res.rows].T,A.T).T
        identity=np.max(np.abs(HH[res.rows]-np.eye(n)))
        assert np.max(abs(HH))<=1.05*(1+1e-9) and np.max(np.abs(HH-res.cardinal))<5e-9
        assert res.lebesgue<=1.05*n*(1+1e-10)
        out.append(dict(n=n,M=len(A),repeat=k,orth_frame_defect=gram,analytical_witness_lower=wbound,
                   qdeim_lambda=lam,witness_value=bounds[n],qdeim_max_cardinal=np.abs(H).max(),
                   guard_lambda=res.lebesgue,guard_max_cardinal=res.hmax,swaps=len(res.exchanges),
                   scans=len(res.exchanges)+1,identity_error=identity))
        suites[n]=dict(qdeim_rows=ids.tolist(),guard_rows=res.rows.tolist(),frame_sha256=hashlib.sha256(A.tobytes()).hexdigest())
        print(out[-1],flush=True)
    with (HERE/'kahan.csv').open('w',newline='') as f:
        wr=csv.DictWriter(f,fieldnames=out[0].keys());wr.writeheader();wr.writerows(out)
    (HERE/'kahan_pivots.json').write_text(json.dumps(suites,indent=1)+'\n')
if __name__=='__main__':run()
