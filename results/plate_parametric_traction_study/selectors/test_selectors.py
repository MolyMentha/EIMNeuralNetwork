"""Independent algebra checks and 5-seed planted-protocol smoke test (no FE outputs)."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import json
from pathlib import Path
import scipy
import scipy.linalg as la
from scipy.stats import qmc
import numpy as np
from traction_selectors import METHODS,build_selectors,strong_rrqr,exchange

def _logvol(M):
    return np.log(abs(np.diag(la.qr(M,mode="economic")[1]))).sum()

def verify():
    rng=np.random.default_rng(937)
    families=[]
    for lower_rank in (False,True):
        found=False
        for rep in range(200):
            M=rng.normal(size=(7 if lower_rank else 4,11))
            k=4; f=1.01
            rows,cert=strong_rrqr(M,k,f)
            if not cert['history']: continue
            found=True
            perm=la.qr(M,mode='economic',pivoting=True)[2][:k].copy()
            for i,j,pred in cert['history']:
                old=_logvol(M[:,perm])
                perm[np.flatnonzero(perm==i)[0]]=j
                assert abs(np.exp(_logvol(M[:,perm])-old)-pred)<1e-11
            assert np.array_equal(rows,perm)
            maxswap=0
            base=_logvol(M[:,rows])
            for i in range(k):
                for j in set(range(M.shape[1]))-set(rows):
                    p=rows.copy();p[i]=j
                    maxswap=max(maxswap,np.exp(_logvol(M[:,p])-base))
            assert abs(maxswap-cert['rrqr_bound'])<1e-11 and maxswap<=f+1e-11
            assert cert['rrqr_sigma_ratio']+1e-12>=cert['rrqr_sigma_lower_bound']
            if lower_rank: assert cert['rrqr_max_trailing_column_norm']>1e-5
            families.append(dict(ambient_rows=len(M),k=k,swaps=len(cert['history']),
                                  exhaustive_swap_max=maxswap,rrqr_certificate=cert['rrqr_bound']))
            break
        assert found, "Test must cover actual post-CPQR swaps"
    # Tensor weights are not needed here: 1D affine patch, no-gain zero source.
    x=np.linspace(-1,1,17)
    try: build_selectors(np.zeros((17,3)),[1],x)
    except ArithmeticError: pass
    else: raise RuntimeError("Missing rank-exhaustion failure")
    # Finite-grid Cramer cardinal extension and basis-invariance checks.
    T=rng.normal(size=(27,15)); rec=build_selectors(T,range(1,7),np.arange(27),tau=1.05)
    max_diff=0.
    for n in range(1,7):
        for name in METHODS:
            D=rec[name,n]; i,j=D['rows'],D['cols']
            A=T[:,j]; H=la.solve(A[i].T,A.T).T; assert len(set(i))==len(set(j))==n
            assert np.max(abs(H[i]-np.eye(n)))<1e-11
            assert np.max(abs(H@A[i]-A))<1e-11
            assert abs(abs(H).sum(axis=1).max()-D['lambda_candidate'])<1e-11
            if name!='stage': assert np.array_equal(j,rec['standard',n]['cols'])
            if name in ('post','stage','srrqr'): assert abs(H).max()<=1.05+1e-12
            if name=='srrqr':
                # Same initialization and threshold as strong RRQR on a full-row-rank n x M.
                # Exchange may take a different tied branch only; chosen fixture has no tie.
                ids,h=exchange(_orth(A),rec['qdeim',n]['rows'],1.05)
                assert np.array_equal(ids,i)
                assert D['rrqr_factor_reconstruction']<1e-13
            if n<6 and name in ('standard','stage'):
                # Independently form native snapshot residual on current finalized nodes.
                res=T-H@T[i]; cc=int(np.max(abs(res),axis=0).argmax())
                rr=int(abs(res[:,cc]).argmax())
                N=rec[name,n+1]
                assert cc==N['cols'][-1]
                if name=='standard': assert rr==N['rows'][-1]
                else: assert rr==N['stage_history'][-1][2]
    smoke=[]; range_n=[5,10,15,20,25,30,40]
    x=np.sort(np.cos(np.arange(513)*np.pi/512))
    for s in range(1,6):
        lhs=qmc.LatinHypercube(2,seed=s).random(256)
        c=-.8+1.6*lhs[:,0]; w=.075+.275*lhs[:,1]
        T=(1-x[:,None]**2)**2*w**2/((x[:,None]-c)**2+w**2)
        d=build_selectors(T,range_n,x)
        assert set(d)=={(name,n) for name in METHODS for n in range_n}
        for n in range_n:
            assert np.array_equal(d['post',n]['cols'],d['standard',n]['cols'])
            for m in ('post','stage','srrqr'):
                assert d[m,n]['cardinal_max']<=1.05+2e-11
        smoke.append(dict(seed=s,maximum_rank=40,weakest_stage_pivot=min(d['stage',n]['training_pivot'] for n in range_n),
                        max_cond=max(v['cond_nodes'] for v in d.values()),max_cardinal_defect=max(v['cardinal_defect'] for v in d.values()),
                        post_rank40_swaps=d['post',40]['exchanges'],stage_rank40_cumulative=d['stage',40]['exchanges'],
                        srrqr_rank40_swaps=d['srrqr',40]['exchanges']))
    return dict(status='passed',exhaustive_volume_checks=families,
                replayed_ordinary_and_stage_residual_pivots=True,
                protocol_preflight=smoke,numpy=np.__version__,scipy=scipy.__version__)

def _orth(A): return la.qr(A,mode='economic')[0]

if __name__=='__main__':
    a=verify()
    (Path(__file__).resolve().parent/'test_audit.json').write_text(json.dumps(a,indent=2)+'\n')
    print(json.dumps(a,indent=2))
