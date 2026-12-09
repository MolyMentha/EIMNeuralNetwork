"""Independent endpoint audit using frozen poles, SVD orthonormalization and closed forms.
Does not redo EIM greedy selection and does not write to previous result folders.
"""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from fractions import Fraction as F
import json,hashlib
import numpy as np
from scipy.linalg import qr
from scipy.stats import qmc
import pandas as pd
HERE=Path(__file__).resolve().parent
def grid(m,seed):return 2*qmc.Sobol(2,scramble=True,seed=seed).random_base2(int(np.log2(m)))-1
def atoms(x,z,scale):
    a,b=x.T
    return ((1-a*a)*(1-b*b))[:,None]/((z[:,0]-a[:,None])*(z[:,1]-b[:,None]))/scale
def audit():
    f=pd.read_csv(HERE/'paired_metrics.csv').set_index(['experiment','seed','n','method'])
    jj=json.loads((HERE/'paired_designs.json').read_text()); checks=[]
    for k,payload in jj.items():
        typ,ss=k.split('_');s=int(ss);isnoise=typ=='noise'
        n,nt,offset,pt=(80,2048,73000,91000) if isnoise else (50,1024,5000,9000)
        t,g=grid(nt,s+offset),grid(32768,s+pt)
        for x,idname in [(t,'train_sha256'),(g,'probe_sha256')]:
            assert hashlib.sha256(x.tobytes()).hexdigest()==payload[idname]
        z=np.array(payload['poles'],dtype=float).view(complex)
        A=atoms(t,z,payload['scale']);T=atoms(g,z,payload['scale'])
        qs=np.linalg.svd(A,full_matrices=False)[0]
        ids=qr(qs.conj().T,mode='economic',pivoting=True)[2][:n]
        assert list(ids)==payload['configs'][str(n)]['Q-DEIM']
        for m in ['Q-DEIM','Q-DEIM+guard']:
            idx=payload['configs'][str(n)][m]; row=f.loc[typ,s,n,m]
            h=np.linalg.solve(A[idx].conj().T,T.conj().T).conj().T
            val=np.max(np.abs(h).sum(axis=1))
            err=abs(val-row.lambda_test)/val
            assert err<1e-7
            if m.endswith('guard'):
                c=np.linalg.solve(qs[idx].conj().T,qs.conj().T).conj().T
                assert np.abs(c).max()<1.05+1e-8
            checks.append(err)
    # Independent exact lower bound: the triangular recurrence solves T c=b
    # for the witness coefficients, using only rational arithmetic.
    kahan=pd.read_csv(HERE/'kahan.csv').set_index('n')
    for n in kahan.index:
        s,c=F(24,25),F(7,25)
        weights=[1-F(j,100*n) for j in range(n)]
        d=F(9,10)*weights[-1]; w=[F(0)]*n
        for j in reversed(range(n)): w[j]=(d if j==n-1 else c*sum(w[j+1:]))
        value=sum(wj/sj for wj,sj in zip(w,weights))
        assert value>=F(9,10)*weights[-1]*(1+c)**(n-1)
        assert abs(float(value)/kahan.loc[n,'witness_value']-1)<1e-11
        assert kahan.loc[n,'guard_lambda']<=1.05*n
    print('PASS:',len(checks),'full endpoint norms;',len(jj),'SVD-Q pivot reconstructions; 8 exact rational witnesses.')
    (HERE/'independent_audit.json').write_text(json.dumps(dict(endpoint_norms=len(checks),
        svd_qdeim_pivot_reconstructions=len(jj),exact_rational_witnesses=len(kahan),
        max_relative_reconstructed_error=max(checks)),indent=2)+'\n')
if __name__=='__main__':audit()
