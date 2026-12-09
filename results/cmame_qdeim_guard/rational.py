"""Replay the fixed trial spaces, archive-control metrics, and add Q-DEIM selectors.
Usage: py -B rational.py. No old data are overwritten.
"""
import os,sys
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[k]='1'
sys.dont_write_bytecode=True
from pathlib import Path
from hashlib import sha256
import json
import numpy as np,pandas as pd,scipy
from scipy.linalg import qr
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
import run_stabilized_eim_core_experiments as core
import run_stabilized_eim_adversarial_noise as noise
from stabilized_eim_exchange import stabilize_points,cardinal_matrix
def hash_file(p):return sha256(p.read_bytes()).hexdigest()
def hash_array(a):return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def run():
    metrics=[]; checks=[]; designs={}; paths={}
    for typ,nt,ofs1,ofs2,widths,path in [
        ('rational',1024,5000,9000,[5,10,15,20,25,30,40,50],ROOT/'results/stabilized_eim_full/e1_e2_rational_metrics.csv'),
        ('noise',2048,73000,91000,[10,20,40,60,80],ROOT/'results/stabilized_eim_adversarial_noise/adversarial_noise_raw.csv')]:
        ar=pd.read_csv(path).set_index(['seed','n','method']);paths[typ]=hash_file(path)
        for s in range(1,11):
            tr=core.sobol_points(nt,s+ofs1);te=core.sobol_points(32768,s+ofs2)
            u,v=core.smooth_target(tr),core.smooth_target(te)
            a=core.select_randomized_eim(tr,te,max(widths),s,stage_tau=None)
            key=f'{typ}_{s}';designs[key]=dict(poles=a['poles'].view(float).tolist(),scale=a['scales'].tolist(),
                    train_sha256=hash_array(tr),probe_sha256=hash_array(te),configs={})
            for n in widths:
                A=a['A_train'][:,:n]; T=a['A_test'][:,:n]
                U=qr(A,mode='economic')[0]
                ids=qr(U.conj().T,mode='economic',pivoting=True)[2][:n]
                guard=stabilize_points(U,ids,1.05)
                locs={'Q-DEIM':ids,'Q-DEIM+guard':guard.rows,
                      'Standard EIM':a['row_history'][n-1],'CPQR':core.cpqr_rows(A)}
                designs[key]['configs'][n]={k:x.tolist() for k,x in locs.items()}
                for m,rows in locs.items():
                    ex=len(guard.exchanges) if m.endswith('guard') else 0
                    if typ=='rational':
                        row=core.metrics_row(experiment=typ,method=m,seed=s,n=n,tau=1.05 if ex or m.endswith('guard') else np.nan,
                                A_train=A,A_test=T,rows=rows,train_values=u,test_values=v,exchanges=ex)
                        compare=['cond_B','relative_l2','lambda_train','lambda_test','hmax_train']
                    else:
                        # Archived random-phase draws used a method-name seed. For all three
                        # QR-based methods use the stored CPQR seed so Q/guard/no-op agree.
                        name='CPQR' if m.startswith('Q-DEIM') else m
                        row=noise.configuration_row(method=name,seed=s,n=n,tau=1.05 if m.endswith('guard') else np.nan,
                                A_train=A,A_test=T,rows=rows,exchanges_stage=ex,exchanges_total=ex,
                                random_draws=64,random_rows=8192)
                        row.update(method=m,exchanges=ex)
                        compare=['cond_B','random_gain_q95','adversarial_gain','lambda_train','lambda_test','hmax_train']
                    row.update(experiment=typ,n_train=nt,n_probe=32768,scans=1+ex if m.endswith('guard') else 0,
                               cond_selected_orthobasis=np.linalg.cond(U[rows]),orthogonality_error=np.linalg.norm(U.conj().T@U-np.eye(n),ord=2))
                    metrics.append(row)
                    if m in ('Standard EIM','CPQR'):
                        old=ar.loc[(s,n,m)]
                        for metric in compare:
                            now=float(row[metric]);prior=float(old[metric]);rel=abs(now-prior)/abs(prior)
                            checks.append(dict(experiment=typ,seed=s,n=n,method=m,metric=metric,old=prior,replay=now,relative_diff=rel))
                print(typ,s,n,'swaps',len(guard.exchanges),flush=True)
            pd.DataFrame(metrics).to_csv(HERE/'paired_metrics.csv',index=False)
            pd.DataFrame(checks).to_csv(HERE/'replay_checks.csv',index=False)
    (HERE/'paired_designs.json').write_text(json.dumps(designs,separators=(',',':'))+'\n')
    f=pd.DataFrame(metrics); c=pd.DataFrame(checks)
    f.groupby(['experiment','n','method']).median(numeric_only=True).to_csv(HERE/'median.csv')
    assert len(f)==520 and len(f.drop_duplicates(['experiment','seed','n','method']))==520
    assert c.relative_diff.max()<1e-6, c[c.relative_diff>1e-6].head()
    g=f[f.method=='Q-DEIM+guard']; assert (g.hmax_train<=1.05*(1+1e-9)).all() and (g.lambda_train<=1.05*g.n*(1+1e-9)).all()
    assert f.adversarial_identity_error.dropna().max()<2e-12 and f.orthogonality_error.max()<1e-12
    (HERE/'paired_audit.json').write_text(json.dumps(dict(relative_diff_max=c.relative_diff.max(),control_metric_checks=len(c),
        source_input_sha256=paths,source_script_sha256={k:hash_file(ROOT/'scripts'/k) for k in ('run_stabilized_eim_core_experiments.py',
        'run_stabilized_eim_adversarial_noise.py','stabilized_eim_exchange.py')},observations=len(f),
        seed_count=10,orthogonality_max=f.orthogonality_error.max(),numpy=np.__version__,scipy=scipy.__version__),indent=2)+'\n')
if __name__=='__main__':run()
