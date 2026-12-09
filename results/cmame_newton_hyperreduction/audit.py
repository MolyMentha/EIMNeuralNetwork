"""Independent numerical audit of saved states/operators. Does not import the runner."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):os.environ[key]='1'
import csv,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy.linalg import qr
from scipy.stats import qmc

D=Path(__file__).resolve().parent
P=json.loads((D/'protocol.json').read_text());M=P['mesh_elements'];r=P['state_pod_rank']
def load(name):
    with (D/name).open() as f: return list(csv.DictReader(f))
def digest(v):return hashlib.sha256(np.asarray(v,dtype='<f8',order='C').tobytes()).hexdigest()
ops=json.loads((D/'nodes.json').read_text());raw=load('raw.csv'); stats=load('operators.csv')
testrows=load('fom.csv');pod=load('pod.csv')
manifest=json.loads((D/'data_manifest.json').read_text())
def ky(o):return int(o['seed']),int(o['n']),o['method']
rec={ky(o):o for o in ops};reported={ky(o):o for o in stats}
meas={(*ky(o),int(o['test']),float(o['eta'])):o for o in raw}
assert len(rec)==len(ops)==len(reported)==5*3*5
assert len(meas)==len(raw)==5*3*5*40*2
assert len(pod)==5*40 and len(testrows)==40
worst_jac=worst_res=worst_temp=worst_probes=0.;replays=0
x=np.arange(1,M)/M;xpro=(np.arange(M)+.5)/M;b=np.array(P['parameter_bounds'])
def params(n,s):return qmc.scale(qmc.LatinHypercube(3,seed=s).random(n),b[:,0],b[:,1])
def rhs(t): return (1+.35*np.cos(2*np.pi*x))*t[2]/M
def beta(t,y):return 4+36*t[1]**2/(t[1]**2+(y-t[0])**2)
def fdm(u):return .035*M*(2*u-np.r_[0.,u[:-1]]-np.r_[u[1:],0.])
def l2(u):return np.sqrt(np.sum(np.r_[0,u]**2+np.r_[0,u]*np.r_[u,0]+np.r_[u,0]**2)/(3*M))
def energy(u):return np.sqrt(.035*M*np.sum(np.diff(np.r_[0,u,0])**2))
for seed in P['training_seeds']:
    a=np.load(D/f'seed_{seed}.npz');V=a['V'];Y=a['states'];tr=a['train'];te=a['tests']
    assert np.allclose(params(len(tr),seed),tr,rtol=0,atol=5e-16)
    assert np.allclose(params(len(te),P['test_seed']),te,rtol=0,atol=5e-16)
    assert digest(te)==manifest['test_sha256'] and digest(tr)==manifest['training'][str(seed)]['train_sha256']
    assert not set(map(tuple,tr))&set(map(tuple,te))
    assert np.max(abs(V.T@V-np.eye(r)))<1e-12
    K=V.T@np.column_stack([fdm(v) for v in V.T])
    B=np.column_stack([beta(t,x)*u**3 for t,u in zip(tr,Y.T)])
    Yp=(np.vstack((np.zeros(Y.shape[1]),Y))+np.vstack((Y,np.zeros(Y.shape[1]))))/2
    Bp=np.column_stack([beta(t,xpro)*u**3 for t,u in zip(tr,Yp.T)])
    for t,u in zip(te,a['truth']):
        worst_res=max(worst_res,np.linalg.norm(fdm(u)+beta(t,x)*u**3/M-rhs(t))/np.linalg.norm(rhs(t)))
    assert np.max(abs(K-a['Kr']))<1e-10
    for n in P['collateral_ranks']:
        for m in P['methods']:
            key=seed,n,m;o=rec[key];s=o['rows'];c=o['columns']
            assert len(c)==len(set(c))==len(s)==len(set(s))==n
            if m!='stage':assert c==rec[(seed,n,'standard')]['columns']
            if m=='qdeim':
                # Unique orthonormal basis up to signs/rotations; here QR diagonal signs may differ.
                Q=qr(B[:,c],mode='economic')[0]
                assert set(s)==set(qr(Q.T,pivoting=True,mode='economic')[2][:n])
            U=B[:,c];H=U@np.linalg.inv(U[s]); Hp=Bp[:,c]@np.linalg.inv(U[s]);info=reported[key]
            assert np.max(abs(H[s]-np.eye(n)))<1e-9
            if m in ('post','stage','qdeim_guarded'):assert abs(H).max()<=1.050000001
            assert abs(abs(H).sum(axis=1).max()-float(info['lambda_grid']))<1e-8
            worst_probes=max(worst_probes,abs(abs(Hp).sum(axis=1).max()-float(info['lambda_probe'])))
            T=V.T@H/M;v=V[s];btest=te[3];w=a['podcoords'][3];base=np.cos(np.arange(r));g=beta(btest,x[s])
            def irr(w):return K@w+T@(g*(v@w)**3)-V.T@rhs(btest)
            jac=K+T@((3*g*(v@w)**2)[:,None]*v)
            eps=1e-5;jcheck=(irr(w+eps*base)-irr(w-eps*base))/(2*eps)
            worst_jac=max(worst_jac,np.linalg.norm(jcheck-jac@base)/np.linalg.norm(jac@base))
            # Independent Newton solution moves from the exact Galerkin reference rather than from zero.
            for j in (3,14,32):
                t=te[j];true=a['truth'][j];g=beta(t,x[s]);f=V.T@rhs(t)
                for eta in P['relative_noise_levels']:
                    rnd=np.random.default_rng(81731+j);u1,u2=2*np.pi*rnd.random(2)
                    e=eta*abs(B).max()*(np.sin(26*np.pi*x[s]+u1)+np.cos(58*np.pi*x[s]+u2))/2
                    u=a['podcoords'][j].copy()
                    for it in range(30):
                        pulse=v@u;res=K@u+T@(g*pulse**3+e)-f
                        if np.linalg.norm(res)<1e-12*np.linalg.norm(f):break
                        u-=np.linalg.solve(K+T@((3*g*pulse**2)[:,None]*v),res)
                    assert it<29
                    o2=meas[(*key,j,eta)];assert o2['converged']=='1'
                    err=V@u-true
                    worst_temp=max(worst_temp,abs(l2(err)/l2(true)-float(o2['l2'])),
                                      abs(energy(err)/energy(true)-float(o2['energy'])))
                    replays+=1
for o in raw:
    n=int(o['n'])
    assert int(o['sensor_count'])==n and int(o['force_scalars'])==n*int(o['res_eval'])
    if int(o['converged']):assert float(o['relative_residual'])<=P['newton_tolerance'] and int(o['tangent_scalars'])==n*int(o['iters'])
assert worst_res<=1.01e-10 and worst_jac<1e-8 and worst_temp<1e-8 and worst_probes<1e-8
g=defaultdict(list); gs={ky(o):o for o in stats}
for o in raw:g[int(o['n']),o['method'],float(o['eta']),int(o['seed'])].append(o)
out=[]
for n in P['collateral_ranks']:
    for m in P['methods']:
        for eta in P['relative_noise_levels']:
            vals=defaultdict(list);iters=[];fail=0;ex=0
            for s in P['training_seeds']:
                rows=g[n,m,eta,s];assert len(rows)==40
                ok=[o for o in rows if int(o['converged'])];fail+=len(rows)-len(ok)
                iters.extend([int(o['iters']) for o in ok])
                for var in ('l2','energy','response_shift','truncated_nonlinear_l2','probe_nonlinear_l2'):
                    vals[var].append(np.sqrt(np.mean([float(o[var])**2 for o in ok])))
                for var in ('lambda_grid','lambda_probe','entry_max','swaps'):
                    vals[var].append(float(gs[s,n,m][var]))
                ex+=int(gs[s,n,m]['swaps'])
            out.append(dict(n=n,method=m,eta=eta,failed=fail,total=200,median_it=np.median(iters),
                        max_it=max(iters),exchanges_all_seeds=ex,**{v:np.median(l) for v,l in vals.items()}))
with (D/'summary.csv').open('w',newline='') as f:
    wr=csv.DictWriter(f,fieldnames=list(out[0]));wr.writeheader();wr.writerows(out)
podr={}
for k in ('l2','energy'):
    podr[k]=np.median([np.sqrt(np.mean([float(o[k])**2 for o in pod if int(o['seed'])==s])) for s in P['training_seeds']])
audit=dict(complete=True,seed_count=5,total_raw_rows=len(raw),operator_count=len(rec),fom_references=40,full_galerkin_rows=len(pod),
       independent_newton_replays=replays,worst_absolute_metric_discrepancy=worst_temp,worst_relative_jacobian_fd_error=worst_jac,
       worst_fom_residual=worst_res,worst_probe_norm_difference=worst_probes,pod_median_rms=podr,exact_pod_iters=np.median([float(o['iterations']) for o in pod]),
       reference_refinement_rms={k:np.sqrt(np.mean([float(o[k])**2 for o in testrows])) for k in ('mesh_l2','mesh_energy')},
       hashes={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in [D/k for k in ('protocol.json','run.py','nodes.json','raw.csv','summary.csv')]})
(D/'audit.json').write_text(json.dumps(audit,indent=2))
print(json.dumps(audit,indent=2))
