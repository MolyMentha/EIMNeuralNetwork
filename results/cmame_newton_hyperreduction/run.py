"""Run the locked finite-element thermal-fin benchmark. py run.py"""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
import csv, hashlib, json
from pathlib import Path
import numpy as np
from scipy.linalg import solve_banded, qr
from scipy.stats import qmc

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/'protocol.json').read_text())
M=P['mesh_elements']; R=P['state_pod_rank']; K=P['thermal_conductivity']; ranks=P['collateral_ranks']
def sha(a):return hashlib.sha256(np.ascontiguousarray(a,dtype='<f8').tobytes()).hexdigest()
def design(n,seed):
    b=np.array(P['parameter_bounds'])
    return b[:,0]+(b[:,1]-b[:,0])*qmc.LatinHypercube(3,seed=seed).random(n)
def grid(m):return np.arange(1,m)/m
def coeff(x,mu):return 4+36/(1+((x-mu[0])/mu[1])**2)
def load(x):return 1+.35*np.cos(2*np.pi*x)
def applyK(u,m):
    out=2*u.copy()
    out[:-1]-=u[1:];out[1:]-=u[:-1]
    return K*m*out
def l2(u):
    return np.sqrt((2*np.sum(u*u,axis=0)+np.sum(u[1:]*u[:-1],axis=0))/(3*(len(u)+1)))
def energy(u):
    u=np.concatenate((np.zeros_like(u[:1]),u,np.zeros_like(u[:1])))
    return np.sqrt(K*(len(u)-1)*np.sum(np.diff(u,axis=0)**2,axis=0))
def newton(initial,rhs,res,jac,solver):
    z=initial.copy(); scale=np.linalg.norm(rhs);backs=0; calls=0
    for it in range(P['max_newton']+1):
        a=res(z);calls+=1; f=np.linalg.norm(a)
        if f<=P['newton_tolerance']*scale: return z,True,it,backs,calls,f/scale
        if it==P['max_newton']:break
        step=solver(jac(z),-a)
        for j in range(P['backtracks']+1):
            t=2.**(-j); pp=z+t*step
            resid=np.linalg.norm(res(pp));calls+=1
            if resid<=(1-P['armijo_residual']*t)*f:
                z=pp;backs+=j;break
        else:break
    return z,False,it,backs,calls,f/scale
def fom(mu,m):
    x=grid(m); b=coeff(x,mu); h=1/m; rhs=h*load(x)*mu[2]
    def jac(z):
        ab=np.zeros((3,m-1));ab[0,1:]=-K*m;ab[2,:-1]=-K*m;ab[1]=2*K*m+3*h*b*z*z
        return ab
    return newton(np.zeros_like(x),rhs,lambda z:applyK(z,m)+h*b*z**3-rhs,
                  jac,lambda A,d:solve_banded((1,1),A,d))
def extend(u,m,z):return np.interp(z,np.arange(m+1)/m,np.r_[0.,u,0.])
def Hmat(B,S,A=None):
    if A is None:A=B
    return np.linalg.solve(B[S].T,A.T).T
def swap(B,rr):
    rr=list(rr);count=0
    while True:
        H=Hmat(B,rr);i,j=np.unravel_index(np.argmax(abs(H)),H.shape)
        if abs(H[i,j])<=P['exchange_tau']:return list(rr),count
        assert i not in rr
        rr[j]=int(i);count+=1
        assert count<400
def enrich(A,stage):
    cols=[];rr=[];saved={};total=0
    for n in range(1,max(ranks)+1):
        resid=A if not cols else A-Hmat(A[:,cols],rr)@A[rr]
        i,j=np.unravel_index(np.argmax(abs(resid)),resid.shape)
        assert int(j) not in cols and int(i) not in rr
        cols.append(int(j));rr.append(int(i))
        if stage: rr,k=swap(A[:,cols],rr);total+=k
        if n in ranks:saved[n]=(list(cols),list(rr),total)
    return saved
def selectors(B):
    standard=enrich(B,False);stage=enrich(B,True)
    for n in ranks:
        c,s,_=standard[n];Q=qr(B[:,c],mode='economic')[0]
        q=qr(Q.T,pivoting=True,mode='economic')[2][:n].tolist()
        t,ns=swap(B[:,c],s);qt,nq=swap(B[:,c],q)
        yield n,{'standard':(c,s,0),'post':(c,t,ns),'qdeim':(c,q,0),
                 'qdeim_guarded':(c,qt,nq),'stage':stage[n]}
def phase(idx):
    rng=np.random.default_rng(81731+idx)
    return 2*np.pi*rng.random(2)
def noise(x,idx):
    a,b=phase(idx)
    return .5*(np.sin(2*np.pi*13*x+a)+np.cos(2*np.pi*29*x+b))
def rom(mu,row,basis,Kred,F,T,ns):
    # No full-grid assembly here. For a reduced model row, basis, T and ns
    # contain ONLY n row coordinates, n state rows, r*n entries and n noises.
    b=coeff(row,mu);rhs=F*mu[2]
    def res(a):
        v=basis@a
        return Kred@a +T@(b*v**3+ns)-rhs
    def jac(a):
        v=basis@a
        return Kred+T@((3*b*v**2)[:,None]*basis)
    return newton(np.zeros(Kred.shape[0]),rhs,res,jac,np.linalg.solve)
def csvout(name,rows):
    with (HERE/name).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
    x=grid(M);xp=np.r_[0.,(np.arange(M)+.5)/M,1.]
    tests=design(P['n_test'],P['test_seed'])
    refs=[fom(p,M) for p in tests];refs2=[fom(p,P['refinement_elements']) for p in tests]
    assert all(z[1] for z in refs+refs2)
    truth=np.stack([z[0] for z in refs])
    fs=[]; cfg=[];records=[]; exact=[]; operators=[]; init={}
    for j,(p,ans,fine) in enumerate(zip(tests,refs,refs2)):
        d=extend(ans[0],M,grid(P['refinement_elements']))-fine[0]
        fs.append(dict(test=j,fom_iters=ans[2],fine_iters=fine[2],mesh_l2=l2(d)/l2(fine[0]),
            mesh_energy=energy(d)/energy(fine[0]),fom_residual=ans[-1]))
    for seed in P['training_seeds']:
        train=design(P['n_train'],seed); training=[fom(p,M) for p in train]; assert all(z[1] for z in training)
        Y=np.column_stack([z[0] for z in training])
        B=np.column_stack([coeff(x,p)*u**3 for p,u in zip(train,Y.T)])
        probes=np.column_stack([coeff(xp,p)*extend(u,M,xp)**3 for p,u in zip(train,Y.T)])
        V=np.linalg.svd(Y,full_matrices=False)[0][:,:R] # constant lumped weights
        Kr=V.T@applyK(V,M);F=V.T@load(x)/M;rh=abs(B).max()
        models=list(selectors(B))
        init[str(seed)]=dict(train_sha256=sha(train),state_sha256=sha(Y),snapshot_sha256=sha(B),noise_scale=float(rh))
        podcoords=[]
        for j,(p,u) in enumerate(zip(tests,truth)):
            ans=rom(p,x,V,Kr,F,V.T/M,np.zeros_like(x))
            assert ans[1]
            v=V@ans[0];podcoords.append(ans[0]);d=v-u
            exact.append(dict(seed=seed,test=j,l2=l2(d)/l2(u),energy=energy(d)/energy(u),iterations=ans[2],residual=ans[-1]))
        np.savez_compressed(HERE/f'seed_{seed}.npz',train=train,V=V,states=Y,tests=tests,truth=truth,
                 podcoords=podcoords,Kr=Kr,F=F)
        for n,configs in models:
            for method,(c,s,nswap) in configs.items():
                A=B[:,c];H=Hmat(A,s); Hp=Hmat(A,s,probes[:,c])
                operators.append(dict(seed=seed,n=n,method=method,columns=c,rows=s,exchanges=nswap))
                T=V.T@H/M;VS=V[s]; row=x[s]; nv=H.shape[1]
                common=dict(seed=seed,n=n,method=method)
                cfg.append(dict(**common,swaps=nswap,lambda_grid=np.max(abs(H).sum(axis=1)),
                  lambda_probe=np.max(abs(Hp).sum(axis=1)),entry_max=np.max(abs(H)),identity_defect=np.max(abs(H[s]-np.eye(n)))))
                for j,(p,u) in enumerate(zip(tests,truth)):
                    gn=coeff(x,p)*u**3; gp=coeff(xp,p)*extend(u,M,xp)**3
                    trunc=np.linalg.norm(H@gn[s]-gn)/np.linalg.norm(gn)
                    ptrunc=np.linalg.norm(Hp@gn[s]-gp)/np.linalg.norm(gp)
                    for eta in P['relative_noise_levels']:
                        perturb=eta*rh*noise(row,j)
                        a,ok,it,bt,nres,fr=rom(p,row,VS,Kr,F,T,perturb)
                        v=V@a;d=v-u
                        if eta==0:clean=v.copy()
                        records.append(dict(**common,test=j,eta=eta,converged=int(ok),iters=it,backtracks=bt,res_eval=nres,
                           sensor_count=nv,force_scalars=nres*nv,tangent_scalars=(it if ok else -1)*nv,relative_residual=fr,
                           l2=l2(d)/l2(u),energy=energy(d)/energy(u),response_shift=l2(v-clean)/l2(u),
                           truncated_nonlinear_l2=trunc,probe_nonlinear_l2=ptrunc))
        print('finished seed',seed,flush=True)
    csvout('fom.csv',fs);csvout('pod.csv',exact);csvout('operators.csv',cfg);csvout('raw.csv',records)
    (HERE/'nodes.json').write_text(json.dumps(operators),encoding='utf-8')
    (HERE/'data_manifest.json').write_text(json.dumps(dict(test_sha256=sha(tests),training=init),indent=2),encoding='utf-8')
if __name__=='__main__':main()
