"""Independent direct solves for selected trained readouts, no adjoint used."""
from pathlib import Path
import csv,json
import build_response as fe
from scipy.sparse.linalg import splu
from scipy.linalg import solve
import numpy as np
import h5py

def read(file):
    with file.open(newline='') as f:return list(csv.DictReader(f))
def main():
    base=Path(__file__).resolve().parent; data=base.parent/'data'
    seed=1; rank=20; cid=49; eta=.01
    des=np.load(data/'design.npz')
    def F(x,param):return fe.profile(x[:,None],*param.T)
    X=des['x'];train=des['train'+str(seed)];params=des['test']
    case_ref={r['method']:r for r in read(data/'case_errors.csv') if
        r['mesh']=='refined' and int(r['seed'])==seed and int(r['n'])==rank and int(r['case'])==cid}
    with h5py.File(fe.SRC) as f:
        p=f['p3Ref/geom/node'][:].T;t=f['p3Ref/geom/elem'][:].T.astype(int)-1
    p,t=fe.refine(p,t);xyz,te=fe.p3(p,t);n=len(xyz);area,G=fe.area_grad(p,t)
    K=fe.stiffness(te,n,area,G);d=abs(abs(xyz[:,0])-1)<1e-12
    free=np.flatnonzero(np.repeat(~d,2)); A=K[free][:,free].tocsc()
    lu=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    J,_=fe.arc_vector(p,t,te,n,G,16);x,T=fe.top_rule(p,t,te,n,24)
    U0=np.zeros(2*n);U0[::2]=np.where(d,xyz[:,0],0.)
    b0=-(K@U0)[free];j0=J@U0
    # Solve full nonhomogeneous problem separately for each applied physical load.
    def direct(g,hom=False):
        g=np.asarray(g); scalar=g.ndim==1
        if scalar:g=g[:,None]
        f=(T.T@g)[free]
        if not hom:f+=b0[:,None]
        # Bounded RHS block avoids unusually slow large dense TRSM/backsolves.
        result=np.concatenate([J[free]@lu.solve(f[:,i:i+4]) for i in range(0,f.shape[1],4)])
        if not hom:result+=j0
        return result.item() if scalar else result
    target=fe.profile(x,*params[cid]);full=direct(target); res=[]
    all_ops=json.loads((data/'operators.json').read_text())
    for o in all_ops:
        if o['seed']!=seed or o['n']!=rank:continue
        m=o['method'];ids=o['rows'];col=train[o['cols']]
        B=F(X[ids],col);H=solve(B.T,F(x,col).T).T; yy=fe.profile(X[ids],*params[cid])
        # Each column H[:,i] is the complete top-edge traction produced by
        # one unit sensor perturbation. Assemble/solve the PDE for every one.
        a=direct(H,hom=True)
        noise=eta*np.sign(a)
        jminus,jclean,jplus=direct(H@np.column_stack((yy-noise,yy,yy+noise)))
        gain=abs(a).sum();worst=max(abs(full-jminus),abs(full-jplus))
        row=case_ref[m]
        metrics={'full_ref':abs(full-float(row['full_J'])),'clean':abs(jclean-float(row['reconstructed_J'])),
                 'gain':abs(gain-float(row['gain'])),'worst':abs(worst-float(row['worst_eta_1e_2'])),
                 'plus_gain_identity':abs((jplus-jclean)-eta*gain),'minus_gain_identity':abs((jclean-jminus)-eta*gain)}
        assert max(metrics.values())<1e-8
        res.append(dict(method=m,full_reference=full,clean=jclean,noise_minus=jminus,noise_plus=jplus,
                        gain_direct= gain,worst_total_direct=worst,delta=metrics))
    assert len(res)==5
    refs=read(data/'references.csv')
    vals={mesh:sorted((r for r in refs if r['mesh']==mesh),key=lambda r:int(r['case'])) for mesh in ('native','refined')}
    x1=np.array([float(r['increment']) for r in vals['native']]); x2=np.array([float(r['increment']) for r in vals['refined']]); dx=x2-x1
    assert len(x1)==len(x2)==231
    info={'status':'passed','seed':seed,'rank':rank,'case':cid,'target_center_width':params[cid].tolist(),'eta':eta,'reference_mesh':'refined',
          'extra_direct_solves':int(1+5*(rank+3)),'validation':res,'max_table_or_identity_discrepancy':max(max(r['delta'].values()) for r in res),
          'intermesh_increment_RMS':np.sqrt(np.mean(dx**2)),'increment_RMS_refined':np.sqrt(np.mean(x2**2)),
          'intermesh_increment_rel_RMS':np.linalg.norm(dx)/np.linalg.norm(x2),'max_abs_intermesh_increment':abs(dx).max(),
          'case_intermesh_max':int(abs(dx).argmax()),'inputs_sha256':{q:fe.sha(data/q) for q in ['design.npz','case_errors.csv','operators.json','references.csv']},
          'source_sha256':fe.sha(__file__)}
    (base/'full_response_checks.json').write_text(json.dumps(info,indent=2),encoding='utf8')
    print(json.dumps({k:v for k,v in info.items() if k not in ('validation','inputs_sha256')},indent=2))
if __name__=='__main__':main()
