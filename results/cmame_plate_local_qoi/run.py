"""Two mesh, held-out plate study of the hole-crown hoop stress. Run: py -B run.py
Only new files under this directory are written. Reference and mesh are not modified.
"""
import os, sys, json, csv, gzip, hashlib, platform
sys.dont_write_bytecode = True
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'): os.environ[k]='1'
from pathlib import Path
from collections import defaultdict
from itertools import product
from contextlib import ExitStack
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/'plate_parametric_traction_study'
sys.path.insert(0,str(OLD/'fem'))
import build_response as fe
import h5py, numpy as np, scipy
from scipy.sparse.linalg import splu
from scipy.linalg import solve

def save(name,j):
    (HERE/name).write_text(json.dumps(j, indent=2)+'\n',encoding='utf8')
def read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,rows):
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def prof(x,pars):
    return fe.profile(x[:,None], *pars.T)
def rms(a):return float(np.sqrt(np.mean(a*a)))

def crown(p,t,xyz,te,grad):
    """Left and right *boundary* material element traces at the crown vertex.
    In the exact circle tangent direction sigma_tt = sigma_xx there."""
    q=np.array([0,fe.R]);vertex=int(np.argmin(np.linalg.norm(p-q,axis=1)))
    assert np.linalg.norm(p[vertex]-q)<1e-13
    ed,e,emap,c=fe.edge_map(t)
    elems,le=np.where((c[emap]==1)&(ed==vertex).any(axis=2))
    assert len(elems)==2 and elems[0]!=elems[1]
    mid=p[ed[elems,le]].mean(axis=1)
    order=np.argsort(mid[:,0]);elems=elems[order];le=le[order]
    assert mid[order[0],0]<0<mid[order[1],0]
    assert np.max(abs(np.linalg.norm(p[ed[elems,le]],axis=2)-fe.R))<1e-10
    J=np.zeros((2,2*len(xyz)));JJ=J.copy()
    for i,it in enumerate(elems):
        iz=np.flatnonzero(t[it]==vertex).item()
        _,d=fe.shape(np.eye(3)[iz])
        g=d[0]@grad[it]
        for j,el in enumerate(te[it]):
            J[i,2*el]=(fe.LAM+2*fe.MU)*g[j,0]
            J[i,2*el+1]=fe.LAM*g[j,1]
        # Independent evaluation: recover the Cartesian cubic polynomial through
        # the ten element nodes, differentiate at the vertex, avoid barycentric shape.
        dx=(xyz[te[it]]-p[vertex]);scale=np.abs(dx).max()
        a,b=(dx/scale).T
        mons=np.array([a**i*b**j for i,j in ((0,0),(1,0),(0,1),(2,0),(1,1),
                              (0,2),(3,0),(2,1),(1,2),(0,3))]).T
        g2=solve(mons.T,np.eye(10)[:,1:3])/scale
        JJ[i,2*te[it]]=(fe.LAM+2*fe.MU)*g2[:,0]
        JJ[i,2*te[it]+1]=fe.LAM*g2[:,1]
    vector_err=np.linalg.norm(J-JJ)/np.linalg.norm(J)
    assert vector_err<1e-12
    return J,JJ,dict(vertex=vertex,xy=p[vertex].tolist(),adjacent_material_boundary_elements_left_right=elems.tolist(),
        cartesian_polynomial_crosscheck_rel=vector_err)

def mesh(tag,p,t,d,ops):
    xyz,te=fe.p3(p,t); nn=len(xyz); area,g=fe.area_grad(p,t)
    J,JJ,meta=crown(p,t,xyz,te,g)
    K=fe.stiffness(te,nn,area,g)
    fixed=abs(abs(xyz[:,0])-1)<1e-12; free=np.flatnonzero(np.repeat(~fixed,2))
    u0=np.zeros(2*nn);u0[::2]=np.where(fixed,xyz[:,0],0.)
    rhs0=-(K@u0)[free]
    lu=splu(K[free][:,free].tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    u0[free]=lu.solve(rhs0); baseline=J@u0
    z=np.zeros((2*nn,2));z[free]=lu.solve(J[:,free].T)
    eqerr=float(np.linalg.norm((K@z-J.T)[free])/np.linalg.norm(J[:,free]))
    assert eqerr<1e-9
    x,T=fe.top_rule(p,t,te,nn,24);x12,T12=fe.top_rule(p,t,te,nn,12)
    w=(T@z).T;w12=(T12@z).T; fullgr=prof(x,d['test'])
    quad_err=abs(w@fullgr-w12@prof(x12,d['test'])).max()
    assert quad_err<1e-8
    # Direct solves for the pre-specified case=49, rank=20, seed=1:
    # no adjoint used in stress observation; evaluate a second, Cartesian polynomial implementation.
    Jref=JJ.mean(axis=0);baseval=float(Jref@u0); yy0=49;cx=d['x']
    def direct(vals):
        vals=np.atleast_2d(vals.T).T
        ff=(T.T@vals)[free]
        return np.concatenate([Jref[free]@lu.solve(ff[:,i:i+3]) for i in range(0,ff.shape[1],3)])
    true=direct(fullgr[:,yy0]).item();checks=[]
    valmo=w.mean(axis=0)
    for o in ops:
        if (o['seed'],o['n'])!=(1,20): continue
        pars=d['train1'][o['cols']]; X=cx[o['rows']]
        B=prof(X,pars); h=solve(B.T,prof(x,pars).T).T
        yy=prof(X,d['test'][[yy0]]).ravel()
        avec=solve(B.T,valmo@prof(x,pars))
        signs=np.sign(avec); eta=.01
        ad=direct(h)
        jmin,jclean,jmax=direct(h@np.column_stack((yy-eta*signs,yy,yy+eta*signs)))
        errors=[abs(valmo@fullgr[:,yy0]-true),abs(avec@yy-jclean),
                np.max(abs(ad-avec)),abs(np.abs(ad).sum()-abs(avec).sum()),
                abs(jmax-jclean-eta*abs(avec).sum()),abs(jclean-jmin-eta*abs(avec).sum()),
                abs(baseval-np.mean(baseline))]
        assert max(errors)<1e-8
        checks.append(dict(method=o['method'],seed=1,n=20,case=yy0,direct_clean=baseval+jclean,
            direct_true=baseval+true,direct_gain=float(abs(ad).sum()),max_discrepancy=float(max(errors))))
    assert len(checks)==5
    meta.update(dofs=nn*2,triangle_count=len(t),baseline_left_right=baseline.tolist(),
        top_quadrature_q12_vs_q24_max_abs_all_231=float(quad_err),adjoint_residual_relative=eqerr,
        direct_checks=checks,direct_test_rhs_excluding_baseline_or_adjoints=116)
    np.savez_compressed(HERE/f'{tag}.npz',x=x,component_weights=w,component_baseline=baseline)
    save(tag+'.json',meta)
    print(tag,meta['dofs'], 'J0 crown L/R',baseline,'max direct error',max(a['max_discrepancy'] for a in checks),flush=True)

def evaluate(d,ops):
    arcref=read(OLD/'data/by_operator.csv')
    arc={(a['mesh'],int(a['seed']),int(a['n']),a['method']):a for a in arcref}
    ms=[];ar=[]; refs=[];no=[]; dual=[]; leveldata={}
    test=d['test'];x=d['x']
    for tag in ('native','refined'):
        mp=np.load(HERE/f'{tag}.npz'); W=mp['component_weights'];q=mp['x'];B0=mp['component_baseline']
        inc=W@prof(q,test); rf=B0[:,None]+inc; leveldata[tag]=(q,W.mean(axis=0),B0.mean(),inc.mean(axis=0))
        for j,((c,w),l,r) in enumerate(zip(test,*rf)):
            refs.append(dict(mesh=tag,case=j,center=c,width=w,sigma_left=l,sigma_right=r,local_mean=(l+r)/2,
                          baseline=B0.mean(),increment=inc[:,j].mean(),abs_trace_jump=abs(l-r)))
    refs_cross=leveldata['refined'][3]+leveldata['refined'][2]-leveldata['native'][3]-leveldata['native'][2]
    incdiff=leveldata['refined'][3]-leveldata['native'][3]
    with gzip.open(HERE/'case_errors.csv.gz','wt',encoding='utf8',newline='') as f:
        writer=csv.writer(f);writer.writerow(('mesh','seed','n','method','case','full_local_stress','reconstructed_local_stress','signed_error'))
        for o in ops:
            seed,n,m=o['seed'],o['n'],o['method'];ids=o['rows']
            pars=d[f'train{seed}'][o['cols']];xy=x[ids];B=prof(xy,pars);y=prof(xy,test);noise=d[f'noise{seed}'][:,ids]
            for tag,(q,W,base,true) in leveldata.items():
                k=dict(mesh=tag,seed=seed,n=n,method=m)
                v=W@prof(q,pars); w=solve(B.T,v); gain=np.sum(abs(w));pred=w@y;err=pred-true
                assert abs(v@solve(B,y)-pred).max()<1e-9
                delta=noise@w; rmse=rms(err); rgain=float(np.quantile(abs(delta),.95))
                ca=arc[tag,seed,n,m]
                ar.append(dict(**k,local_clean_rmse=rmse,arc_clean_rmse=float(ca['clean_rmse']),
                    local_gain=gain,arc_gain=float(ca['gain']),local_random_gain_p95=rgain,
                    arc_random_gain_p95=float(ca['random_gain_p95']),local_clean_rel_to_increment_rms=rmse/rms(true)))
                for i in range(n):dual.append(dict(**k,local_index=i,candidate_index=ids[i],x=xy[i],local_stress_weight=w[i]))
                for j in range(len(test)):writer.writerow((tag,seed,n,m,j,true[j]+base,pred[j]+base,err[j]))
                for eta in (0,.0001,.001,.01):
                    re=err[:,None]+eta*delta[None,:]
                    no.append(dict(**k,eta=eta,worst_noise_only=eta*gain,worst_combined_max=float((abs(err)+eta*gain).max()),
                        random_abs_p95=float(np.quantile(abs(re),.95)),random_combined_rms=rms(re)))
    assert len(ar)==350 and len(no)==1400 and len(refs)==462
    methods=('standard','post','stage','qdeim','srrqr');ranks=sorted(set(o['n'] for o in ops))
    for tag,n,m in product(leveldata,ranks,methods):
        rows=[r for r in ar if (r['mesh'],r['n'],r['method'])==(tag,n,m)]
        assert len(rows)==5
        ms.append(dict(mesh=tag,n=n,method=m,**{k:np.median([a[k] for a in rows]) for k in rows[0] if k not in ['mesh','n','method','seed']}))
    write(HERE/'summary.csv',ms);write(HERE/'by_operator.csv',ar);write(HERE/'references.csv',refs);write(HERE/'noise.csv',no);write(HERE/'weights.csv',dual)
    full_info=dict(mesh_RMS_total_local_discrepancy=rms(refs_cross),mesh_RMS_increment_discrepancy=rms(incdiff),
        fine_increment_rms=rms(leveldata['refined'][3]),
        mesh_RMS_increment_discrepancy_relative=rms(incdiff)/rms(leveldata['refined'][3]),
        mesh_max_increment_discrepancy=float(abs(incdiff).max()),
        fine_pairwise_trace_jump_rms=rms(np.array([r['abs_trace_jump'] for r in refs if r['mesh']=='refined'])),
        native_pairwise_trace_jump_rms=rms(np.array([r['abs_trace_jump'] for r in refs if r['mesh']=='native'])),
        operators=len(ops),ranks=ranks,measured_coordinates='inherited frozen scalar traction sensors',
        case_evaluations=len(ar)*len(test))
    return full_info

def main():
    d=np.load(OLD/'data/design.npz');ops=json.loads((OLD/'data/operators.json').read_text())
    assert len(ops)==175 and len(d['test'])==231
    expected=json.loads((OLD/'fem/summary.json').read_text())
    assert sha(fe.SRC)==expected['archive_sha256']
    with h5py.File(fe.SRC) as f:
        p=f['p3Ref/geom/node'][:].T;t=f['p3Ref/geom/elem'][:].T.astype(np.int64)-1
    mesh('native',p,t,d,ops);p,t=fe.refine(p,t);mesh('refined',p,t,d,ops)
    result=evaluate(d,ops)
    result.update(status='verified',input_hashes={str(k.name):sha(k) for k in (fe.SRC,OLD/'data/design.npz',OLD/'data/operators.json',OLD/'data/by_operator.csv',Path(fe.__file__))},
        source_sha256=sha(__file__),python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__)
    save('audit.json',result);print(result,flush=True)
if __name__=='__main__': main()
