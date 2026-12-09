"""Run py run_traction.py prepare, then physics after fem/native.npz and refined.npz."""
import os
for v in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS'): os.environ[v]='1'
import sys,json,csv,hashlib
from pathlib import Path
import numpy as np
import scipy
from scipy.linalg import solve
from scipy.stats import qmc
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'selectors'))
from traction_selectors import build_selectors
cfg=json.loads((P/'protocol.json').read_text()); D=P/'data'
M=cfg['methods']; N=cfg['ranks']; SEEDS=cfg['seeds']; ETA=[0,.0001,.001,.01]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def dump(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def profile(x,params):
    x=np.asarray(x).reshape(-1,1)
    c,w=params.T
    return ((1-x)*(1+x))**2*(w*w)/((x-c)**2+w*w)
def models():
    with (D/'operators.json').open() as f:return json.load(f)
def prepare():
    D.mkdir(exist_ok=True)
    x=-np.cos(np.pi*np.arange(513)/512)
    test=np.array([(c,w) for c in np.linspace(-.8,.8,21) for w in np.linspace(.075,.35,11)])
    z=-1+2*(np.arange(4096)+.5)/4096
    arr=dict(x=x,test=test,z=z);ops=[]; info=[]
    for seed in SEEDS:
        params=qmc.scale(qmc.LatinHypercube(d=2,seed=seed).random(256),[-.8,.075],[.8,.35])
        arr['train'+str(seed)]=params
        assert not set(map(tuple,params))&set(map(tuple,test))
        arr['noise'+str(seed)]=np.random.default_rng(112300+seed).uniform(-1,1,(128,513))
        train=profile(x,params);built=build_selectors(train,N,x,tau=cfg['tau'],rrqr_f=cfg['srrqr_f'])
        assert len(built)==len(M)*len(N)
        def conv(v): return v.tolist() if isinstance(v,np.ndarray) else v.item()
        for (m,n),o in built.items():
            r=dict(seed=seed,n=n,method=m,**o)
            ops.append(json.loads(json.dumps(r,default=conv)))
            assert len(np.unique(o['rows']))==len(np.unique(o['cols']))==n
            if m!='stage':assert np.array_equal(o['cols'],built['standard',n]['cols'])
            info.append({k:r[k] for k in ['seed','n','method','exchanges','last_exchanges','cond_nodes','orth_basis_cond','cardinal_max','lambda_candidate','cardinal_defect','rrqr_bound']})
    np.savez_compressed(D/'design.npz',**arr)
    (D/'operators.json').write_text(json.dumps(ops,separators=(',',':')))
    dump(D/'operators.csv',info)
    (D/'design_audit.json').write_text(json.dumps(dict(operators=len(ops),test=len(test),numpy=np.__version__,scipy=scipy.__version__,
        protocol=sha(P/'protocol.json'),selectors=sha(P/'selectors/traction_selectors.py'),design=sha(D/'design.npz'),operators_sha256=sha(D/'operators.json')),indent=2))
    print('Prepared',len(ops),'operators,',len(test),'held-out loads.',flush=True)
def physics():
    d=np.load(D/'design.npz');x,z,test=(d[k] for k in ['x','z','test']); gt=profile(z,test)
    ops=models(); rows=[]; summary=[]; meshrefs=[]; loads=[]; noise_rows=[]; levels={}
    refdict={}; adjoint_rows=[]
    for name in ['native','refined']:
        f=np.load(P/'fem'/f'{name}.npz');xx=f['x'].reshape(-1);ww=f['weights'].reshape(-1);base=float(f['baseline'].item())
        assert len(xx)==len(ww) and np.isfinite(ww).all()
        inc=ww@profile(xx,test); ref=inc+base
        levels[name]=xx,ww,base,inc,ref
        refdict[name]=ref
        for k,((c,w),v,t) in enumerate(zip(test,inc,ref)):meshrefs.append(dict(mesh=name,case=k,center=c,width=w,baseline=base,increment=v,J=t))
    for o in ops:
        s,n,m=o['seed'],o['n'],o['method'];key=dict(seed=s,n=n,method=m)
        idx=np.array(o['rows']); ps=d['train'+str(s)][o['cols']]
        B=profile(x[idx],ps);y=profile(x[idx],test); co=solve(B,y);pred_z=profile(z,ps)@co
        load_err=np.max(abs(pred_z-gt),axis=0); loads.append(dict(**key,max_load_error=load_err.max(),median_load_error=np.median(load_err)))
        rnd=d['noise'+str(s)][:,idx]
        for name,(xx,ww,base,inc,ref) in levels.items():
            v=ww@profile(xx,ps); weights=solve(B.T,v); gain=np.linalg.norm(weights,1)
            jhat=base+weights@y; signed=jhat-ref; absolute=abs(signed);delta=rnd@weights
            assert np.max(abs(jhat-base-v@co))<1e-8
            assert np.max(abs(delta))<=gain+1e-11
            # Verify the data perturbations that attain both signs explicitly.
            sign=np.sign(weights)
            for ii,ar in enumerate(idx):
                adjoint_rows.append(dict(**key,mesh=name,local_index=ii,candidate_index=int(ar),x=x[ar],stress_weight=weights[ii]))
            plus=weights@(y+.01*sign[:,None])+base-ref
            minus=weights@(y-.01*sign[:,None])+base-ref
            assert np.max(abs(np.maximum(abs(plus),abs(minus))-(absolute+.01*gain)))<1e-9
            norm=np.sqrt(np.mean(inc**2))
            other=refdict['refined']; cross=abs(jhat-other)
            for h,(c,w) in enumerate(test):
                rows.append(dict(**key,mesh=name,case=h,center=c,width=w,full_J=ref[h],reconstructed_J=jhat[h],
                    signed_clean_error=signed[h],abs_clean_error=absolute[h],abs_error_vs_full_refined=cross[h],load_probe_Linf=load_err[h],
                    gain=gain,worst_eta_1e_4=absolute[h]+.0001*gain,worst_eta_1e_3=absolute[h]+.001*gain,
                    worst_eta_1e_2=absolute[h]+.01*gain))
            for eta in ETA:
                rerr=abs(signed[:,None]+eta*delta[None,:])
                worst=absolute+eta*gain
                noise_rows.append(dict(**key,mesh=name,eta=eta,
                    worst_total_median=np.median(worst),worst_total_max=worst.max(),
                    random_total_p95=np.quantile(rerr,.95),random_total_rms=np.sqrt(np.mean(rerr*rerr)),
                    adversarial_noise_only=eta*gain,random_noise_only_p95=eta*np.quantile(abs(delta),.95)))
            summary.append(dict(**key,mesh=name,exchanges=o['exchanges'],gain=gain,random_gain_p95=np.quantile(abs(delta),.95),
                clean_abs_median=np.median(absolute),clean_abs_p95=np.quantile(absolute,.95),clean_abs_max=absolute.max(),
                clean_rmse=np.sqrt(np.mean(absolute**2)),clean_nrmse_increment=np.sqrt(np.mean(absolute**2))/norm,
                clean_rmse_vs_refined=np.sqrt(np.mean(cross**2)),worst_at_eta01_median=np.median(absolute+.01*gain)))
    assert len(rows)==175*2*231 and len(summary)==350 and len(noise_rows)==1400
    dump(D/'references.csv',meshrefs);dump(D/'case_errors.csv',rows);dump(D/'by_operator.csv',summary)
    dump(D/'noise.csv',noise_rows);dump(D/'load_errors.csv',loads);dump(D/'stress_weights.csv',adjoint_rows)
    a=dict(operators=len(ops),meshes=2,heldout=231,case_rows=len(rows),noise_rows=len(noise_rows),random_draws=128,
           exact_adversarial_identity_checked=True,source_sha256=sha(Path(__file__)),fem_npz_sha256={n:sha(P/'fem'/f'{n}.npz') for n in levels},
           rms_intermesh_full_load=np.sqrt(np.mean((refdict['native']-refdict['refined'])**2)),
           max_intermesh_full_load=np.max(abs(refdict['native']-refdict['refined'])),
           baseline_intermesh=abs(levels['native'][2]-levels['refined'][2]),
           rms_intermesh_load_increment=np.sqrt(np.mean((levels['native'][3]-levels['refined'][3])**2)))
    (D/'physics_audit.json').write_text(json.dumps(a,indent=2));print(a)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('step',choices=('prepare','physics'))
    parser.add_argument('--data-dir',type=Path,default=D)
    arg=parser.parse_args();D=arg.data_dir
    {'prepare':prepare,'physics':physics}[arg.step]()
