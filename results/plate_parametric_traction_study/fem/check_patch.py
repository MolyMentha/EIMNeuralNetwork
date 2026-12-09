"""Independent patch tests for tensor orientation, trace and traction assembly."""
from pathlib import Path
import json
import build_response as fe
import numpy as np
import h5py
def main():
    results={}
    with h5py.File(fe.SRC) as f:
        p=f['p3Ref/geom/node'][:].T;t=f['p3Ref/geom/elem'][:].T.astype(int)-1
    for level in ('native','refined'):
        if level=='refined':p,t=fe.refine(p,t)
        xyz,te=fe.p3(p,t);n=len(xyz);area,g=fe.area_grad(p,t)
        J,_=fe.arc_vector(p,t,te,n,g,16)
        # Analytic contraction of a uniform Cartesian stress with the arc tangent.
        lo,hi=fe.ARCS;a=(hi-lo)
        txx=.5-(np.sin(2*hi)-np.sin(2*lo))/(4*a)
        txy=(np.cos(2*hi)-np.cos(2*lo))/(4*a)
        affine_err=[]
        for Du in (np.array([[.7,-.3],[.5,-.1]]),np.eye(2),np.array([[0,3.],[-3.,0]])):
            U=xyz@Du.T+[.3,-.75];sig=fe.LAM*np.trace(Du)*np.eye(2)+fe.MU*(Du+Du.T)
            val=txx*sig[0,0]+(1-txx)*sig[1,1]+2*txy*sig[0,1]
            affine_err.append(abs(J@U.ravel()-val))
        # Independently test top direction and polynomial resultant/moment.
        x,T=fe.top_rule(p,t,te,n,24)
        ry=np.tile((0.,1.),n); rx=np.tile((1.,0.),n); rot=np.c_[-xyz[:,1],xyz[:,0]].ravel()
        force=T.T@(1+x); expected=np.array([0.,2.,2./3])
        err=np.max(abs(np.array([rx@force,ry@force,rot@force])-expected))
        assert max(affine_err)<1e-10 and err<2e-12
        results[level]=dict(max_analytic_affine_stress_error=float(max(affine_err)),max_force_and_moment_error=float(err))
    print(json.dumps(results,indent=2))
    (Path(__file__).parent/'patch_checks.json').write_text(json.dumps(results,indent=2),encoding='utf8')
if __name__=='__main__':main()
