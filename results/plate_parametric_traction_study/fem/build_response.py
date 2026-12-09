"""Affine-triangle P3 plane-strain responses for original perforated plate.

Reproduce: py build_response.py --out NEW_DIRECTORY
Native vertex mesh and independent legacy displacement come from the archived
MATLAB v7.3 file (--archive). Only reads original. New output directories only.
"""
import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'): os.environ[v]='1'
import argparse,hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu
from scipy.special import roots_legendre
from matplotlib.tri import Triangulation
import scipy, h5py

HERE=Path(__file__).resolve().parent
SRC=Path('D:/Matlab Files/EINN/PlateHole_KM_RandomizedEIM/PlateHole_KM_StrictStandardRandomizedEIM_P3AFEM100k_N100_DictN2_Crand1_nu03_p3afem100k_results.mat')
R=.2; E=1.; NU=.3
MU=E/(2*(1+NU)); LAM=E*NU/((1+NU)*(1-2*NU))
ARCS=(np.pi/3.,2*np.pi/3.)
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def edge_map(t):
    ed=np.stack([t[:,[0,1]],t[:,[1,2]],t[:,[2,0]]],axis=1)
    edge,emap,count=np.unique(np.sort(ed,axis=2).reshape((-1,2)),axis=0,return_inverse=True,return_counts=True)
    return ed,edge,emap.reshape(-1,3),count
def refine(p,t):
    ed,e,emap,count=edge_map(t)
    c=p[t].mean(axis=1)
    # Refinement on the load and output sides, with red-green conformity.
    mark=(np.linalg.norm(c,axis=1)<.60)|(c[:,1]>.65)
    marks=np.zeros(len(e),dtype=bool);marks[emap[mark].ravel()]=True
    ids=np.full(len(e),-1,dtype=np.int64)
    ids[marks]=len(p)+np.arange(marks.sum())
    mp=p[e[marks]].mean(axis=1)
    hole=(count[marks]==1)&(np.max(abs(np.linalg.norm(p[e[marks]],axis=2)-R),axis=1)<1e-8)
    mp[hole]*=R/np.linalg.norm(mp[hole],axis=1)[:,None]
    out=[]
    for v,m in zip(t,ids[emap]):
        b=m>=0; n=b.sum()
        if n==0: out.append(v)
        elif n==3:
            a,d,c=v; ab,bc,ca=m
            out.extend(((a,ab,ca),(ab,d,bc),(ca,bc,c),(ab,bc,ca)))
        elif n==1:
            i=int(np.flatnonzero(b)[0]);a,d,c=np.roll(v,-i);ab=m[i]
            out.extend(((a,ab,c),(ab,d,c)))
        else:
            i=(int(np.flatnonzero(~b)[0])+1)%3;a,d,c=np.roll(v,-i);ab,bc,_=np.roll(m,-i)
            out.extend(((d,bc,ab),(ab,bc,c),(a,ab,c)))
    return np.vstack((p,mp)),np.asarray(out)
def p3(p,t):
    ed,e,emap,count=edge_map(t); nv=len(p); ne=len(e);nt=len(t)
    a,b=p[e[:,0]],p[e[:,1]]
    p3p=np.vstack((p,(2*a+b)/3,(a+2*b)/3,p[t].mean(axis=1)))
    elem=np.zeros((nt,10),dtype=np.int64);elem[:,:3]=t
    for i in range(3):
        first=nv+emap[:,i]; forward=(ed[:,i,0]<ed[:,i,1])
        elem[:,3+2*i]=first+ne*(~forward)
        elem[:,4+2*i]=first+ne*forward
    elem[:,9]=nv+2*ne+np.arange(nt)
    return p3p,elem
def shape(b):
    b=np.atleast_2d(b); n=len(b);N=np.zeros((n,10));d=np.zeros((n,10,3));N[:,:3]=.5*b*(3*b-1)*(3*b-2)
    for i in range(3):
        d[:,i,i]=(27*b[:,i]**2-18*b[:,i]+2)/2
    for i,j,k in [(0,1,3),(1,0,4),(1,2,5),(2,1,6),(2,0,7),(0,2,8)]:
        a=b[:,i];c=b[:,j]
        N[:,k]=4.5*a*c*(3*a-1)
        d[:,k,i]=4.5*c*(6*a-1);d[:,k,j]=4.5*a*(3*a-1)
    N[:,9]=27*b.prod(axis=1)
    for i in range(3):d[:,9,i]=27*b[:,(i+1)%3]*b[:,(i+2)%3]
    assert np.max(abs(N.sum(axis=1)-1))<2e-10
    return N,d
def area_grad(p,t):
    a,b,c=np.moveaxis(p[t],1,0);e=b-a;f=c-a;det=e[:,0]*f[:,1]-e[:,1]*f[:,0]
    assert min(det)>0
    g1=np.column_stack((f[:,1],-f[:,0]))/det[:,None]
    g2=np.column_stack((-e[:,1],e[:,0]))/det[:,None]
    return det/2,np.stack((-g1-g2,g1,g2),axis=1)
def stiffness(t,n,area,grad):
    # 4x4 Duffy Gauss integrates the reference quartic derivative product exactly.
    q,w=roots_legendre(4);q=(q+1)/2;w=w/2
    u,v=np.meshgrid(q,q,indexing='ij');a=u.ravel();b=((1-u)*v).ravel()
    _,dg=shape(np.column_stack((1-a-b,a,b)))
    ww=(2*(1-u)*w[:,None]*w).ravel()
    ref=np.einsum('q,qia,qjb->abij',ww,dg,dg).reshape(9,100)
    dof=(2*t[:,:,None]+np.arange(2)).reshape(-1,20)
    K=sparse.csr_matrix((2*n,2*n))
    for st in range(0,len(t),3072):
        sl=slice(st,st+3072)
        def gram(i,j):
            z=(grad[sl,:,i,None]*grad[sl,None,:,j]).reshape(-1,9)
            return (area[sl,None]*(z@ref)).reshape(-1,10,10)
        xx,yy,xy=gram(0,0),gram(1,1),gram(0,1);yx=xy.transpose(0,2,1)
        B=np.empty((len(xx),20,20))
        B[:,0::2,0::2]=(LAM+2*MU)*xx+MU*yy
        B[:,1::2,1::2]=MU*xx+(LAM+2*MU)*yy
        B[:,0::2,1::2]=LAM*xy+MU*yx;B[:,1::2,0::2]=LAM*yx+MU*xy
        idx=dof[sl]
        rr=np.broadcast_to(idx[:,:,None],B.shape).ravel();cc=np.broadcast_to(idx[:,None,:],B.shape).ravel()
        K=K+sparse.coo_matrix((B.ravel(),(rr,cc)),shape=K.shape).tocsr()
    return (K+K.T)*.5
def top_rule(p,t,t3,n,order):
    ed,e,em,c=edge_map(t);f=(c==1)&(abs(p[e,1]-1).max(axis=1)<1e-12)
    ti,le=np.where(f[em]);a=p[t[ti,le],0];b=p[t[ti,(le+1)%3],0]
    q,w=roots_legendre(order);q=(q+1)/2;w=w/2
    x=(1-q)*a[:,None]+q*b[:,None];ws=np.abs(b-a)[:,None]*w
    assert abs(ws.sum()-2)<1e-12
    tri=np.repeat(ti,order);ii=np.repeat(le,order);jj=(ii+1)%3
    bar=np.zeros((len(tri),3));r=np.arange(len(tri));bar[r,ii]=np.tile(1-q,len(a));bar[r,jj]=np.tile(q,len(a))
    N,_=shape(bar);v=sparse.coo_matrix(((N*ws.reshape(-1,1)).ravel(),(np.repeat(r,10),(t3[tri]*2+1).ravel())),shape=(len(tri),2*n)).tocsr()
    return x.ravel(),v
def arc_vector(p,t,t3,n,grad,order):
    ia=np.where(abs(np.linalg.norm(p,axis=1)-R)<2e-10)[0]
    # Integrate the true circle (not an offset circle). On an inscribed
    # polygon the arc is in the finite element material; locate its actual cell.
    ang=np.arctan2(p[ia,1],p[ia,0]); lo,hi=ARCS
    cuts=np.r_[lo,np.sort(ang[(ang>lo+1e-12)&(ang<hi-1e-12)]),hi]
    a,b=cuts[:-1],cuts[1:];q,w=roots_legendre(order);q=(q+1)/2
    theta=((1-q)*a[:,None]+q*b[:,None]).ravel();wt=((b-a)[:,None]*w/(2*(hi-lo))).ravel()
    xy=R*np.c_[np.cos(theta),np.sin(theta)];tri=Triangulation(p[:,0],p[:,1],t).get_trifinder()(xy[:,0],xy[:,1])
    assert min(tri)>=0 and abs(wt.sum()-1)<1e-13
    bary=np.einsum('qij,qj->qi',grad[tri],xy-p[t[tri,0]]);bary[:,0]+=1
    assert bary.min()>-1e-9
    _,d=shape(bary);gg=np.einsum('qia,qaj->qij',d,grad[tri])
    gx,gy=gg[:,:,0],gg[:,:,1];tx=-np.sin(theta)[:,None];ty=np.cos(theta)[:,None]
    ux=(LAM+2*MU*tx**2)*gx+2*MU*tx*ty*gy
    uy=(LAM+2*MU*ty**2)*gy+2*MU*tx*ty*gx
    J=np.zeros(2*n);np.add.at(J,(t3[tri]*2).ravel(),(wt[:,None]*ux).ravel());np.add.at(J,(t3[tri]*2+1).ravel(),(wt[:,None]*uy).ravel())
    return J,len(ia)
def profile(x,c,w):return (1-x*x)**2*w*w/((x-c)**2+w*w)
def solve_mesh(p,t,out,tag,legacy=None):
    p3p,t3=p3(p,t)
    if legacy is not None:
        assert np.array_equal(legacy['p3Elem'][:].T.astype(int)-1,t3)
        assert np.max(abs(p3p-legacy['p3Node'][:].T))<1e-12
    n=len(p3p);area,g=area_grad(p,t);K=stiffness(t3,n,area,g)
    fixed=abs(abs(p3p[:,0])-1)<1e-12;free=np.flatnonzero(np.repeat(~fixed,2))
    u=np.zeros(2*n);u[::2]=np.where(fixed,p3p[:,0],0)
    A=K[free][:,free].tocsc();fac=splu(A,permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=0,options={'SymmetricMode':True})
    u[free]=fac.solve(-(K@u)[free]); assert np.linalg.norm((K@u)[free])<1e-8
    diff=None
    if legacy is not None:
        diff=float(np.max(abs(u.reshape(-1,2)-legacy['uh'][:].T)));assert diff<1e-8
    J,nh=arc_vector(p,t,t3,n,g,16);J8,_=arc_vector(p,t,t3,n,g,8)
    jrel=np.linalg.norm(J-J8)/np.linalg.norm(J);assert jrel<2e-7
    adj=np.zeros(2*n);adj[free]=fac.solve(J[free])
    assert np.linalg.norm((K@adj-J)[free])/np.linalg.norm(J[free])<1e-9
    x,T=top_rule(p,t,t3,n,24);x12,T12=top_rule(p,t,t3,n,12)
    weights=T@adj; weights12=T12@adj;baseline=float(J@u)
    ps=[(-.8,.075),(-.35,.18),(0.,.35),(.4,.075),(.8,.28)]
    diff_direct=[];diff_quad=[];full=[]
    for c,w in ps:
        f=profile(x,c,w);ff=(T.T@f)[free]
        du=np.zeros(2*n);du[free]=fac.solve(ff)
        diff_direct.append(abs(J@du-weights@f));full.append(float(J@(u+du)))
        diff_quad.append(abs(weights@f-weights12@profile(x12,c,w)))
    assert max(diff_direct)<1e-10 and max(diff_quad)<2e-8
    info=dict(level=tag,geometry='affine triangles; hole boundary vertices at r=.2; stress integrated on true circle within material',vertices=len(p),triangles=len(t),dofs=2*n,
              matrix_nnz=K.nnz,top_edges=len(x)//24,hole_vertices=nh,baseline=baseline,domain_area=float(area.sum()),archived_baseline_displacement_max_abs_diff=diff,
              signed_nodal_gain_l1=float(abs(weights).sum()),max_direct_adjoint_abs_diff=float(max(diff_direct)),arc_vector_q8_to_q16_rel=float(jrel),max_full_profile_top_q12_to_q24_abs_diff=float(max(diff_quad)),
              direct_tests=[dict(center=c,width=w,full_qoi=z) for (c,w),z in zip(ps,full)])
    np.savez_compressed(out/(tag+'.npz'),x=x,weights=weights,baseline=baseline,x12=x12,weights12=weights12)
    (out/(tag+'.json')).write_text(json.dumps(info,indent=2),encoding='utf8');print(json.dumps(info),flush=True)
    return info
def main():
    a=argparse.ArgumentParser();a.add_argument('--out',type=Path,required=True);a.add_argument('--archive',type=Path,default=SRC)
    v=a.parse_args();v.out.mkdir(parents=True,exist_ok=True)
    for k in ('native','refined','summary'):
        if (v.out/(k+'.json')).exists() or (v.out/(k+'.npz')).exists():raise FileExistsError('use a new output directory')
    with h5py.File(v.archive) as f:
        conf=f['cfg'];assert all(abs(float(conf[k][0,0])-x)<1e-13 for k,x in [('nu',NU),('E',E),('delta',1.),('L',1.),('r',R)])
        ref=f['p3Ref'];p=ref['geom/node'][:].T;t=ref['geom/elem'][:].T.astype(int)-1
        d0=solve_mesh(p,t,v.out,'native',ref)
    pf,tf=refine(p,t);d1=solve_mesh(pf,tf,v.out,'refined')
    info=dict(archive=v.archive.name,archive_sha256=sha(v.archive),source_sha256=sha(__file__),numpy=np.__version__,scipy=scipy.__version__,geometry='[-1,1]^2 minus radius-.2 disk',
              arc_radians=list(ARCS),loads='top (0,g(x)); bottom and hole free; sides u=(+/-1,0)',stress='mean signed t^T sigma t; 1/(theta1-theta0) integration on true circle',
              E=E,nu=NU,kinematics='plane strain, no body force',refinement='red-green mark all edges of triangles with centroid radius<.60 or y>.65; project hole midpoints to r=.2',
              refinement_baseline_difference=d1['baseline']-d0['baseline'],reference_is_continuum=False,
              refinement_direct_profile_qoi_differences=[b['full_qoi']-a['full_qoi'] for a,b in zip(d0['direct_tests'],d1['direct_tests'])])
    (v.out/'summary.json').write_text(json.dumps(info,indent=2),encoding='utf8')
if __name__=='__main__': main()
