"""Bracket the infimum from ABOVE using a legal, independently chosen same-span design.

py -B feasible_comparator.py. Point selection is heuristic; feasibility and continuous
operator upper enclosure, not the quality of the search, suffice for the comparison.
"""
import sys
sys.dont_write_bytecode=True
import run
from run import HERE,RESULTS,CERT,F,R,xy,d2,fp,archived
import numpy as np
import h5py, json, csv
from scipy.linalg import qr

def grid():
    # Corners are not duplicated; near-circle samples sit on the material side.
    t=np.arange(257)/256
    z=np.unique(np.concatenate([archived.border(j,t) for j in range(4)]+[
        (1.+2.**-45)*archived.border(j,t[:-1]) for j in range(4,8)]))
    assert all(max(map(abs,xy(loc)))<=1 and d2(xy(loc),(F(0),F(0)))>=R**2 for loc in z)
    return z
def solve():
    z=grid(); record={}; result=[]; maps={}
    prior=run.rows(HERE/'operator_bounds.csv'); raw=run.rows(CERT/'data_final'/'continuous_bounds.csv')
    for g,folder in [('interior','stabilized_eim_plate_hole_full'),('enriched','stabilized_eim_plate_hole_full_boundary_enriched')]:
        for seed in range(2028,2033):
            path=RESULTS/folder/f'seed_{seed}.mat'
            with h5py.File(path) as f:
                for state in ['standard','stage']:
                    p=archived.matc(f[f'pair/{state}/poles']).ravel()
                    phash=__import__('hashlib').sha256(np.array(p,'<c16').tobytes()).hexdigest()
                    if phash not in maps:
                        V=1/(z[:,None]-p); Q=qr(V,mode='economic',check_finite=True)[0]
                        ids=qr(Q.conj().T,mode='economic',pivoting=True)[2][:len(p)]
                        pids,nsteps=archived.replay(Q,ids,1.01)
                        lo,hi,face,t,nc=archived.certify(z[pids],p,.002)
                        maps[phash]=(lo,hi,face,t,nc,nsteps,pids)
                    lo,hi,face,t,nc,nsteps,pids=maps[phash];key=f'{g}/{seed}/{state}'
                    record[key]=dict(ordered_pole_bytes_sha256=phash,indices_zero_based_in_grid=pids.tolist(),
                        xy_hex=[[float(v.real).hex(),float(v.imag).hex()] for v in z[pids]])
                    for o in prior:
                        if (o['grid'],o['seed'],o['space'])!=(g,str(seed),state):continue
                        matched=next(r for r in raw if r['grid']==g and r['seed']==str(seed) and r['method']==o['method'])
                        eps=F(float(np.nextafter(float(o['transfer_eps']),np.inf)))
                        low=F(float(matched['lower']))/(1+eps)
                        # Any already verified competing nodes on the same space also qualify.
                        known=[float(r['admissible_upper']) for r in prior if (r['grid'],r['seed'],r['space'])==(g,str(seed),state)]
                        bestU=min(hi,*known); lowratio=low/F(bestU)
                        result.append(dict(grid=g, seed=seed, space=state, method=o['method'], n=100,
                            unique_grid_nodes=len(z),swaps=nsteps,continuum_cells=nc,feasible_operator_lower=lo,
                            feasible_operator_upper=hi,continuous_optimum_upper=bestU,certified_optimum_lower=o['certified_lower_optimum'],
                            instance_factor_lower=max(1.,float(np.nextafter(float(lowratio),-np.inf))),
                            instance_factor_upper=o['certified_instance_factor_upper']))
                    print(key, 'admissible comparator upper', hi,flush=True)
    run.write_csv(HERE/'feasible_comparison.csv',result)
    (HERE/'feasible_nodes.json').write_text(json.dumps(record,indent=1)+'\n')
    (HERE/'feasible_audit.json').write_text(json.dumps(dict(spaces=len(record),distinct_ordered_pole_arrays=len(maps),
        operator_pairs=len(result),candidate_count=len(z),requested_relative_width=.002,source_script_sha256=fp(__file_path()),
        frozen_operator_bounds_sha256=fp(HERE/'operator_bounds.csv'), candidate_array_sha256=__import__('hashlib').sha256(
        np.array(z,'<c16').tobytes()).hexdigest()),indent=2)+'\n')
def __file_path(): return run.Path(__file__)
if __name__=='__main__':solve()
