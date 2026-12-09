"""Independent continuous validation of archived witness coefficients, plus matched brackets.

No search-module imports. Regenerates exact rational scale-2^29 sample brackets,
uses signed interval endpoints and per-function anchoring, then splits only cells
not already certified by the curvature/superlevel overlap test. Float computations
only propose anchor locations; rational/checked integer operations do the proof.
"""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
from pathlib import Path
import csv,json,hashlib,math
from fractions import Fraction
import numpy as np
HERE=Path(__file__).resolve().parent
DATA=HERE.parent/'data'; S=2**29
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def exact_grid(p,k,D):
    # Evaluate x=k/D with reduced dyadic c=a/b,w=v/u. No common denominator
    # with c,w is needed. Cast each k to an arbitrary precision integer.
    k=[int(z) for z in k]
    T=np.empty((len(k),len(p)),dtype=np.int64)
    for j,(c,w) in enumerate(p):
        a,b=float(c).as_integer_ratio();v,u=float(w).as_integer_ratio()
        B=v*v*D*D*b*b
        T[:,j]=[(S*(D*D-z*z)**2*B)//(D**4*(B+u*u*(z*b-a*D)**2)) for z in k]
    return T
def replay(p,record):
    n=len(p);C=np.array(record['integer_weights'],dtype=np.int64)
    assert C.shape==(n,n+1) and np.max(abs(C))<=2**25 and n<=40
    pos=np.maximum(C,0).sum(axis=0);neg=np.minimum(C,0).sum(axis=0)
    def vals(k,D):
        mid=exact_grid(p,k,D)@C
        return mid+neg,mid+pos
    # Locate a large value of each function; this need not be its global max.
    D0=2**14
    z=np.arange(-D0,D0+1,dtype=np.int64)
    x=z[:,None]/D0;c,w=p.T
    Y=((1-x*x)**2*w*w/((x-c)**2+w*w))@C
    j=np.arange(n+1)
    lo,hi=vals(z[np.argmax(abs(Y),axis=0)],D0)
    anchor=np.maximum(lo[j,j],-hi[j,j]);assert anchor.min()>0
    lim=np.array([int(a)*record['bound_denominator']//record['bound_numerator'] for a in anchor],dtype=np.int64)
    # Certified sup |phi_j''|. With integer weights the witness bound is
    # the sum of absolute weights times individual atom bounds.
    F=Fraction
    M=[math.ceil(8+8/F(float(w))+2/F(float(w))**2) for w in p[:,1]]
    H=[sum(M[i]*abs(int(C[i,j])) for i in range(n)) for j in range(n+1)]
    # All subsequent int64 matrix products/additions have ample headroom.
    assert (S+1)*n*2**25+S*max(H)//(8*256**2)+1 < 2**62
    checked=0;D=256;idx=np.arange(-D,D)
    for level in range(14):
        lo,hi=vals(np.r_[idx,idx+1],D)
        bound=np.maximum(-lo,hi)
        cap=np.maximum(*np.split(bound,2))+np.array([(S*h+8*D**2-1)//(8*D**2) for h in H],dtype=np.int64)
        unresolved=(cap>lim).sum(axis=1)>1
        checked+=len(idx)
        if not unresolved.any():return dict(max_depth=level,cells_checked=checked,smallest_cell_width=1/D)
        idx=idx[unresolved]*2;idx=np.r_[idx,idx+1];D*=2
    raise RuntimeError('Unable to certify at the specified maximum depth')
def save(p,rows):
    with p.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def main():
    inputs=DATA/'design.npz';d=np.load(inputs);ops=json.loads((DATA/'operators.json').read_text())
    csvpath=HERE/'bounds.csv'
    with csvpath.open() as f:rows=list(csv.DictReader(f))
    orig={(o['seed'],o['n'],o['method']):o for o in ops}
    assert len(rows)==len(orig)==175
    assert set((int(a['seed']),int(a['n']),a['method']) for a in rows)==set(orig)
    source=HERE.parent/'selectors'/'load_certificate.csv'
    with source.open() as f:old={(int(a['seed']),int(a['n']),a['method']):(float(a['lambda_lower']),float(a['lambda_upper'])) for a in csv.DictReader(f)}
    assert set(old)==set(orig)
    verified={};spaces={};files=[]
    for a in rows:
        key=(int(a['seed']),int(a['n']),a['method'])
        assert float(a['lambda_selector_upper'])==old[key][1]
        pth=HERE/'witnesses'/a['witness']
        rec=json.loads(pth.read_text())
        assert rec['design_sha256']==sha(inputs) and rec['seed']==key[0] and rec['n']==key[1]
        assert rec['columns']==orig[key]['cols']
        assert float(a['lambda_star_lower'])==rec['bound_numerator']/rec['bound_denominator']>1
        if pth not in verified:
            p=d['train'+str(key[0])][rec['columns']]
            checks=replay(p,rec);verified[pth]=checks
            files.append(dict(file=pth.name,sha256=sha(pth),L=a['lambda_star_lower'],**checks))
        sid=(key[0],tuple(sorted(rec['columns'])))
        spaces.setdefault(sid,[]).append(a)
    save(HERE/'replay.csv',files)
    br=[]; gaps=[]
    for (s,cols),v in spaces.items():
        l=max(v,key=lambda a:float(a['lambda_star_lower']));u=min(v,key=lambda a:float(a['lambda_selector_upper']))
        br.append(dict(seed=s,n=len(cols),columns=' '.join(map(str,cols)),
                lower=float(l['lambda_star_lower']),upper=float(u['lambda_selector_upper']),
                lower_witness=l['witness'],upper_method=u['method']))
        for a in v:
            key=(s,len(cols),a['method'])
            # Displayed ratio bounds rounded outwards; raw matched endpoints retained.
            LB=max(1.,math.nextafter(old[key][0]/br[-1]['upper'],-math.inf))
            UB=math.nextafter(float(Fraction(old[key][1])/Fraction(l['lambda_star_lower'])),math.inf)
            gaps.append(dict(seed=s,n=len(cols),method=a['method'],ratio_lower=LB,ratio_upper=UB,
                actual_operator_lower=old[key][0],actual_operator_upper=old[key][1],
                optimal_lower=br[-1]['lower'],optimal_upper=br[-1]['upper']))
    save(HERE/'brackets_by_atom_set.csv',br)
    save(HERE/'gaps_selected.csv',gaps)
    counts={}
    for m in sorted({a['method'] for a in rows}):
        v=[a for a in rows if a['n']=='40' and a['method']==m]
        counts[m]={name:dict(median=float(np.median([float(a[c]) for a in v])),min=min(float(a[c]) for a in v),max=max(float(a[c]) for a in v)) for name,c in [('L','lambda_star_lower'),('U','lambda_selector_upper'),('ratio','ratio_upper')]}
    audit=dict(operators=len(orig),ordered_witness_sets=len(verified),unordered_seed_atom_sets=len(spaces),scope='continuous scalar top-edge load on [-1,1]; any n unisolvent point evaluations',
            rank40_seed_statistics=counts,all_strictly_above_one=True,hashes={str(p.name):sha(p) for p in [inputs,DATA/'operators.json',source,HERE/'packing.py',HERE/'replay.py',csvpath,HERE/'replay.csv',HERE/'brackets_by_atom_set.csv',HERE/'gaps_selected.csv']})
    (HERE/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    print(json.dumps(audit,indent=2))
if __name__=='__main__':main()
