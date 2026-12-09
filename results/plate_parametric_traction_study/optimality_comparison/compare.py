"""Enclose the top-edge optimal norm and selector gap using only identical atom sets.

Run with Python >=3.9, no third-party packages. Input certificate endpoints from
the older floating-point enclosure are interpreted as their stored binary64 values;
the new packing bounds are exact rationals. CSV endpoints are rounded outwards.
"""
import csv
import json
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

here = Path(__file__).resolve().parent
base = here.parent
def read(p):
    with p.open(newline='', encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def key(o):
    return int(o['seed']), int(o['n']), o['method']
def decimal_bound(v, upper, digits=8):
    scale = 10**digits
    k = (-((-v*scale).__floor__()) if upper else (v*scale).__floor__())
    return f'{k//scale}.{k%scale:0{digits}d}'
def dump(name, records):
    with (here/name).open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(records[0]))
        w.writeheader()
        w.writerows(records)

ops = json.loads((base/'data/operators.json').read_text())
old = {key(r):r for r in read(base/'selectors/load_certificate.csv')}
pack = {key(r):r for r in read(base/'optimality_traction/bounds.csv')}
K = {key(o) for o in ops}
assert len(ops)==175 and len(K)==175 and K==set(pack)==set(old)
by_space = defaultdict(list)
for o in ops:
    s,n,m = key(o)
    assert len(set(o['cols'])) == n
    by_space[s,n,tuple(sorted(o['cols']))].append((s,n,m))
result = []
for (s,n,cols),methods in by_space.items():
    L = max(F(pack[k]['lambda_star_lower']) for k in methods)
    to_float = lambda k, which: F(float(old[k]['lambda_'+which]))
    best = min(methods, key=lambda k: to_float(k,'upper'))
    Ubest = to_float(best,'upper')
    for k in methods:
        lo,hi = to_float(k,'lower'),to_float(k,'upper')
        assert 1<L<=Ubest<=hi and lo<=hi
        ll,uu = max(F(1),lo/Ubest),hi/L
        assert ll<=uu
        result.append(dict(seed=s,n=n,method=k[2],best_feasible_method=best[2],
            lambda_star_lower=decimal_bound(L,False),lambda_star_upper=decimal_bound(Ubest,True),
            ratio_lower=decimal_bound(ll,False),ratio_upper=decimal_bound(uu,True)))
dump('paired_enclosures.csv', sorted(result,key=key))
groups=defaultdict(list)
for r in result: groups[r['n'],r['method']].append(r)
summary=[]
for (n,m),rs in sorted(groups.items()):
    assert len(rs)==5
    summary.append(dict(n=n,method=m,seed_count=len(rs),
        **{f'median_{c}':sorted((r[c] for r in rs), key=F)[2]
           for c in ('lambda_star_lower','lambda_star_upper','ratio_lower','ratio_upper')},
        strictly_suboptimal=sum(F(r['ratio_lower'])>1 for r in rs)))
dump('summary.csv',summary)
print('175 matched selector rows;',len(by_space),'seed/rank/distinct-atom-set groups.')
for r in summary:
    if r['n']==40: print(r)
