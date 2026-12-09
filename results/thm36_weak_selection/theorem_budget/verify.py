"""Independent audit of printed budgets, full paths and continuous test scores."""
from collections import Counter, defaultdict
import csv
from decimal import Decimal, localcontext, ROUND_CEILING
from fractions import Fraction as F
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np

here=Path(__file__).resolve().parent
P=json.loads((here/"protocol.json").read_text())
record=json.loads((here/"run_record.json").read_text())
for p,sha in record["sha256"].items():
    assert hashlib.sha256((here/p).read_bytes()).hexdigest()==sha,p
peaks=np.array([[float(F(z)) for z in row] for row in P["peak_values"]])
fine=np.linspace(0,1,193)
fine_values=np.column_stack([np.interp(fine,np.linspace(0,1,7),col) for col in peaks.T])
param=np.linspace(0,1,421)
center=np.array([float(F(x)) for x in P["centers"]])
width=float(F(P["width"]))
hat=np.maximum(0.,1-abs(param[:,None]-center)/width)
G=fine_values@hat.T
scaled={"eighth":F(1,8),"quarter":F(1,4)}
keys=Counter()
path_stats=defaultdict(list)
step_stats=defaultdict(list)


@lru_cache(maxsize=None)
def dense(selected,rows):
    if not selected:
        return np.max(abs(G),axis=0).max(),np.max(abs(fine_values),axis=0),1.,0.,0.
    E=fine_values[:,selected]
    ii=np.asarray(rows)*32
    H=np.linalg.solve(E[ii].T,E.T).T
    R=G-H@G[ii]
    T=fine_values-H@fine_values[ii]
    lmb=abs(H).sum(axis=1).max()
    return np.max(abs(R)),abs(T).max(axis=0),1+lmb,lmb,abs(H).max()


def parse_nodes(s):
    return tuple(map(int,s.split(","))) if s else ()


rows_replayed=0
max_err=0.
max_budget_rel_err=0.
stage_upper=0.
absolute_lower_ratio=float("inf")
selected=nodes=()
rng=None
with localcontext() as ctx, gzip.open(here/"steps.csv.gz","rt",newline="",encoding="utf-8") as f:
    ctx.prec=65
    log=(Decimal(P["n"])*20).ln()
    for r in csv.DictReader(f):
        k=int(r["step"]);N=int(r["N"]);rep=int(r["replicate"]);th=F(r["theta"]);arm=r["arm"]
        identity=(th,arm,rep)
        if k==1:
            selected=nodes=()
            assert not step_stats[identity]
            ai=P["proposed_batches"].index(arm)
            ii=P["theta"].index(str(th))
            rng=np.random.default_rng(np.random.SeedSequence([P["seed_root"],ii,ai,rep])) if rep%25==0 else None
        assert k==len(step_stats[identity])+1
        assert parse_nodes(r["old_nodes"])==nodes
        sig=F(r["sigma_exact"]);gam=F(r["gamma_exact"])
        phi=(1-th)*sig/(gam*P["L"])
        phip=(1-th)*sig/((1+F(P["tau"])*(k-1))*P["L"])
        rho=min(F(P["r0"]),phi); prior=min(F(P["r0"]),phip)
        assert rho==F(r["rho_exact"]) and prior==F(r["rho_a_priori"])
        fctr=scaled.get(arm,F(1))/(prior if arm=="a_priori_eq_3_13" else rho)
        correct=(Decimal(fctr.numerator)/Decimal(fctr.denominator)*log).to_integral_value(rounding=ROUND_CEILING)
        assert N==int(correct)
        q=F(r["q_exact"])
        assert q>=rho and gam<=1+F(P["tau"])*(k-1)
        if arm not in scaled:
            observed=float(r["conditional_failure"])
            assert observed<=float(F(P["zeta"])/P["n"])
        if rng is not None:
            s,h,dg,dl,eh=dense(selected,nodes)
            max_err=max(max_err,abs(s-float(sig)),abs(dg-float(gam)),abs(dl-float(F(r["lambda_exact"]))))
            stage_upper=max(stage_upper,eh)
            t=rng.random(N)
            scores=np.maximum(0.,1-abs(t[:,None]-center)/width)*h
            qidx,j=np.unravel_index(scores.argmax(),scores.shape)
            assert float(r["selected_t"])==t[qidx] and int(r["winner_atom"])==j
            max_err=max(max_err,abs(scores[qidx,j]-float(r["winning_score"])))
            assert int(r["step_success"])==int(scores[qidx,j]>=float(th*sig))
            rows_replayed+=1
        if not int(r["stop_no_progress"]):
            selected+=int(r["winner_atom"]),
            nodes=parse_nodes(r["new_nodes"])
            assert len(set(selected))==len(set(nodes))==k
        keys[(th,arm)]+=1
        step_stats[identity].append(r)
assert max_err < 1e-10
assert stage_upper <= float(F(P["tau"]))+1e-12
with open(here/"paths.csv",newline="",encoding="utf-8") as f:
    for r in csv.DictReader(f):
        th=F(r["theta"]);key=(th,r["arm"]);identity=(*key,int(r["replicate"]))
        ss=step_stats.pop(identity)
        assert len(ss)==int(r["steps"])
        assert sum(int(x["N"]) for x in ss)==int(r["total_budget"])
        assert sum(int(x["swaps"]) for x in ss)==int(r["swaps"])
        passed=all(int(x["step_success"]) for x in ss) and len(ss)==P["n"]
        assert passed==bool(int(r["all_steps_success"]))
        if passed:
            sig=F(ss[-1]["sigma_exact"])
            assert sig==F(r["terminal_error_exact"])
            rhs=F(r["entropy_rhs_lower_to_n"])
            assert rhs>=sig**P["n"]
            absolute_lower_ratio=min(absolute_lower_ratio,float(rhs/sig**P["n"])**(1/P["n"]))
        path_stats[key].append(passed)
assert not step_stats
with open(here/"summary.csv",newline="",encoding="utf-8") as f:
    for r in csv.DictReader(f):
        key=(F(r["theta"]),r["arm"])
        xs=path_stats[key]
        assert len(xs)==P["replicates_per_arm"] and sum(xs)==int(r["successes"])
        assert float(r["wilson95_low"])<=float(r["exact_path_hit"])<=float(r["wilson95_high"])
        if r["arm"] not in scaled:
            assert float(r["wilson95_low"])>1-float(F(P["zeta"]))
a=dict(status="PASS",verified_paths=sum(map(len,path_stats.values())),verified_budget_rows=sum(keys.values()),
       independently_replayed_uniform_candidate_batches=rows_replayed,dense_norm_or_score_absolute_error_max=max_err,
       maximum_cardinal_on_independent_dense_replays=stage_upper,
       min_certified_ratio_rhs_lower_over_error=absolute_lower_ratio)
(here/"verification.json").write_text(json.dumps(a,indent=2)+"\n",encoding="utf-8")
print(a)
