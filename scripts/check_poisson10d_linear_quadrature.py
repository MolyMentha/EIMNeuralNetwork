"""n=240 fixed-coefficient quadrature check; distinct 65,536-point Sobol design."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit_poisson10d_linear_stage import ARMS, ROOT, TARGETS, component, field, poles, require, rows, sha, sobol


def load(out):
    models, original = {}, {}
    for tag in ("tensor2", "tensor3", *ARMS):
        fixed = tag.startswith("tensor")
        seed = 0 if fixed else 101
        prefix = f"{tag}_{seed}"
        folder = out/"fixed" if fixed else out
        file = folder/f"{prefix}.npz"
        with np.load(file) as z:
            w = poles(z["data" if fixed else "params"])
            c = z["coefficients"][:,-2:]
            require(w.shape==(240,10) and c.shape==(480,2),f"n=240 checkpoint required for {tag}")
            models[tag] = (file, w, c[0::2]-1j*c[1::2])
        endpoint = [r for r in rows(folder/("raw.csv" if fixed else f"{prefix}_raw.csv"))
                    if r["method"]==tag and int(r["n"])==240 and int(r["seed"])==seed]
        require(sorted(r["target"] for r in endpoint)==sorted(TARGETS),f"missing targets: {tag}")
        for r in endpoint:
            original[tag,r["target"]] = np.array([float(r[m]) for m in ("relL2","relH1","relH1semi")])
    return models, original


def evaluate(models, power, scramble_seed, blocksize):
    """Direct analytical values and first derivatives; only blocksize locations in memory."""
    xs = sobol(power, scramble_seed)
    hidden = poles(2*sobol(6,50001)-1)
    alpha = np.random.default_rng(50101).normal(size=64)
    alpha /= np.abs(alpha).sum()
    den = np.zeros((2,2))
    num = {tag:np.zeros_like(den) for tag in models}
    for k in range(0,len(xs),blocksize):
        x = xs[k:k+blocksize]
        vals = {tag:field(x, w) for tag, (_,w,_) in models.items()}
        v = field(x,hidden)
        sx = np.sin(np.pi*x)
        u = np.prod(sx,axis=1)
        for j in range(-1,10):
            part = int(j>=0)
            sine = u if j<0 else u*(np.pi*np.cos(np.pi*x[:,j])/sx[:,j])
            truth = np.column_stack(((component(x,hidden,v,j)@alpha).real,sine))
            den[part] += np.sum(truth**2,axis=0)
            for tag,(_,w,c) in models.items():
                pred = (component(x,w,vals[tag],j)@c).real
                num[tag][part] += np.sum((pred-truth)**2,axis=0)
    return {(tag,target): np.array([np.sqrt(err[0,t]/den[0,t]),
                                    np.sqrt(err[:,t].sum()/den[:,t].sum()),np.sqrt(err[1,t]/den[1,t])])
            for tag,err in num.items() for t,target in enumerate(TARGETS)}


def main(out,blocksize):
    require(blocksize>=1,"blocksize must be positive")
    models,orig = load(out)
    # Preselected first random seed and A=2 midpoint; verify the evaluator independently
    # on the very primary quadrature before examining refinement results.
    primary = evaluate({"linear_A2":models["linear_A2"]},15,40101,blocksize)
    replay_error = max(np.max(np.abs(v-orig[key])) for key,v in primary.items())
    for key,v in primary.items():
        np.testing.assert_allclose(v,orig[key],rtol=2e-7,atol=1e-10)
    refined = evaluate(models,16,99101,blocksize)
    archive = ROOT/"results/poisson10d_large_stage/quad_refinement.csv"
    baseline_diff = []
    for row in rows(archive):
        if row["method"] in ("tensor2","tensor3"):
            ref = np.array([float(row[m]) for m in ("relL2","relH1","relH1semi")])
            got = refined[row["method"],row["target"]]
            np.testing.assert_allclose(got,ref,rtol=2e-7,atol=1e-10)
            baseline_diff.append(np.max(np.abs(got-ref)))
    require(len(baseline_diff)==4,"expected four archive fixed endpoints")
    orders = {}
    mnames = ("relL2","relH1","relH1semi")
    result = []
    for target in TARGETS:
        orders[target]={}
        for j,m in enumerate(mnames[:2]):
            old=sorted(models,key=lambda tag:orig[tag,target][j])
            new=sorted(models,key=lambda tag:refined[tag,target][j])
            orders[target][m]={"primary_ascending":old,"refined_ascending":new,"unchanged":old==new}
        for tag,(path,_,_) in models.items():
            record={"method":tag,"seed":0 if tag.startswith("tensor") else 101,"target":target,"n":240,
                    "primary_points":32768,"primary_scramble_seed":40101,"refined_points":65536,
                    "refined_scramble_seed":99101,"model_sha256":sha(path)}
            for j,m in enumerate(mnames):
                record["primary_"+m]=orig[tag,target][j]
                record["refined_"+m]=refined[tag,target][j]
            result.append(record)
    with (out/"quadrature_check.csv").open("w",encoding="utf-8",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]))
        writer.writeheader()
        writer.writerows(result)
    meta={"rank":240,"fresh_seed":101,"fixed_seed_label":0,"independent_scrambled_sobol":
          {"primary":{"seed":40101,"size":32768},"refined":{"seed":99101,"size":65536}},
          "reuse_archive_refinement_design":str(archive.relative_to(ROOT)),
          "no_refit":True,"analytic_gradients":True,"full_H1_includes_value":True,
          "blocksize":blocksize,"blas_threads":1,"rankings":orders,
          "original_A2_independent_replay_max_abs_diff":float(replay_error),
          "fixed_refined_archive_max_abs_diff":float(max(baseline_diff)),
          "quadrature_check_sha256":sha(out/"quadrature_check.csv"),"source_sha256":sha(Path(__file__)),
          "evaluator_sha256":sha(Path(__file__).with_name("audit_poisson10d_linear_stage.py")),
          "scope":"Two deterministic paths and one preselected seed for each A; not a ten-seed ranking."}
    (out/"quadrature_check.json").write_text(json.dumps(meta,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print(json.dumps(meta,indent=2,allow_nan=False),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_linear_stage")
    p.add_argument("--block",type=int,default=512)
    a=p.parse_args()
    with threadpool_limits(limits=1):
        main(a.output,a.block)
