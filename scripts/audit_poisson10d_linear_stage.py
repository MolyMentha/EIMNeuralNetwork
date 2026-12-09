"""Independent audit of the full d=p=10 linear-batch experiment (no refitting)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import qmc
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
ARMS = {"linear_A0p5": 0.5, "linear_A2": 2, "linear_A8": 8}
SEEDS = tuple(range(101, 111))
RANKS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 60, 80, 100, 120, 160, 200, 240)
TARGETS = ("rational_mixture", "sine_product")
METRICS = ("relL2", "relH1", "relH1semi")
ARCHIVE = ROOT / "results/poisson10d_large_stage/fixed"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def js(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def index(items, fields):
    d = {tuple(row[key] for key in fields): row for row in items}
    require(len(d) == len(items), f"duplicate row key in {fields}")
    return d


def sobol(power, seed):
    return qmc.Sobol(10, scramble=True, seed=seed).random_base2(power)


def poles(t):
    return 0.5 + 0.28 * t + 0.30j


def field(x, w):
    v = np.ones((len(x), len(w)), dtype=np.complex128)
    for j in range(10):
        xj = x[:, j, None]
        v *= 4*xj*(1-xj)/(xj-w[:, j])
    return v


def component(x, w, v, j):
    if j == -1:
        return v
    z = x[:, j, None]
    return v*((1-2*z)*(z-w[:, j])-z*(1-z))/(z*(1-z)*(z-w[:, j]))


def norm_atoms(x, t):
    v = field(x, poles(t))
    return v / np.max(np.abs(v), axis=0)


def check_metrics(label, data):
    for row in data:
        n = int(row["n"])
        require(int(row["real_directions"]) == 2*n and 0 < int(row["rank"]) <= 2*n, f"rank {label}/{n}")
        z = np.asarray([float(row[m]) for m in METRICS + ("fit_residual", "test_residual", "scaled_condition")])
        require(np.all(np.isfinite(z)) and np.all(z > 0), f"nonfinite/invalid {label}/{n}")


def readings(raw_paths, deep, work):
    """Recompute all rank-one errors on the original test design, optionally endpoints.

    product/gradient and analytic data are evaluated here, not imported from the solver.
    Complex coefficient c_R - i*c_I means Re(phi*c) = Re(phi)*c_R + Im(phi)*c_I.
    """
    groups = []
    for name, seed, rank, t, coeff, data in raw_paths:
        if rank == 1 or deep:
            groups.append((name, seed, rank, poles(t), coeff[0::2]-1j*coeff[1::2], data))
    # All rank-one panels are one vectorized operation. Larger optional panels
    # use separate sets of 240 atoms to bound working memory.
    single = [g for g in groups if g[2] == 1]
    end = [g for g in groups if g[2] != 1]
    single_w = np.stack([g[3][0] for g in single])
    single_c = np.stack([g[4][0] for g in single])
    test = sobol(15, 40101)
    hidden = poles(2*sobol(6, 50001)-1)
    alpha = np.random.default_rng(50101).normal(size=64)
    alpha /= np.abs(alpha).sum()
    den = np.zeros((2, 2))
    num = np.zeros((len(groups), 2, 2))
    for i in range(0, len(test), 512):
        x = test[i:i+512]
        v0 = field(x, hidden)
        v1 = field(x, single_w)
        vk = [field(x, g[3]) for g in end]
        sx = np.sin(np.pi*x)
        u = np.prod(sx, axis=1)
        for j in range(-1, 10):
            part = int(j >= 0)
            sine = u if j < 0 else u*(np.pi*np.cos(np.pi*x[:, j])/sx[:, j])
            reference = np.column_stack(((component(x, hidden, v0, j)@alpha).real, sine))
            den[part] += np.sum(reference**2, axis=0)
            f = component(x, single_w, v1, j)[:, :, None]
            e = (f*single_c[None, :, :]).real - reference[:, None, :]
            num[:len(single), part] += np.sum(e**2, axis=0)
            for h, g in enumerate(end):
                pred = (component(x, g[3], vk[h], j)@g[4]).real
                num[len(single)+h, part] += np.sum((pred-reference)**2, axis=0)
    max_err = 0.
    for g, u2 in zip(single + end, num):
        val = np.stack((np.sqrt(u2[0]/den[0]), np.sqrt(u2.sum(0)/den.sum(0)), np.sqrt(u2[1]/den[1])), axis=1)
        stored = np.array([[float(g[-1][target][m]) for m in METRICS] for target in TARGETS])
        max_err = max(max_err, np.max(np.abs(val - stored)))
        np.testing.assert_allclose(val, stored, rtol=2e-7, atol=1e-10, err_msg=str(g[:3]))
    # Every full H1 entry, not only recomputed endpoints, must use this test-set
    # norm, including the value term; checking positivity alone would miss this.
    for row in work:
        t = TARGETS.index(row["target"])
        l2, h1, semi = [float(row[m]) for m in METRICS]
        expected = np.sqrt((l2**2*den[0, t]+semi**2*den[1, t])/den.sum(axis=0)[t])
        np.testing.assert_allclose(h1, expected, rtol=2e-8, atol=1e-11)
    return {"independent_32768_point_metric_triples": 2*len(groups),
            "independent_metric_max_abs_difference": float(max_err),
            "full_H1_norm_identity_rows": len(work)}


def verify(out, fixed, archive, deep):
    protocol = js(out/"protocol.json")
    require(tuple(protocol["seeds"]) == SEEDS and tuple(protocol["ranks"]) == RANKS, "protocol seeds/ranks")
    require(protocol["A_by_method"] == ARMS and protocol["d"] == protocol["p"] == 10, "protocol arms/dimensions")
    require(float(protocol["tau"]) == 1.05, "stabilization tolerance")
    require(protocol["mode"]=="full" and tuple(protocol["targets"])==TARGETS
            and (protocol["selection_points"],protocol["fit_points"],protocol["test_points"])==(1024,8192,32768)
            and protocol["spatial_grid_seeds"]==[20101,30101,40101] and
            (protocol["rho"],protocol["span"])==(.30,.28), "discretization or dictionary mismatch")
    for name in ("run_poisson10d_10param.py","run_poisson10d_seim.py","run_poisson10d_linear_stage.py",
                 "run_poisson10d_large_stage.py","run_poisson10d_large_stage_fixed.py"):
        require(sha(Path(__file__).with_name(name))==protocol["source_sha256"][name],f"changed solver core {name}")
    # Old and new data layers must remain matched even when the fixed baseline is rerun.
    fixed_rows = rows(fixed/"raw.csv")
    keys = ("method", "seed", "target", "n")
    old_m = index(rows(archive/"raw.csv"), keys)
    new_m = index(fixed_rows, keys)
    require(set(old_m) == set(new_m) == {(m,"0",t,str(n)) for m in ("tensor2","tensor3")
                                        for t in TARGETS for n in RANKS}, "fixed baseline coverage")
    check_metrics("fixed", fixed_rows)
    max_fixed = 0.
    for key, old in old_m.items():
        for m in METRICS+("fit_residual","test_residual"):
            a, b = float(new_m[key][m]), float(old[m])
            np.testing.assert_allclose(a, b, rtol=2e-7, atol=1e-10, err_msg=str((key,m)))
            max_fixed=max(max_fixed, abs(a-b))
    for base in (fixed, archive):
        seal = js(base/"audit.json")
        require(seal["complete_verified"], f"unverified {base}")
        for f, h in seal["sha256"].items():
            require(sha(base/f)==h, f"modified fixed artifact {base/f}")
    olds = index(rows(archive/"steps.csv"),("method","seed","n"))
    fixes = index(rows(fixed/"steps.csv"),("method","seed","n"))
    require(set(fixes)==set(olds)=={(t,"0",str(n)) for t in ("tensor2","tensor3") for n in range(1,241)},
            "fixed step coverage")
    for (tag,seed,n), row in fixes.items():
        q = int(tag[-1])**10
        other = olds[tag,seed,n]
        require(row["stage_checked"].lower()=="false" and int(row["swaps"])==0 and
                int(row["candidate_scores"])==int(n)*q and int(row["batch"])==q
                and row["chosen_index"]==other["chosen_index"] and row["pivot_index"]==other["pivot_index"],
                f"fixed tensor selection accounting {tag}/{n}")
    early = 0
    raw_all, steps_all, paths = [], [], []
    grid = sobol(10, 20101)
    for tag in ("tensor2","tensor3"):
        require(sha(archive/f"{tag}_dictionary.npy")==sha(fixed/f"{tag}_dictionary.npy"),f"{tag} pole pool")
        with np.load(fixed/f"{tag}_0.npz") as f, np.load(archive/f"{tag}_0.npz") as old:
            for field_name in ("data","nodes","aux"):
                np.testing.assert_array_equal(f[field_name], old[field_name])
            for j in (0,-1):
                n = RANKS[j]
                jj = RANKS.index(n)
                paths.append((tag,0,n,f["data"][:n],f["coefficients"][:2*n,2*jj:2*jj+2],
                              {t:new_m[tag,"0",t,str(n)] for t in TARGETS}))
    batches = set()
    max_h = 0.
    for seed in SEEDS:
        for tag, a in ARMS.items():
            prefix = f"{tag}_{seed}"
            done = js(out/f"{prefix}.done.json")
            names = (f"{prefix}_raw.csv",f"{prefix}_steps.csv",f"{prefix}.npz")
            for nm in names:
                require(sha(out/nm)==done["sha256"][nm],f"checksum {nm}")
            data, stages = [rows(out/f) for f in names[:2]]
            rm = index(data, keys)
            require(set(rm)=={(tag,str(seed),t,str(n)) for t in TARGETS for n in RANKS}, f"coverage {prefix}")
            require(len(stages)==240 and all((s["method"],int(s["seed"]),int(s["n"]))==(tag,seed,k)
                        for k,s in enumerate(stages,1)), f"missing stage {prefix}")
            check_metrics(prefix,data)
            with np.load(out/names[2]) as z:
                t,sit,C = z["params"],z["sites"],z["coefficients"]
                require(t.shape==(240,10) and sit.shape==(240,240) and C.shape==(480,2*len(RANKS)),
                        f"bad checkpoint shape {prefix}")
                require(np.isfinite(C).all() and len(np.unique(t,axis=0))==240,f"checkpoint values {prefix}")
                for j,n in enumerate(RANKS):
                    require(np.count_nonzero(C[2*n:,2*j:2*j+2])==0,f"nonprefix fit {prefix}/n={n}")
                    if n==1 or (n==240 and seed==SEEDS[0]):
                        paths.append((tag,seed,n,t[:n],C[:2*n,2*j:2*j+2],
                                      {tg:rm[tag,str(seed),tg,str(n)] for tg in TARGETS}))
                score=swaps=0
                for k,s in enumerate(stages,1):
                    size=math.ceil(a*k)
                    score+=size
                    swaps+=int(s["swaps"])
                    # Reconstruct the largest arm and take its prefix. A separately
                    # seeded run, a floor rule, or a fresh low-A list would fail.
                    rng=np.random.default_rng(np.random.SeedSequence([20261206,seed,k]))
                    block=rng.uniform(-1.,1.,size=(8*k,10))[:size]
                    digest=hashlib.sha256(block.tobytes()).hexdigest()
                    require(digest==s["batch_sha256"], f"incorrect paired draw {prefix}/{k}")
                    require((seed,k,tag) not in batches, f"duplicate stage {prefix}/{k}")
                    batches.add((seed,k,tag))
                    winner,i=int(s["winning_index"]),int(s["pivot_site"])
                    require(0<=winner<size and 0<=i<1024, f"invalid index {prefix}/{k}")
                    np.testing.assert_array_equal(t[k-1],block[winner])
                    ids=sit[k-1,:k]
                    require((ids>=0).all() and (ids<1024).all() and len(set(ids))==k
                            and (sit[k-1,k:]==-1).all(),f"invalid sites {prefix}/{k}")
                    h=float(s["hmax"])
                    lam=float(s["lambda_grid"])
                    require(s["stage_checked"].lower()=="true" and 1-1e-8<=h<=1.05*(1+1e-9)
                            and h<=lam+1e-8 and lam<=h*k*(1+1e-8), f"stabilization {prefix}/{k}")
                    require(int(s["swaps"])>=0 and swaps==int(s["cumulative_swaps"]) and
                            (size,score)==(int(s["batch_size"]),int(s["cumulative_scores"]))
                            and np.isfinite(float(s["pivot"])) and float(s["pivot"])>1e-13,
                            f"stage accounting {prefix}/{k}")
                    if k in RANKS:
                        require(all(int(rm[tag,str(seed),tar,str(k)]["candidate_scores"])==score
                                    for tar in TARGETS),f"readout budget {prefix}/{k}")
                    if k in (1,2,4,8):
                        v=norm_atoms(grid,block)
                        if k>1:
                            prev=sit[k-2,:k-1]
                            old=norm_atoms(grid,t[:k-1])
                            v-=old@np.linalg.solve(old[prev], v[prev])
                        require(k!=1 or winner==0,f"nonstandard tie rule {prefix}")
                        vals=np.abs(v)
                        np.testing.assert_allclose(vals[i,winner],vals.max(),rtol=3e-8,atol=2e-12)
                        np.testing.assert_allclose(vals[i,winner],float(s["pivot"]),rtol=3e-8,atol=2e-12)
                        early+=1
                    max_h=max(max_h,h)
            raw_all.extend(data)
            steps_all.extend(stages)
    # The archival summaries used by external plots must match the per-seed files.
    for file, items, names in (("raw.csv",raw_all,keys),("steps.csv",steps_all,("method","seed","n"))):
        agg = [r for r in rows(out/file) if r["method"] in ARMS]
        require(index(agg,names)==index(items,names),f"aggregate {file} differs from checkpoints")
    metrics=readings(paths,deep,raw_all+fixed_rows)
    return {"complete_verified":True, "selection_fit_test_points":[1024,8192,32768],
            "seeds":list(SEEDS), "rank_checkpoints":list(RANKS), "A_by_method":ARMS,
            "fresh_paths":len(ARMS)*len(SEEDS),"fixed_paths":2,
            "fresh_stages_checked":len(batches), "full_CPU_candidate_rescore_stages":early,
            "fresh_raw_rows":len(raw_all), "fixed_raw_rows":len(fixed_rows),
            "paired_prefix_sha256_replay":True, "max_cardinal_abs_grid":max_h,
            "fixed_archive_max_abs_metric_difference":max_fixed,
            "fixed_archive_distinct_rerun_directory":fixed.resolve()!=archive.resolve(),
            "cumulative_candidate_scores_per_path":{tag:sum(math.ceil(a*k) for k in range(1,241))
                                                    for tag,a in ARMS.items()},
            **metrics, "sha256":{f:sha(out/f) for f in ("raw.csv","steps.csv","protocol.json")},
            "audit_script_sha256":sha(Path(__file__))}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output",type=Path,default=ROOT/"results/poisson10d_linear_stage",
                   help="complete experiment directory to verify")
    p.add_argument("--fixed",type=Path,help="new deterministic fixed baseline; default: OUTPUT/fixed")
    p.add_argument("--archive",type=Path,default=ARCHIVE)
    p.add_argument("--deep-endpoints",action="store_true",help="also directly reevaluate n=240 for seed 101 and both baselines")
    p.add_argument("--audit-json",type=Path,help="defaults to OUTPUT/linear_audit.json")
    a=p.parse_args()
    with threadpool_limits(limits=2):
        evidence=verify(a.output,a.fixed or (a.output/"fixed"),a.archive,a.deep_endpoints)
    text=json.dumps(evidence,indent=2,allow_nan=False)
    (a.audit_json or (a.output/"linear_audit.json")).write_text(text+"\n",encoding="utf-8")
    print(text)
