"""Independent direct-collocation replay and integrity check for the frozen-state study."""
import csv
import gzip
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

for key in "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS":
    os.environ[key] = "1"

import numpy as np
from scipy.stats import qmc

DATA = Path(__file__).resolve().parent / "data"


def rows(name):
    op = gzip.open if name.endswith(".gz") else open
    with op(DATA / name, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def grid(k, seed):
    return 2 * qmc.Sobol(d=2, scramble=True, seed=seed).random_base2(k) - 1


def atoms(points, p):
    x, y = points.T
    wx, wy = p.T
    xx = np.subtract.outer(wx, x)
    yy = np.subtract.outer(wy, y)
    return (((1.-x**2)*(1.-y**2))[None, :] / (xx*yy)).T


def new_poles(t):
    return np.column_stack([(1.35+.5*t[:, j])*np.exp(2j*np.pi*t[:, j+1]) for j in (0,2)])


def replay():
    audit = json.loads((DATA / "audit.json").read_text(encoding="utf-8"))
    P = json.loads((DATA / "protocol.json").read_text(encoding="utf-8"))
    frozen = json.loads((DATA / "frozen_states.json").read_text(encoding="utf-8"))
    for file, h in audit["artifacts"].items():
        assert hashlib.sha256((DATA/file).read_bytes()).hexdigest() == h
    state_records = rows("states.csv")
    path = {}
    grouped = defaultdict(Counter)
    unique = set()
    for row in rows("batch_trials.csv.gz"):
        seed, k, n, rid = (int(row[q]) for q in ("seed","rank","N","replicate"))
        m = row["method"]
        key = seed,k,m,n,rid
        assert key not in unique
        unique.add(key)
        for th, col in ((.8,"hit_theta_080"),(.9,"hit_theta_090")):
            ok = int(float(row["ratio"]) >= th)
            assert ok == int(row[col])
            grouped[seed,k,m,n][th] += ok
        if rid in (0,7,91,255):
            path[key] = float(row["ratio"])
    for x in rows("conditional_results.csv"):
        key = int(x["seed"]),int(x["rank"]),x["method"],int(x["N"])
        assert grouped[key][float(x["theta"])] == int(x["batch_hits"])
    worst = 0.
    n_compare = 0
    for item in state_records:
        seed, rank = int(item["seed"]), int(item["rank"])
        m = item["method"]
        record = frozen[f"{seed}/{rank}/{m}"]
        Z = grid(12,9000+seed)
        X = grid(10,5000+seed)
        sel = np.array(record["nodes"], dtype=int)
        uv = np.asarray(record["frozen_poles"], dtype=float).reshape(rank,2,2)
        basis = uv[:,:,0] + 1j*uv[:,:,1]
        if rank:
            B = atoms(X,basis)                    # no basis normalization needed for coefficients
            W = atoms(Z,basis)
        else:
            B, W = np.empty((len(X), 0)), np.empty((len(Z),0))

        def scores(u):
            a = atoms(X,new_poles(u))
            b = atoms(Z,new_poles(u))
            sup = abs(a).max(axis=0)
            if rank:
                coeff = np.linalg.solve(B[sel,:],a[sel,:])
                a = a - B@coeff
                b = b - W@coeff
            return abs(a).max(axis=0)/sup, abs(b).max(axis=0)/sup

        s = float(item["sigma_ref"])
        a,b = scores(np.array(record["best_theta_radius_01"])[None,:])
        err = abs(a[0]/s - 1)
        assert err < 1.e-7, (seed,rank,m,err)
        assert abs(max(s,b[0])/s - float(item["probe_to_Xi_at_ref_winner"])) < 1.e-7
        rng = np.random.default_rng(np.random.SeedSequence((P["sampling_seed_base"],seed)).spawn(4)[-1])
        dims = (P["repeats_per_state_per_budget"],max(P["budgets"]),4)
        u = rng.random(dims)
        for rid in (0,7,91,255):
            a,_ = scores(u[rid])
            for n in P["budgets"]:
                d = abs(a[:n].max()/s - path[seed,rank,m,n,rid])
                worst = max(worst,float(d))
                n_compare += 1
                assert d < 1.e-7, (seed,rank,m,n,rid,d)
    result = dict(passed=True, raw_count=len(unique), state_refs=len(state_records),
                  batch_replays=n_compare, largest_absolute_ratio_error=worst)
    out = Path(__file__).resolve().parent / "verification.json"
    out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    replay()
