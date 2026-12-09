"""Reproduce the 2-D complex-pole CMAME interpolation benchmark.

python supplementary/limited_eim_comparison/rational.py --workers 3

The default is the paper's 10 seeds, 1024/32768 independent Sobol points
and 50 enrichments. Selection never accesses held-out values. If an optional
fixed-pool experiment is requested, *all* pool columns are always eligible,
including previously selected raw atoms: for the limiter re-selection is a
valid enrichment of the modified space, not an automatic zero residual.
"""
from __future__ import annotations

import os
for env_name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[env_name] = "1"

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_stabilized_eim_core_experiments import (sobol_points, sample_poles,
                                                 rational_values, smooth_target)

DEFAULT = ROOT / "results" / "limited_eim_comparison" / "rational"
CLOCK = time.perf_counter


def cardinal_update(old, q, hy, n, limited):
    """Complex row vectors; take a convex chord from old values to the trial.

    q=R(x)/R(y) comes from an unmodified winning raw atom. a is local to x:
    probe coefficients are NOT estimated by fitting/interpolating a grid a.
    """
    trial = np.empty((len(q), n), dtype=np.complex128)
    if n > 1:
        trial[:, :-1] = old - q[:, None] * hy
    trial[:, -1] = q
    if not limited:
        return trial, q, 0
    t = np.abs(trial).sum(axis=1)
    mask = t > float(n)
    count = int(mask.sum())
    if count:
        s = np.abs(old[mask]).sum(axis=1)
        a = np.clip((n - s) / (t[mask] - s), 0., 1.)
        g = q.copy()
        g[mask] *= a
        if n > 1:
            trial[mask, :-1] = old[mask] - g[mask, None] * hy
        trial[mask, -1] = g[mask]
        return trial, g, count
    return trial, q, 0


def build(seed, kind, nmax, fixed, mtrain, tau):
    x = sobol_points(mtrain, seed + 5000)
    tic = CLOCK()
    Q = np.zeros((mtrain, nmax), dtype=np.complex128)
    rows = np.zeros(nmax, dtype=int)
    H = np.empty((mtrain, 0), dtype=np.complex128)
    Hhist = np.zeros((nmax, nmax), dtype=np.complex128)
    Ahist = np.empty_like(Q)
    path = []; rec = []
    pool, pool_atoms, scales = None, None, None
    if fixed:
        pool = sample_poles(fixed, seed + 104729)
        pool_atoms = rational_values(x, pool)
        scales = np.max(np.abs(pool_atoms), axis=0)
        pool_atoms = pool_atoms / scales[None, :]
    precomp = CLOCK() - tic
    secs, swaps, stage_scans, clips, scans, candidates, gemm = precomp, 0, 0, 0, 0, 0, 0
    exchange_updates, chord_entries, n_eval, atom_init = 0, 0, 0, fixed * mtrain
    for k in range(nmax):
        tic = CLOCK()
        n = k + 1
        count = fixed if fixed else max(32, 2*n)
        if not fixed:
            pool = sample_poles(count, seed + 104729*n)
            pool_atoms = rational_values(x, pool)
            scales = np.max(np.abs(pool_atoms), axis=0)
            pool_atoms = pool_atoms / scales[None, :]
            n_eval += count*mtrain
        if k:
            coef = np.linalg.solve(Q[rows[:k], :k], pool_atoms[rows[:k], :])
            R = pool_atoms - Q[:, :k] @ coef
        else:
            R = pool_atoms
        magnitude = np.abs(R)
        w = int(np.argmax(np.max(magnitude, axis=0)))
        y = int(np.argmax(magnitude[:, w]))
        raw = pool_atoms[:, w].copy()
        den = R[y, w]
        if abs(den) < 1e-13 or y in rows[:k]:
            raise RuntimeError(f"degenerate pivot {seed=} {kind=} {n=} {den=}")
        q = R[:, w]/den
        hy = H[y].copy()
        Hhist[k, :k] = hy
        H, g, clipped = cardinal_update(H, q, hy, n, kind == "limited")
        Q[:, k] = g
        rows[k] = y
        step_swaps = []
        if kind == "stage":
            while True:
                # Rank-one cardinal update is equivalent to recomputing
                # A(A[rows])**-1 after a change of one interpolation node.
                ah = np.abs(H)
                u, j = np.unravel_index(np.argmax(ah), H.shape)
                stage_scans += mtrain*n
                if ah[u, j] <= tau*(1+1e-12):
                    break
                v = H[:, j].copy() / H[u, j]
                b = H[u].copy()
                b[j] -= 1.
                H -= v[:, None] * b
                step_swaps.append((int(u), int(j), b))
                rows[j] = u
                if len(step_swaps) > 1024:
                    raise RuntimeError("point-exchange safeguard triggered")
        secs += CLOCK()-tic
        swaps += len(step_swaps)
        clips += clipped
        candidates += count
        scans += mtrain*count
        gemm += mtrain*count*k
        exchange_updates += mtrain*n*len(step_swaps)
        chord_entries += mtrain*n if kind == "limited" else 0
        # All reporting-only metrics and IO are outside measured offline time.
        nerr = float(np.max(np.abs(H[rows[:n]]-np.eye(n))))
        if nerr > 3e-7:
            raise AssertionError(f"grid cardinality failure {n=} {nerr=}")
        lam = float(np.abs(H).sum(axis=1).max())
        if kind == "limited" and lam > n+1e-10:
            raise AssertionError("limited grid norm exceeded rank")
        if kind == "stage" and lam > tau*n+1e-8:
            raise AssertionError("stage grid norm exceeded guard")
        rec.append(dict(case="rational_fixed" if fixed else "rational_fresh",
                        method=kind, seed=seed, n=n, lambda_grid=lam,
                        grid_cardinal_defect=nerr, winner=w, pivot_index=y, pivot_abs=float(abs(den)),
                        offline_seconds=secs, swaps_cum=swaps, swaps_step=len(step_swaps),
                        clipped_grid_step=clipped, clipped_grid_cum=clips,
                        score_entries_cum=scans, candidate_count_cum=candidates,
                        candidate_atom_values_cum=n_eval+atom_init,
                        candidate_projection_complex_macs_cum=gemm,
                        exchange_scan_entries_cum=stage_scans,
                        exchange_update_entries_cum=exchange_updates, chord_scan_entries_cum=chord_entries))
        path.append(dict(pole=pool[w].copy(), scale=float(scales[w]), den=den,
                         rows=rows[:n].copy(), y=y, before=hy, changes=step_swaps))
        Ahist[:, k] = raw
    return x, path, Ahist, Hhist, rec


def evaluate(seed, kind, test_count, x, path, raw, rec, chunk):
    z = sobol_points(test_count, seed+9000)
    yt, yz = smooth_target(x), smooth_target(z)
    y_norm = np.linalg.norm(yz)
    poles = np.array([v["pole"] for v in path])
    scales = np.array([v["scale"] for v in path])
    nr = len(path)
    bounds = np.zeros(nr); normerr = np.zeros(nr); abserr = np.zeros(nr)
    newerr = np.zeros(nr); eval_sec = np.zeros(nr); test_clips = np.zeros(nr, int)
    peratom_err = np.zeros((nr, nr)); peratom_mag = np.zeros(nr)
    # Calculate in chunks so diagnostics H @ A[rows] include *all* selected
    # raw atoms, independently of errors on preceding steps or training points.
    for a in range(0, len(z), chunk):
        b = min(a+chunk, len(z))
        t0 = CLOCK()
        az = rational_values(z[a:b], poles)/scales
        peratom_mag = np.maximum(peratom_mag, np.abs(az).max(axis=0))
        H = np.empty((b-a, 0), dtype=np.complex128)
        setup = CLOCK()-t0
        for k, stage in enumerate(path):
            t0 = CLOCK()
            n = k+1
            ro = path[k-1]["rows"] if k else []
            q = (az[:, k]-H @ raw[ro, k])/stage["den"]
            hy = stage["before"]
            H, _, clipped = cardinal_update(H, q, hy, n, kind == "limited")
            for u, j, bvec in stage["changes"]:
                # Initial H on the analysis points has its own entries;
                # the denominator must be the *training* pivot, not a probe.
                H -= (H[:, j].copy() / (1. + bvec[j]))[:, None] * bvec
            rr = stage["rows"]
            normerr[k] += float(np.linalg.norm(H @ yt[rr]-yz[a:b])**2)
            err = np.abs(H @ raw[rr, :n]-az[:, :n])
            peratom_err[k, :n] = np.maximum(peratom_err[k, :n], err.max(axis=0))
            abserr[k] = max(abserr[k], float(err.max()))
            newerr[k] = max(newerr[k], float(err[:, k].max()))
            bounds[k] = max(bounds[k], float(np.abs(H).sum(axis=1).max()))
            test_clips[k] += clipped
            eval_sec[k] += CLOCK()-t0 + setup/nr
    for k in range(nr):
        rec[k].update(lambda_test=bounds[k], test_rel_l2=np.sqrt(normerr[k])/y_norm,
                      repro_max_abs=abserr[k], repro_new_abs=newerr[k],
                      repro_max_rel=float(max(peratom_err[k, :k+1]/peratom_mag[:k+1])),
                      diagnostic_seconds=float(np.sum(eval_sec[:k+1])),
                      clipped_test_step=int(test_clips[k]), clipped_test_cum=int(sum(test_clips[:k+1])))
        if kind == "limited" and bounds[k] > k+1+1e-9:
            raise AssertionError("held-out limiter bound failed")


def dumpcsv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def task(args):
    case, kind, seed, n, ntrain, ntest, fs, tau, out, chunk = args
    x, path, raw, hy, rec = build(seed, kind, n, fs if case == "rational_fixed" else 0, ntrain, tau)
    evaluate(seed, kind, ntest, x, path, raw, rec, chunk)
    stem = f"{case}_seed{seed:02}_{kind}"
    rows_hist = np.full((n, n), -1, dtype=int)
    for i, p in enumerate(path):
        rows_hist[i,:i+1] = p["rows"]
    np.savez_compressed(out / (stem + ".npz"),
                        poles=np.array([p["pole"] for p in path]), scales=[p["scale"] for p in path],
                        rows_history=rows_hist, pivots=[p["y"] for p in path],
                        pivot_values=[p["den"] for p in path], winner=[r["winner"] for r in rec],
                        h_at_pivot=hy, selected_grid=raw)
    dumpcsv(out/(stem+".csv"), rec)
    print(f"{stem}: n={n}, Lambda_test={rec[-1]['lambda_test']:.6g}, relL2={rec[-1]['test_rel_l2']:.6g}", flush=True)
    return rec


def audit_original(out):
    """Read artifacts (no reruns); test original configuration by default."""
    import pandas as pd
    cfg = json.loads((out/"protocol.json").read_text(encoding="utf8"))
    expected = (cfg["cases"], cfg["seeds"], cfg["methods"], cfg["rank"], cfg["train"], cfg["test"], cfg["tau"])
    assert expected == (["rational_fresh"], list(range(1,11)), ["standard","stage","limited"], 50,1024,32768,1.05)
    src = ROOT/"results"/"stabilized_eim_full"/"e1_e2_rational_metrics.csv"
    d = pd.read_csv(out/"rational_metrics.csv")
    assert len(d) == len(d.drop_duplicates(["method","seed","n"])) == 1500
    assert np.isfinite(d.select_dtypes("number")).all().all()
    archive = pd.read_csv(src).replace({"method":{"Standard EIM":"standard","Stage-S-EIM":"stage"}})
    merged = d.merge(archive, on=["method","seed","n"], suffixes=("_new","_archive"))
    assert len(merged) == 160
    diffs = {}
    for key,new,old in (("heldout_lebesgue","lambda_test_new","lambda_test_archive"),
                        ("grid_lebesgue","lambda_grid","lambda_train"),("heldout_rel_L2","test_rel_l2","relative_l2")):
        diffs[key] = float((merged[new]/merged[old]-1).abs().max())
        assert diffs[key] < 1e-8
    assert np.array_equal(merged["exchanges"], merged["swaps_cum"])
    assert d.grid_cardinal_defect.max() < 1e-9
    stage, limited = d[d.method=="stage"], d[d.method=="limited"]
    assert (limited.lambda_grid <= limited.n+1e-10).all()
    assert (limited.lambda_test <= limited.n+1e-10).all()
    assert (stage.lambda_grid <= 1.05*stage.n+1e-10).all()
    assert (d.loc[d.method!="limited","repro_max_abs"] < 1e-9).all()
    all_equal = True
    for seed in range(1,11):
        x = sobol_points(1024,seed+5000)
        start = f"rational_fresh_seed{seed:02}_"
        trace = {}
        for m in ("standard","stage","limited"):
            fname = out / (start+m+".npz")
            with np.load(fname,allow_pickle=False) as z:
                assert z["poles"].shape == (50,2)
                for k,rr in enumerate(z["rows_history"]):
                    assert len(set(rr[:k+1])) == k+1 and np.all(rr[:k+1]>=0)
                    assert np.all(rr[k+1:]==-1)
                actual = rational_values(x, z["poles"])/z["scales"]
                assert np.max(np.abs(actual-z["selected_grid"])) < 3e-15
                assert np.max(np.abs(np.abs(actual).max(axis=0)-1)) < 3e-15
                trace[m] = (z["poles"],z["rows_history"])
        all_equal &= all(np.array_equal(a,b) for a,b in zip(trace["standard"],trace["limited"]))
    end = d[d.n == 50].groupby("method").median(numeric_only=True)
    clipped = limited.groupby("n").clipped_test_step.sum()
    med_cols = ["lambda_grid","lambda_test","test_rel_l2","repro_max_abs","swaps_cum",
                "candidate_count_cum","score_entries_cum","candidate_projection_complex_macs_cum",
                "exchange_scan_entries_cum","exchange_update_entries_cum","chord_scan_entries_cum"]
    result = dict(rows=1500, trajectories=30, ranks_per_trajectory=50, archive_matching_rows=len(merged),
                  archive=str(src.relative_to(ROOT)), archive_sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                  raw_sha256=hashlib.sha256((out/"rational_metrics.csv").read_bytes()).hexdigest(),
                  archive_max_relative_metric_differences=diffs, archive_swaps_all_match=True,
                  selected_grid_recomputation_checked="all 30 paths, 50 raw columns, all 1024 grid points",
                  max_node_cardinal_defect=float(d.grid_cardinal_defect.max()),
                  total_grid_limiter_activations=int(limited.clipped_grid_step.sum()),
                  total_test_limiter_activations_by_nonzero_rank={str(k):int(v) for k,v in clipped[clipped>0].items()},
                  limited_and_standard_identical_grid_poles_and_points=bool(all_equal),
                  median_rank50=end[med_cols].T.to_dict(), verified=True)
    (out/"rational_audit.json").write_text(json.dumps(result,indent=2),encoding="utf8")
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=DEFAULT)
    p.add_argument("--cases", nargs="+", choices=("rational_fresh","rational_fixed"), default=["rational_fresh"])
    p.add_argument("--methods", nargs="+", choices=("standard","stage","limited"), default=["standard","stage","limited"])
    p.add_argument("--seeds", nargs="+", type=int, default=list(range(1,11)))
    p.add_argument("--rank", type=int, default=50); p.add_argument("--train", type=int, default=1024)
    p.add_argument("--test", type=int, default=32768); p.add_argument("--chunk", type=int, default=2048)
    p.add_argument("--fixed-pool", type=int, default=512); p.add_argument("--tau", type=float, default=1.05)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--audit-only", action="store_true",help="verify completed default run against historical baseline archive")
    args = p.parse_args()
    out = args.out; out.mkdir(exist_ok=True, parents=True)
    if args.audit_only:
        return audit_original(out)
    jobs = [(case,m,s,args.rank,args.train,args.test,args.fixed_pool,args.tau,out,args.chunk)
            for case in args.cases for s in args.seeds for m in args.methods]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        records = [row for result in ex.map(task,jobs) for row in result]
    assert len(records) == len(jobs)*args.rank
    dumpcsv(out/"rational_metrics.csv", records)
    cfg = vars(args).copy(); cfg["out"] = str(out.resolve())
    cfg["pool_policy"] = "fresh: max(32, 2*n); fixed option: no raw-atom exclusion"
    cfg["archived_source"] = "scripts/run_stabilized_eim_core_experiments.py"
    cfg["offline_seconds_excludes"] = "generating shared Sobol design, test analysis, scalar diagnostic summaries, files"
    cfg["timing_note"] = "one BLAS thread per worker; workers concurrent; not a controlled isolated speed benchmark"
    (out/"protocol.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()
