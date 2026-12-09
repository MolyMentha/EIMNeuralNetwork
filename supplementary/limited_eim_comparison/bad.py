"""Reproduce the archived E0 extremal EIM path and compare two stabilizations.

Run: python supplementary/limited_eim_comparison/bad.py
Training is target-free. The newly specified test norm is not part of E0.
"""
from __future__ import annotations

import csv
import gc
import hashlib
import json
import platform
import sys
from fractions import Fraction
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_stabilized_eim_core_experiments import bad_example_matrix

DEST = ROOT / "results" / "limited_eim_comparison" / "bad"
N = 30
TAU = 1.05
REPEATS = 21
METHODS = ("standard", "stage", "limited")
TEST_SEED = 351984
PER_CLASS = 1024
TIE_RTOL = 16. * np.finfo(float).eps


def first_max(values):
    """Deterministic ordering for an exact tie perturbed by a few binary ulps."""
    largest = values.max()
    return int(np.argmax(values >= largest - abs(largest)*TIE_RTOL))


def build(A, kind):
    """Cardinal update (training grid only); no target, test loops or plotting."""
    m, nmax = A.shape
    H = np.empty((m, 0), dtype=A.dtype)
    nodes, picked = [], []
    hist = []
    order = np.r_[np.arange(1, m - 1), 0, m - 1]
    for k in range(1, nmax + 1):
        begin = perf_counter_ns()
        # All columns are admissible, including previous raw atoms. A clipped
        # interpolant need not reproduce those; barring them would change EIM.
        residuals = A - H @ A[nodes, :]
        atom = first_max(np.max(np.abs(residuals), axis=0))
        r = residuals[:, atom]
        pivot = int(order[first_max(np.abs(r[order]))])
        sigma = r[pivot]
        if abs(sigma) <= 1e-14 or pivot in nodes:
            raise RuntimeError(f"zero/repeated EIM pivot at rank {k}")
        w = r / sigma
        candidate = np.column_stack((H - w[:, None] * H[pivot], w))
        beta_min, clipped, scans, swaps = 1., 0, 0, 0
        if kind == "limited":
            before = np.abs(H).sum(axis=1)
            after = np.abs(candidate).sum(axis=1)
            active = after > k
            clipped = int(active.sum())
            if clipped:
                # The row one-norm is convex along this chord. Its chordal
                # upper estimate hits k, not necessarily the norm itself.
                a = np.ones(m)
                a[active] = (k - before[active]) / (after[active] - before[active])
                a = np.clip(a, 0., 1.)
                beta_min = float(np.min(a))
                v = a*w
                candidate = np.column_stack((H - v[:, None] * H[pivot], v))
        nodes.append(pivot)
        picked.append(atom)
        H = candidate
        if kind == "stage":
            while True:
                scans += 1
                absH = np.abs(H)
                i, j = np.unravel_index(first_max(absH.ravel()), absH.shape)
                if absH[i, j] <= TAU * (1. + 1e-12):
                    break
                # Exact rank-one cardinal change for replacing node j by i.
                v = H[:, j] / H[i, j]
                row = H[i].copy()
                row[j] -= 1.
                H = H - v[:, None] * row
                nodes[j] = int(i)
                swaps += 1
                if swaps > 1000:
                    raise RuntimeError("exchange did not terminate")
        tick = (perf_counter_ns() - begin)/1e9
        # Copies, test evaluation, independent solves, all file I/O and
        # reporting are outside the measured construction intervals.
        hist.append(dict(H=H.copy(), nodes=nodes.copy(), atoms=picked.copy(),
                         pivot=pivot, sigma=float(abs(sigma)), swaps=swaps,
                         scans=scans, clipped=clipped, beta_min=beta_min, dt=tick))
    return hist


def target(x):
    return 1. + 0.5 * np.sin(2. * np.pi * x)


def test_set(m):
    # One sample per sub-stratum, all 32 archived row classes represented
    # with equal weight. Only class midpoints are eligible for EIM.
    rng = np.random.default_rng(TEST_SEED)
    row = np.repeat(np.arange(m), PER_CLASS)
    x = (row + (np.tile(np.arange(PER_CLASS), m) + rng.random(m*PER_CLASS)) / PER_CLASS) / m
    return x, row


def check_exact_limited(A, history):
    """Audit ties, re-selections and clipped cardinal values in exact Q.

    Unlike build(), this constructs the original matrix via its closed form,
    searches all tied atoms/sites with an exact ordering, and blends the full
    old/provisional cardinal rows directly. No floating max or clipping.
    """
    m, n = A.shape
    D = np.array([[Fraction(1 if i == 0 or i == j+1 else -1 if i > j+1 else 0)
                   for j in range(n)] for i in range(m)], dtype=object)
    assert np.array_equal(D.astype(float), A)
    order = [*range(1, n+1), 0, m-1]
    H, nodes = np.empty((m,0), dtype=object), []
    largest = 0.
    for k, s in enumerate(history, 1):
        R = D if not nodes else D - H @ D[nodes, :]
        j = int(np.argmax(np.max(np.abs(R), axis=0)))
        y = max(order, key=lambda i: abs(R[i,j]))
        assert j == s["atoms"][-1] and y == s["pivot"]
        q = R[:,j] / R[y,j]
        old = np.column_stack((H, np.full(m, Fraction(0))))
        provisional = np.column_stack((H-q[:, None]*H[y], q))
        for i in range(m):
            l, u = sum(abs(old[i])), sum(abs(provisional[i]))
            if u > k:
                alpha = (k-l)/(u-l)
                provisional[i] = (1-alpha)*old[i] + alpha*provisional[i]
        H = provisional
        nodes.append(y)
        err = float(np.max(np.abs(H.astype(float) - s["H"])))
        largest = max(largest, err)
        assert err < 5e-14
    return largest


def diagnostics(A, kind, history, cumulative_times):
    m, nmax = A.shape
    x, classes = test_set(m)
    knots = (np.arange(m) + .5)/m
    assert not np.intersect1d(knots, x).size
    yt, y = target(x), target(knots)
    yn = np.linalg.norm(yt)
    swaps = clipped = scans = 0
    rows = []
    max_direct_difference = 0.
    max_chord_identity_error = 0.
    max_signed_perturbation_error = 0.
    oldH = np.empty((m, 0))
    oldnodes = []
    for k, s in enumerate(history, 1):
        H = s["H"]
        nodes, atoms = s["nodes"], s["atoms"]
        hnorm = np.abs(H).sum(axis=1)
        lam = float(hnorm.max())
        residual = A[:, atoms] - H @ A[np.ix_(nodes, atoms)]
        card_error = float(np.max(np.abs(H[nodes] - np.eye(k))))
        # Relations below are independent of manufactured test data.
        # A secant vector of signs attains the exact finite-grid norm.
        extremal_row = np.argmax(hnorm)
        max_signed_perturbation_error = max(max_signed_perturbation_error,
            abs(lam - np.max(np.abs(H @ np.sign(H[extremal_row])))))
        if kind in ("standard", "stage"):
            V = A[:, atoms]
            directH = np.linalg.solve(V[nodes].T, V.T).T
            max_direct_difference = max(max_direct_difference, float(np.max(np.abs(H - directH))))
            assert np.allclose(directH, H, rtol=2e-13, atol=1e-11)
            assert np.max(np.abs(residual)) < 1e-10
        else:
            piv = s["pivot"]
            f = A[:, atoms[-1]]
            r = f - oldH @ f[oldnodes]
            w = r / r[piv]
            rawH = np.column_stack((oldH - w[:, None]*oldH[piv], w))
            u, v = np.abs(oldH).sum(1), np.abs(rawH).sum(1)
            a = np.ones(m)
            mask = v > k
            a[mask] = (k-u[mask])/(v[mask]-u[mask])
            # Raw atom error has a closed form even though it is not zero.
            defect = float(np.max(np.abs(residual[:, -1] - (1.-a)*r)))
            max_chord_identity_error = max(max_chord_identity_error, defect)
            assert defect < 3e-13 and lam <= k + 5e-13
            assert nodes[:-1] == oldnodes
        assert card_error < 5e-13
        if kind == "standard":
            assert lam == 2**k-1 and nodes == list(range(1, k+1))
            assert atoms == list(range(k))
        if kind == "stage":
            assert np.max(np.abs(H)) <= TAU*(1.+2e-12)
        vals = H @ y[nodes]
        error = vals[classes] - yt
        swaps += s["swaps"]
        clipped += s["clipped"]
        scans += s["scans"]
        rows.append(dict(case="bad", method=kind, seed=0, n=k,
            lambda_grid=lam, lambda_test=float(np.max(hnorm[classes])),
            test_rel_l2=float(np.linalg.norm(error)/yn),
            test_linf=float(np.max(np.abs(error))),
            repro_max_abs=float(np.max(np.abs(residual))),
            repro_new_abs=float(np.max(np.abs(residual[:, -1]))),
            dictionary_repro_max_abs=float(np.max(np.abs(A - H @ A[nodes, :]))),
            offline_seconds=float(np.median(cumulative_times[:, k-1])),
            offline_q25_seconds=float(np.quantile(cumulative_times[:, k-1], .25)),
            offline_q75_seconds=float(np.quantile(cumulative_times[:, k-1], .75)),
            score_count_cum=nmax*k, swaps_cum=swaps, limiter_rows_cum=clipped,
            exchange_scans_cum=scans, swaps_step=s["swaps"], limiter_rows_step=s["clipped"],
            beta_min=s["beta_min"], hmax=float(np.max(np.abs(H))),
            cardinality_defect=card_error, selected_raw_atom=atoms[-1],
            selected_pre_exchange_pivot=s["pivot"], distinct_raw_atoms=len(set(atoms)),
            raw_reselections_cum=k-len(set(atoms)),
            max_residual_before=s["sigma"],
            constant_target_rel_l2=float(np.linalg.norm(H @ np.ones(k)-1.)/np.sqrt(m))))
        oldH, oldnodes = H, nodes
    return rows, dict(max_direct_cardinal_difference=max_direct_difference if kind != "limited" else None,
                      max_limiter_residual_identity_defect=max_chord_identity_error if kind == "limited" else None,
                      max_attained_norm_difference=max_signed_perturbation_error)


def save_csv(path, records):
    with path.open("w", encoding="utf-8", newline="") as fp:
        wr = csv.DictWriter(fp, fieldnames=list(records[0]))
        wr.writeheader()
        wr.writerows(records)


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    A = bad_example_matrix(N)
    out, costs, checks = [], [], {}
    with threadpool_limits(limits=1, user_api="blas"):
        blas = threadpool_info()
        runs = {kind: build(A, kind) for kind in METHODS}
        times = {kind: [] for kind in METHODS}
        # Rotate method order and warm all kernels first. Do not select
        # fastest repetition. Repeats time deterministic work, not new seeds.
        was_gc = gc.isenabled()
        gc.disable()
        try:
            for rep in range(REPEATS):
                for slot in range(len(METHODS)):
                    kind = METHODS[(rep+slot) % len(METHODS)]
                    trace = build(A, kind)
                    for a, b in zip(trace, runs[kind], strict=True):
                        assert a["nodes"] == b["nodes"] and a["atoms"] == b["atoms"]
                        assert np.array_equal(a["H"], b["H"])
                    t = np.cumsum([v["dt"] for v in trace])
                    times[kind].append(t)
                    for i, stage in enumerate(trace):
                        costs.append(dict(method=kind, repeat=rep, order_in_repeat=slot,
                            n=i+1, step_seconds=stage["dt"], offline_seconds=float(t[i])))
        finally:
            if was_gc:
                gc.enable()
        for kind in METHODS:
            rows, checks[kind] = diagnostics(A, kind, runs[kind], np.array(times[kind]))
            out.extend(rows)
        checks["limited"]["max_cardinal_difference_vs_independent_exact_rational_path"] = check_exact_limited(A, runs["limited"])
    ref = ROOT / "results" / "stabilized_eim_full" / "e0_bad_example.csv"
    with ref.open(encoding="utf-8-sig", newline="") as fp:
        archived = {int(r["n"]): float(r["lebesgue"]) for r in csv.DictReader(fp)
                    if r["method"] == "Standard EIM"}
    for r in out:
        if r["method"] == "standard" and r["n"] >= 2:
            assert r["lambda_grid"] == archived[r["n"]]
    save_csv(DEST / "curves.csv", out)
    save_csv(DEST / "cost_repeats.csv", costs)
    (DEST / "diagnostics.json").write_text(json.dumps(dict(
        methods=list(METHODS), ranks=[1, N], completed_method_ranks=len(out),
        archive_standard_ranks_verified=sorted(archived), tau=TAU,
        limiter_budget="k", proposal_pivot_tie_order=[*range(1,N+1),0,N+1],
        atom_tie_order="ascending index, all 30 candidates incl. previously selected", floating_tie_threshold_relative=TIE_RTOL,
        exchange_tie_order="row-major absolute cardinal entry", training_classes=A.shape[0],
        training_matrix_sha256=hashlib.sha256(A.tobytes()).hexdigest(),
        heldout_points=A.shape[0]*PER_CLASS, test_seed=TEST_SEED,
        target="u(x)=1+0.5*sin(2*pi*x)", class_extension="32 equal intervals; archived rows piecewise constant",
        test_measure="one independent uniform draw per equal substratum; midpoint training set disjoint",
        timing="21 repeats after warm-up; rotated order; nanosecond wall-clock sum of per-stage search, append, point exchange/limiter; excludes test evaluation, snapshot copies, audits, I/O; no test-time prediction costs",
        threadpool_during_benchmark=blas, numpy=np.__version__, python=platform.python_version(),
        numeric_checks=checks, all_checks_passed=True,
        paths_0based={k:[dict(n=i+1,nodes=s["nodes"],atoms=s["atoms"]) for i,s in enumerate(runs[k])] for k in METHODS}
        ), indent=2), encoding="utf-8")
    for r in out:
        if r["n"] == N:
            print({k:r[k] for k in ("method","n","lambda_grid","test_rel_l2","repro_max_abs","offline_seconds","swaps_cum","limiter_rows_cum","distinct_raw_atoms")})


if __name__ == "__main__":
    main()
