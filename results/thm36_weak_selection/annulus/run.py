"""Frozen-stage conditional weak-selection diagnostic for the two-annulus dictionary."""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path

for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[name] = "1"
sys.dont_write_bytecode = True

import numpy as np
from scipy.optimize import minimize
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
from run_stabilized_eim_core_experiments import (  # noqa: E402
    rational_values, select_randomized_eim, sobol_points,
)
from stabilized_eim_exchange import cardinal_matrix, stabilize_points  # noqa: E402

THETA = (.8, .9)
BUDGETS = (1, 4, 8, 16, 32, 64, 128)
RANKS = (0, 8, 16, 32, 49)
SEEDS = (1, 2, 3, 4, 5)
N_REPLICATES = 256
Q_SAMPLE = 8192
REF_POWERS = (13, 14)
REF_STARTS = 8
SPATIAL_POINTS = 1024
PROBES = 4096
TAU = 1.05
CHUNK = 256
SEED_BASE = 3_624_557


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, rows):
    open_file = gzip.open if path.suffix == ".gz" else open
    with open_file(path, "wt", encoding="utf-8", newline="") as file:
        out = csv.DictWriter(file, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def pole_array(t):
    return (1.35 + .50 * t[..., ::2]) * np.exp(2j * np.pi * t[..., 1::2])


def sample_score(X, states, t):
    """Score all frozen interpolants with the exact same archive normalization."""
    scores = np.empty((t.shape[0], len(states)))
    for low in range(0, len(t), CHUNK):
        b = rational_values(X, pole_array(t[low:low + CHUNK]))
        scale = np.max(np.abs(b), axis=0)
        if (scale < 1e-14).any():
            raise ValueError("unexpected normalized-dictionary floor")
        for j, s in enumerate(states):
            residual = b if not len(s["rows"]) else b - s["H"] @ b[s["rows"]]
            scores[low:low + CHUNK, j] = np.max(np.abs(residual), axis=0) / scale
    return scores


def objective(X, state, t):
    """Score and piecewise gradient for a multistart local lower-reference search."""
    complex_exp = np.exp(2j * np.pi * t[1::2])
    pole = pole_array(t)
    val = rational_values(X, pole[None, :])[:, 0]
    numer_abs = np.abs(val)
    scale_at = int(numer_abs.argmax())
    scale = numer_abs[scale_at]
    xa = 1 / (pole - X)
    dz = np.column_stack((.5 * complex_exp, 2j * np.pi * pole)).ravel()
    grad = -val[:, None] * np.repeat(xa, 2, axis=1) * dz
    rows = state["rows"]
    if len(rows):
        diff = val - state["H"] @ val[rows]
        deriv = grad - state["H"] @ grad[rows]
    else:
        diff, deriv = val, grad
    at = int(np.abs(diff).argmax())
    abs_diff = abs(diff[at])
    score = abs_diff / scale
    ds = np.real(np.conj(val[scale_at]) / scale * grad[scale_at])
    dr = np.real(np.conj(diff[at]) / abs_diff * deriv[at]) if abs_diff else np.zeros(4)
    return score, (dr - score * ds) / scale


def optimize_sigma(X, state, params, scores):
    sort = np.argsort(-scores)
    best, best_t = float(scores[sort[0]]), params[sort[0]].copy()
    starts = []
    for idx in sort:
        t = params[idx]
        if all(
            np.max(np.minimum(np.abs(t - p), 1 - np.abs(t - p))
                   * [0, 1, 0, 1] + np.abs(t - p) * [1, 0, 1, 0]) >= .06
            for p in starts
        ):
            starts.append(t)
            if len(starts) == REF_STARTS:
                break
    def f(t):
        y, dy = objective(X, state, t)
        return -y, -dy
    evaluations = 0
    for t in starts:
        ans = minimize(
            f, t, jac=True, bounds=((0., 1.), (None, None), (0., 1.), (None, None)),
            method="L-BFGS-B", options={"maxiter": 180, "maxls": 30, "ftol": 1e-13},
        )
        evaluations += ans.nfev
        score, _ = objective(X, state, ans.x)
        if score > best:
            best, best_t = score, ans.x.copy()
    best_t[1::2] %= 1
    return best, best_t, len(starts), evaluations


def score_comparison(X, probes, poles, scales, state, t):
    b = rational_values(X, pole_array(t[None, :]))[:, 0]
    bb = rational_values(probes, pole_array(t[None, :]))[:, 0]
    norm_scale = np.max(np.abs(b))
    rows = state["rows"]
    if len(rows):
        A = rational_values(X, poles[:len(rows)]) / scales[None, :len(rows)]
        B = rational_values(probes, poles[:len(rows)]) / scales[None, :len(rows)]
        coeffs = np.linalg.solve(A[rows], b[rows])
        b = b - A @ coeffs
        bb = bb - B @ coeffs
    return np.max(np.abs(b)) / norm_scale, np.max(np.abs(bb)) / norm_scale


def interval(k, n):
    """Pointwise two-sided 95% Wilson interval, conditional on a frozen state."""
    z = 1.959963984540054
    p = k / n
    half = z * math.sqrt(p * (1-p)/n + z*z/(4*n*n))
    center = p + z*z/(2*n)
    den = 1 + z*z/n
    return max(0, (center-half)/den), min(1, (center+half)/den)


def run(quick):
    out = HERE / ("pilot" if quick else "data")
    out.mkdir(parents=True, exist_ok=True)
    seeds = SEEDS[:1] if quick else SEEDS
    ranks = (0, 16) if quick else RANKS
    reps = 16 if quick else N_REPLICATES
    q_size = 256 if quick else Q_SAMPLE
    powers = (9, 10) if quick else REF_POWERS
    protocol = dict(
        label="continuous two-annulus parameters; discrete spatial score; lower numerical reference for max",
        seeds=seeds, ranks_before_enrichment=ranks, theta=THETA, budgets=BUDGETS,
        repeats_per_state_per_budget=reps, exact_pairing=True, nested_budgets=True,
        spatial_candidate_points=SPATIAL_POINTS, independent_spatial_points=PROBES,
        reference_parameter_scramble_sizes=[2**i for i in powers], refinement_starts=REF_STARTS,
        independent_mass_diagnostic_samples=q_size,
        dictionary="product Cauchy with (1-x^2)(1-y^2); normalized on training points before selection",
        law="iid radial U[1.35,1.85] and angle U[0,2*pi) per coordinate (two poles)",
        frozen_space="archive ordinary randomized EIM prefixes; Post-S-EIM applied to identical columns",
        tau=TAU, parameter_search_status="not certified", sampling_seed_base=SEED_BASE,
        train_sobol_seed="5000 + archive seed", independent_spatial_seed="9000 + archive seed",
        reference_id="Sobol starts keyed by SeedSequence(SEED_BASE, seed); optimized before measuring success",
        information_stops="reference and held-out samples independent and no failed seed/width filtered",
        source_sha256=digest(Path(__file__)),
        archive_code_sha256=digest(ROOT / "scripts" / "run_stabilized_eim_core_experiments.py"),
        exchange_code_sha256=digest(ROOT / "scripts" / "stabilized_eim_exchange.py"),
    )
    (out / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    raw, state_rows, conditional, pair_rows = [], [], [], []
    states_saved = {}
    max_direct_rel = 0.
    min_ref_fine = 0.
    max_reference_beaten_by_MC = 1.
    for seed in seeds:
        X = sobol_points(SPATIAL_POINTS, seed + 5000)
        Z = sobol_points(PROBES, seed + 9000)
        orig = select_randomized_eim(X, Z[:1], 50, seed, stage_tau=None)
        states = []
        for rank in ranks:
            rows = orig["row_history"][rank-1] if rank else np.empty(0, dtype=int)
            A = orig["A_train"][:, :rank]
            guarded = stabilize_points(A, rows, TAU) if rank else None
            for method, ids in (("ordinary", rows), ("stabilized", guarded.rows if rank else rows)):
                H = cardinal_matrix(A, ids) if rank else A
                sums = np.abs(H).sum(axis=1)
                gamma = 1 + np.max(np.delete(sums, ids))
                lmb = np.max(sums) if rank else 0.
                err = np.max(np.abs(H[ids] - np.eye(rank))) if rank else 0.
                state = dict(rank=rank, method=method, rows=ids, H=H, gamma=gamma, lambda_Xi=lmb,
                             swaps=len(guarded.exchanges) if method == "stabilized" and rank else 0,
                             max_entry=float(np.max(np.abs(H))) if rank else 0,
                             cardinal_defect=float(err))
                if method == "stabilized":
                    assert state["max_entry"] <= TAU * (1 + 5e-10)
                    assert lmb <= TAU * rank * (1 + 5e-10)
                states.append(state)
        rng_seeds = np.random.SeedSequence((SEED_BASE, seed)).spawn(4)
        ts = [qmc.Sobol(4, scramble=True, seed=np.random.default_rng(rng)).random_base2(power)
              for rng, power in zip(rng_seeds, powers)]
        p_ref = np.concatenate(ts)
        val = sample_score(X, states, p_ref)
        score_q = sample_score(X, states, np.random.default_rng(rng_seeds[2]).random((q_size, 4)))
        candidates = np.random.default_rng(rng_seeds[3]).random((reps * BUDGETS[-1], 4))
        scores_mc = sample_score(X, states, candidates).reshape(reps, BUDGETS[-1], len(states))
        maxima_mc = np.maximum.accumulate(scores_mc, axis=1)
        for j, s in enumerate(states):
            k, method = s["rank"], s["method"]
            sigma_1 = float(val[:len(ts[0]), j].max())
            sigma_2 = float(val[len(ts[0]):, j].max())
            if k:
                sigma, best, n_start, n_eval = optimize_sigma(X, s, p_ref, val[:, j])
            else:
                sigma, best, n_start, n_eval = 1., p_ref[0], 0, 0
            assert sigma >= max(sigma_1, sigma_2) - 1e-14
            s["sigma"] = sigma
            direct, probe_score = score_comparison(X, Z, orig["poles"], orig["scales"], s, best)
            direct_rel = abs(float(direct) - sigma) / sigma
            max_direct_rel = max(max_direct_rel, direct_rel)
            assert direct_rel < 1e-7
            min_ref_fine = max(min_ref_fine, max(0, 1 - max(sigma_1, sigma_2)/sigma))
            mc_max_relative = float(maxima_mc[:, -1, j].max()) / sigma
            max_reference_beaten_by_MC = max(max_reference_beaten_by_MC, mc_max_relative)
            states_saved[f"{seed}/{k}/{method}"] = dict(
                nodes=s["rows"].tolist(), best_theta_radius_01=best.tolist(),
                frozen_poles=[[float(p.real), float(p.imag)]
                              for p in orig["poles"][:k].ravel()],
                scales=orig["scales"][:k].tolist(),
            )
            s_stats = dict(
                seed=seed, rank=k, method=method, sigma_ref=sigma,
                sigma_sobol_a=sigma_1, sigma_sobol_b=sigma_2,
                realized_n_starts=n_start, optimization_evaluations=n_eval,
                probe_to_Xi_at_ref_winner=max(float(probe_score), sigma)/sigma,
                best_MC_relative_to_ref=mc_max_relative,
                best_mass_draw_relative_to_ref=float(score_q[:, j].max()) / sigma,
                archive_batch_next=int(orig["candidate_counts"][k]),
                **{key: s[key] for key in ("gamma", "lambda_Xi", "swaps", "max_entry", "cardinal_defect")},
            )
            for theta in THETA:
                q_count = int((score_q[:, j] >= theta*sigma).sum()) if k else q_size
                q_hat = q_count / q_size
                q_l, q_u = interval(q_count, q_size)
                for N in BUDGETS:
                    ratios = maxima_mc[:, N-1, j] / sigma
                    flags = ratios >= theta if k else np.ones(reps, dtype=bool)
                    h_count = int(flags.sum())
                    ci_l, ci_u = interval(h_count, reps)
                    conditional.append(dict(seed=seed, rank=k, method=method, theta=theta, N=N,
                        batch_hits=h_count, batch_repeats=reps, hit_rate=h_count/reps,
                        ci95_lower=ci_l, ci95_upper=ci_u, good_mass_draws=q_size,
                        good_mass_hits=q_count, good_mass_hat=q_hat,
                        good_mass_ci95_lower=q_l, good_mass_ci95_upper=q_u,
                        predicted_hit_from_independent_mass=1-(1-q_hat)**N,
                        median_ratio=float(np.median(ratios)),
                        q05_ratio=float(np.quantile(ratios, .05))))
            for N in BUDGETS:
                for rid, ratio in enumerate(maxima_mc[:, N-1, j] / sigma):
                    raw.append(dict(seed=seed, rank=k, method=method, N=N, replicate=rid,
                                    residual_best=float(ratio*sigma), sigma_ref=sigma, ratio=float(ratio),
                                    hit_theta_080=int(ratio>=.8), hit_theta_090=int(ratio>=.9)))
            state_rows.append(s_stats)
        for pair in range(0, len(states), 2):
            ref0, ref1 = states[pair]["sigma"], states[pair+1]["sigma"]
            k = states[pair]["rank"]
            for N in BUDGETS:
                a = maxima_mc[:, N-1, pair] / ref0
                b = maxima_mc[:, N-1, pair+1] / ref1
                for theta in THETA:
                    wins = int(((a < theta) & (b >= theta)).sum())
                    losses = int(((a >= theta) & (b < theta)).sum())
                    pair_rows.append(dict(seed=seed, rank=k, theta=theta, N=N,
                        n_pair_trials=reps, only_stabilized_hit=wins, only_ordinary_hit=losses,
                        paired_delta=(wins-losses)/reps))
        print(f"seed={seed}: rank prefixes complete, max direct relative delta={max_direct_rel:.2g}",
              flush=True)
    reverse = {(r["seed"], r["rank"], r["method"], r["theta"], r["N"]): r for r in conditional}
    assert len(reverse) == len(conditional)
    assert len(state_rows) == len(seeds)*len(ranks)*2
    assert len(raw) == len(state_rows)*len(BUDGETS)*reps
    assert len(conditional) == len(state_rows)*len(BUDGETS)*len(THETA)
    assert len(pair_rows) == len(conditional)//2
    for seed in seeds:
        for k in ranks:
            for method in ("ordinary", "stabilized"):
                for theta in THETA:
                    counts = [reverse[seed, k, method, theta, N]["batch_hits"] for N in BUDGETS]
                    assert counts == sorted(counts)
                    if not k:
                        assert all(v == reps for v in counts)
    grouped, pairs_grouped = defaultdict(list), defaultdict(list)
    for row in conditional:
        grouped[row["rank"], row["theta"], row["N"], row["method"]].append(row)
    for row in pair_rows:
        pairs_grouped[row["rank"], row["theta"], row["N"]].append(row)
    summary = []
    for (rank, theta, N, method), rows in sorted(grouped.items()):
        pick = lambda key: [r[key] for r in rows]
        pairs = pairs_grouped[rank, theta, N]
        summary.append(dict(rank=rank, theta=theta, N=N, method=method, states=len(rows),
            median_hit=float(np.median(pick("hit_rate"))),
            min_state_hit=min(pick("hit_rate")), max_state_hit=max(pick("hit_rate")),
            median_good_mass=float(np.median(pick("good_mass_hat"))),
            median_ratio=float(np.median(pick("median_ratio"))),
            median_paired_stabilized_minus_ordinary=float(np.median([p["paired_delta"] for p in pairs])),
            n_states_stabilization_better=sum(p["paired_delta"] > 0 for p in pairs),
            n_states_stabilization_worse=sum(p["paired_delta"] < 0 for p in pairs)))
    write_csv(out / "states.csv", state_rows)
    write_csv(out / "batch_trials.csv.gz", raw)
    write_csv(out / "conditional_results.csv", conditional)
    write_csv(out / "paired_counts.csv", pair_rows)
    write_csv(out / "summary.csv", summary)
    (out / "frozen_states.json").write_text(json.dumps(states_saved, separators=(",", ":")) + "\n", encoding="utf-8")
    (out / "audit.json").write_text(json.dumps(dict(
        run_complete=True, state_rows=len(state_rows), batch_rows=len(raw), conditional_rows=len(conditional),
        pair_rows=len(pair_rows), exact_seed_and_rank_coverage=True, nested_count_monotonicity=True,
        zero_rank_all_successes=True, tau_check_stabilized=True,
        max_recomputation_relative_error=max_direct_rel,
        max_relative_improvement_over_both_sobol_maxima=min_ref_fine,
        max_MC_to_reference_ratio=max_reference_beaten_by_MC,
        max_cardinal_interpolation_defect=max(r["cardinal_defect"] for r in state_rows),
        artifacts={file: digest(out / file) for file in (
            "states.csv", "batch_trials.csv.gz", "conditional_results.csv", "paired_counts.csv",
            "summary.csv", "protocol.json", "frozen_states.json",
        )},
    ), indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--quick", action="store_true")
    run(p.parse_args().quick)
