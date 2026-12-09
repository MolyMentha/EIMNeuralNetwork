"""Finite-support, finite-physical-grid randomized weak selection paths."""
import os
for tag in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[tag] = '1'
import argparse
import csv
import gzip
import hashlib
import json
from math import ceil, log, log1p, sqrt
from pathlib import Path
import sys

import numpy as np
from scipy.linalg.blas import zgeru
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / 'scripts'))
from stabilized_eim_exchange import cardinal_matrix, stabilize_points

METHODS = ('standard', 'stage')


def design(p):
    x = qmc.Sobol(2, scramble=True, seed=p['spatial_scramble']).random_base2(
        int(np.log2(p['grid_size']))) * 2 - 1
    assert len(x) == p['grid_size']
    genera = np.random.default_rng(p['dictionary_rng'])
    count = p['dictionary_size']
    theta = genera.uniform(0, 2 * np.pi, size=(count, 2))
    radius = genera.uniform(*p['radius_minmax'], size=(count, 2))
    poles = radius * np.exp(1j * theta)
    a, b = x.T[:, :, None]
    A = ((1-a*a)*(1-b*b))/((poles[:, 0]-a)*(poles[:, 1]-b))
    A /= np.max(np.abs(A), axis=0)
    return x, poles, np.asarray(A, order='F')


def batches(p, N, rep):
    rng = np.random.default_rng(np.random.SeedSequence(
        [p['selection_seed_root'], N, rep]))
    return rng.integers(0, p['dictionary_size'], (p['maximum_rank'], N),
                        dtype=np.int32)


def metrics(H, rows):
    card = np.abs(H)
    sums = np.sum(card, axis=1)
    outside = np.ones(len(H), dtype=bool)
    outside[rows] = False
    return float(np.max(card)), float(np.max(sums)), float(1+np.max(sums[outside]))


def replay(A, draws, method, n_steps, p, direct=False):
    rows = np.full((n_steps, n_steps), -1, dtype=np.int16)
    ids = np.full(n_steps, -1, dtype=np.int16)
    record = []
    R = A.copy(order='F')
    pre_metrics = (0., 0., 1.)
    for k in range(n_steps):
        if direct and k:
            selected = A[:, ids[:k]]
            ys = rows[k-1, :k]
            R = A - selected @ np.linalg.solve(selected[ys], A[ys])
        r = np.max(np.abs(R), axis=0) if k else np.ones(len(A.T))
        optimum = float(r.max())
        j = int(draws[k, np.argmax(r[draws[k]])])
        w = float(r[j])
        selected_step = R[:, j].copy()
        # Exact grid interpolation forces residuals at the previous rows to zero.
        if k:
            selected_step[rows[k-1, :k]] = 0
        if not w > p['pivot_floor']:
            raise RuntimeError(f'Unanticipated nonterminal pivot failure: {method} at {k+1}; '
                               f'max ref={optimum:.5e} and max sampled={w:.5e}')
        ix = int(np.argmax(np.abs(selected_step)))
        ids[k] = j
        if k:
            rows[k, :k] = rows[k-1, :k]
        rows[k, k] = ix
        nodes = rows[k, :k+1]
        span = A[:, ids[:k+1]]
        swaps = 0
        if method == 'stage':
            ret = stabilize_points(span, nodes, p['threshold_tau'])
            swaps = len(ret.exchanges)
            nodes[:] = ret.rows
            post_metrics = metrics(ret.cardinal, nodes)
            if post_metrics[0] > p['threshold_tau']*(1+1e-10):
                raise AssertionError('Stage swap test not satisfied.')
        else:
            H = cardinal_matrix(span, nodes)
            post_metrics = metrics(H, nodes)
        if direct:
            pass
        elif swaps:
            R = np.array(A-ret.cardinal@A[nodes, :], order='F')
        else:
            R = zgeru(-1., selected_step / selected_step[ix], R[ix].copy(),
                      a=R, overwrite_a=1)
        if not direct:
            R[nodes] = 0.
        hits = tuple(int(np.count_nonzero(r >= th*optimum)) for th in p['theta'])
        record.append((optimum, w, *pre_metrics, swaps, *hits))
        pre_metrics = post_metrics
    return np.array(record), ids, rows


def wilson(count, n):
    z = 1.95996398454
    v = count/n
    d = 1+z*z/n
    mid = (v+z*z/(2*n))/d
    half = z*sqrt(v*(1-v)/n+z*z/(4*n*n))/d
    return max(0., mid-half), min(1., mid+half)


def write_rows(path, columns, rows):
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'wt', newline='', encoding='utf-8') as f:
        out = csv.DictWriter(f, fieldnames=columns)
        out.writeheader()
        out.writerows(rows)


def analyse(res, p, out):
    n_rep = p['repetitions_per_budget']
    n_steps = p['maximum_rank']
    N_all = p['candidate_budgets']
    D = p['dictionary_size']
    step_rows, path_rows, match_rows = [], [], []
    for bi, N in enumerate(N_all):
        ratio_pair = res[bi, :, :, :, 1]/res[bi, :, :, :, 0]
        for ti, th in enumerate(p['theta']):
            success_pair = ratio_pair >= th
            for end in p['report_prefix_ranks']:
                a, b = success_pair[:, :, :end].all(axis=2)
                match_rows.append(dict(budget=N, theta=th, rank=end, pairs=n_rep,
                                       both_pass=int(np.sum(a&b)), only_standard=int(np.sum(a&~b)),
                                       only_stage=int(np.sum(b&~a)), neither=int(np.sum(~a&~b))))
            for mi, method in enumerate(METHODS):
                ratio, hit = ratio_pair[mi], success_pair[mi]
                ref_good = res[bi, mi, :, :, 6+ti]
                conditional_miss = (1-ref_good/D)**N
                for ki in range(n_steps):
                    count = int(np.count_nonzero(hit[:, ki]))
                    low, high = wilson(count, n_rep)
                    step_rows.append(dict(method=method, budget=N, theta=th, step=ki+1,
                                          success=count, repetitions=n_rep, hit_rate=count/n_rep,
                                          ci95_lower=low, ci95_upper=high,
                                          ratio_median=float(np.median(ratio[:, ki])),
                                          median_good_mass=float(np.median(ref_good[:, ki]/D)),
                                          mean_predicted_miss=float(np.mean(conditional_miss[:, ki])),
                                          median_previous_lambda=float(np.median(res[bi, mi, :, ki, 3])),
                                          total_post_step_swaps=int(res[bi, mi, :, ki, 5].sum())))
                for end in p['report_prefix_ranks']:
                    k = int(np.sum(hit[:, :end].all(axis=1)))
                    low, high = wilson(k, n_rep)
                    path_rows.append(dict(method=method, budget=N, theta=th, rank=end,
                                          success=k, repetitions=n_rep, hit_rate=k/n_rep,
                                          ci95_lower=low, ci95_upper=high,
                                          median_worst_ratio=float(np.median(ratio[:, :end].min(axis=1))),
                                          generic_union_failure=min(1., end*(1-1/D)**N)))
    write_rows(out/'step_summary.csv', step_rows[0].keys(), step_rows)
    write_rows(out/'path_summary.csv', path_rows[0].keys(), path_rows)
    write_rows(out/'paired_path_counts.csv', match_rows[0].keys(), match_rows)
    raw_names = ('sigma', 'winner_score', 'previous_cardinal_max', 'previous_lambda',
                 'previous_gamma', 'swaps', *(f'good_count_theta_{th:g}' for th in p['theta']))
    write_rows(out/'raw.csv.gz', ['budget', 'method', 'rep', 'step', *raw_names],
               (dict(zip(['budget', 'method', 'rep', 'step', *raw_names],
                         [N, m, j, k+1, *res[bi, mi, j, k]]))
                for bi, N in enumerate(N_all) for mi, m in enumerate(METHODS)
                for j in range(n_rep) for k in range(n_steps)))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=HERE)
    o = parser.parse_args().out
    o.mkdir(parents=True, exist_ok=True)
    p = json.loads((HERE/'protocol.json').read_text())
    x, poles, A = design(p)
    budgets = p['candidate_budgets']
    repl, n_steps = p['repetitions_per_budget'], p['maximum_rank']
    shp = (len(budgets), len(METHODS), repl, n_steps)
    m = np.zeros(shp+(6+len(p['theta']),))
    ids = np.full(shp, -1, dtype=np.int16)
    rows = np.full(shp+(n_steps,), -1, dtype=np.int16)
    for bi, N in enumerate(budgets):
        for j in range(repl):
            b = batches(p, N, j)
            for mi, name in enumerate(METHODS):
                m[bi, mi, j], ids[bi, mi, j], rows[bi, mi, j] = replay(A, b, name, n_steps, p)
        print(f'Completed {2*repl} end-to-end paths for N={N}', flush=True)
    np.savez_compressed(o/'run_states.npz', nodes=x, poles=poles, metrics=m,
                        selected=ids, rows=rows, budgets=np.array(budgets))
    analyse(m, p, o)
    print('Finite support worst-case sufficient budget for all steps at .95:',
          ceil(log(.05/n_steps)/log1p(-1/p['dictionary_size'])))


if __name__ == '__main__':
    main()
