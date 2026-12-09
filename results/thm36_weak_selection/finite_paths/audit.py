"""Read-only recomputation of paths using a dense residual projector at each step."""
import csv
import hashlib
import json
from pathlib import Path
import sys

from run import batches, design, np, replay, wilson
import scipy

HERE = Path(__file__).resolve().parent
CHECK_REPS = (0, 5, 31, 79, 123, 191)


def audit():
    p = json.loads((HERE/'protocol.json').read_text())
    nodes, poles, A = design(p)
    choices = p['candidate_budgets']
    state = np.load(HERE/'run_states.npz', allow_pickle=False)
    assert np.array_equal(nodes, state['nodes'])
    assert np.array_equal(poles, state['poles'])
    assert np.array_equal(choices, state['budgets'])
    M, selected, rows = (state[k] for k in ('metrics', 'selected', 'rows'))
    dims = (len(choices), 2, p['repetitions_per_budget'], p['maximum_rank'])
    assert M.shape == dims + (6+len(p['theta']),)
    assert selected.shape == dims
    assert rows.shape == dims + (p['maximum_rank'],)
    assert np.isfinite(M).all()
    rank = p['maximum_rank']
    R = M.copy()
    ratio = M[..., 1]/M[..., 0]
    assert np.min(M[..., 0]) > p['pivot_floor'] and np.max(ratio) <= 1.
    assert np.all(M[..., 6]>=M[..., 7]) and np.min(M[..., 7])>=1
    hguard = np.max(M[:, 1, :, :, 2])
    assert hguard <= p['threshold_tau']*(1+1e-10)
    assert (M[:, 0, :, :, 5]==0).all()
    for k in range(rank):
        assert (rows[..., k, k+1:]==-1).all()
        assert np.all(np.diff(np.sort(rows[..., k, :k+1], axis=-1),axis=-1)>0)
    for bi, N in enumerate(choices):
        for rep in range(p['repetitions_per_budget']):
            draws = batches(p, N, rep)
            assert (selected[bi, :, rep, 0]==draws[0, 0]).all()
            assert np.all(np.any(draws[None, :, :]==selected[bi, :, rep, :, None], axis=-1))
        for rep in CHECK_REPS:
            assert 0<=rep<p['repetitions_per_budget']
            for mi, method in enumerate(('standard', 'stage')):
                val, jj, rr = replay(A, batches(p,N,rep), method, rank, p, direct=True)
                assert np.array_equal(jj,selected[bi, mi, rep]), (N,rep,method,'atom')
                assert np.array_equal(rr,rows[bi, mi, rep]), (N,rep,method,'node')
                R[bi, mi, rep] = val
    checks = np.asarray(CHECK_REPS)
    relative_max = float(np.max(np.abs(M[:, :, checks, :, :2]-R[:, :, checks, :, :2])
                                /M[:, :, checks, :, :2]))
    assert relative_max < 1e-9
    assert np.array_equal(R[..., 5:],M[...,5:]), 'Numerically ambiguous swap or hit count'
    with (HERE/'path_summary.csv').open(newline='',encoding='utf-8') as f:
        record = list(csv.DictReader(f))
    queries = {}
    for r in record:
        key = (int(r['budget']), r['method'], float(r['theta']), int(r['rank']))
        assert key not in queries
        queries[key] = r
    assert len(record)==len(choices)*2*len(p['theta'])*len(p['report_prefix_ranks'])
    for bi,N in enumerate(choices):
        for mi,m in enumerate(('standard','stage')):
            for th in p['theta']:
                for end in p['report_prefix_ranks']:
                    r=queries[(N,m,th,end)]
                    c=int(np.sum(np.min(ratio[bi,mi,:,:end],axis=1)>=th))
                    assert c==int(r['success'])
                    assert np.allclose(wilson(c,p['repetitions_per_budget']),
                                       [float(r['ci95_lower']),float(r['ci95_upper'])])
    out = dict(status='PASS', paths=int(np.prod(dims[:3])), steps=int(np.prod(dims)),
               dense_replay_paths=len(choices)*2*len(CHECK_REPS),
               dense_replay_steps=len(choices)*2*len(CHECK_REPS)*rank,
               maximum_relative_score_discrepancy=relative_max,
               maximum_pre_search_stage_cardinal=hguard,
               numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
               sha256={f: hashlib.sha256((HERE/f).read_bytes()).hexdigest() for f in
                       ('protocol.json','run.py','audit.py','run_states.npz','raw.csv.gz',
                        'step_summary.csv','path_summary.csv','paired_path_counts.csv')},
               shared_exchange_sha256=hashlib.sha256(
                   (HERE.parents[2]/'scripts'/'stabilized_eim_exchange.py').read_bytes()).hexdigest())
    (HERE/'audit.json').write_text(json.dumps(out, indent=2)+'\n',encoding='utf8')
    print(json.dumps(out, indent=2),flush=True)


if __name__=='__main__':
    audit()
