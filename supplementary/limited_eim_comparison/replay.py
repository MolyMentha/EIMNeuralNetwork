"""Independent replay: use only pole parameters, scales and observation indices.

Does not import the comparison solvers or use their saved basis / limiter arrays.
"""
import os
for env in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[env] = "1"

import csv
from pathlib import Path
import argparse
import numpy as np
from scipy.linalg import qr, solve_triangular
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "limited_eim_comparison"


def points(power, seed):
    return 2*qmc.Sobol(2, scramble=True, seed=seed).random_base2(power)-1


def atoms(P, poles, scales):
    x, y = P.T
    return ((1-x**2)*(1-y**2))[:, None] / (
        (poles[:, 0]-x[:, None])*(poles[:, 1]-y[:, None])*scales)


def target(P):
    x, y = P.T
    return np.sin(np.pi*x)*np.sin(np.pi*y)*(1+.2*np.cos(2*np.pi*x)*np.cos(2*np.pi*y))


def lebesgue(H):
    return np.abs(H).sum(axis=1)


def replay(folder, case, max_n, seed):
    X = np.vstack((points(10, 5000+seed), points(15, 9000+seed)))
    T = 1024
    y = target(X)
    with np.load(folder / f"rational_fresh_seed{seed:02d}_{case}.npz") as f:
        poles, scales, history = (f[k].copy() for k in ("poles", "scales", "rows_history"))
    end = min(max_n, len(poles))
    checkpoints = {1, 2, 5, 10, 15, 20, 25, 30, 40, end}
    A = atoms(X, poles[:end], scales[:end])
    H = np.empty((len(X), 0), dtype=complex)
    I = np.empty(0, dtype=int)
    out = []
    for k in range(1, end+1):
        J = history[k-1,:k].astype(int)
        assert np.all((0 <= J) & (J < T)) and len(np.unique(J)) == k
        if case == "limited":
            assert np.array_equal(J[:-1], I), "a no-exchange update changed old nodes"
            res = A[:,k-1] - H @ A[I,k-1]
            row = H[J[-1]].copy()
            q = res / res[J[-1]]
            provisional = np.column_stack((H-np.outer(q,row), q))
            new_mass, old_mass = lebesgue(provisional), lebesgue(H)
            weight = np.ones(len(X))
            over = new_mass > k
            weight[over] = (k-old_mass[over])/(new_mass[over]-old_mass[over])
            assert np.min(weight)>-2.e-10 and np.max(weight)<1+2.e-10
            # Convex combination rather than the solver's update via the limited pivot.
            mixed = weight[:,None]*provisional
            mixed[:,:-1] += (1-weight)[:,None]*H
            H = mixed
            I = J.copy()
            assert lebesgue(H).max() <= k+2e-10
        if k not in checkpoints:
            continue
        if case != "limited":
            # Direct QR solve in the raw pole coordinates, independent of the EIM recursion.
            Q, R = qr(A[J,:k].T, mode="economic")
            H = solve_triangular(R, Q.conj().T @ A[:,:k].T).T
        card_error = float(np.max(np.abs(H[J]-np.eye(k))))
        assert card_error < 2e-8, (case, k, card_error)
        data = A[J,:k]
        defect = np.abs(H[T:] @ data-A[T:,:k])
        err = float(np.linalg.norm(H[T:]@y[J]-y[T:])/np.linalg.norm(y[T:]))
        out.append(dict(method=case,seed=seed,n=k,lambda_train=float(lebesgue(H[:T]).max()),
                        lambda_test=float(lebesgue(H[T:]).max()),relative_l2=err,
                        new_atom_defect_test=float(defect[:,-1].max()),
                        all_atom_defect_test=float(defect.max()),cardinality_error=card_error))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,default=OUT)
    p.add_argument("--n",type=int,default=50)
    p.add_argument("--seeds",nargs="+",type=int,default=[1,4])
    args = p.parse_args()
    rows = sum((replay(args.out/"rational", m, args.n, seed)
                for seed in args.seeds for m in ("standard","stage","limited")), [])
    from math import isclose
    for seed in args.seeds:
        for case in ("standard","stage","limited"):
            original = args.out / "rational" / f"rational_fresh_seed{seed:02d}_{case}.csv"
            with original.open(encoding="utf-8") as f:
                baseline = {int(z["n"]):z for z in csv.DictReader(f)}
            for row in (r for r in rows if r["seed"]==seed and r["method"]==case):
                r = baseline[row["n"]]
                for a, b in (("lambda_train","lambda_grid"),("lambda_test","lambda_test"),
                             ("relative_l2","test_rel_l2"),("new_atom_defect_test","repro_new_abs"),
                             ("all_atom_defect_test","repro_max_abs")):
                    assert isclose(row[a],float(r[b]),rel_tol=2e-8,abs_tol=2e-10), (seed,case,row["n"],a,row[a],r[b])
    output = args.out / "independent_replay.csv"
    with output.open("w",encoding="utf-8",newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0]); w.writeheader(); w.writerows(rows)
    print(output, len(rows), "rank/method cross-checks")


if __name__ == "__main__":
    main()
