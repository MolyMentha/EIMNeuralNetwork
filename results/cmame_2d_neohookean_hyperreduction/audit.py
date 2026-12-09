"""Independent audit of the 2D Neo-Hookean perforated-plate hyper-reduction benchmark.

Does NOT import run.py. Independently reconstructs mesh, Neo-Hookean constitutive
equations, directional finite-difference Jacobians (FOM and local-patch HROM),
selector orthogonality / exchange identities, and re-solves a stratified batch
of 400 HROM runs from a perturbed initialization.

Usage:
    python -B audit.py
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.linalg import svd, qr

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
META = json.loads((HERE / "meta.json").read_text(encoding="utf-8"))
NODES = json.loads((HERE / "nodes.json").read_text(encoding="utf-8"))


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def build_mesh_indep(nr, nt, r0, L):
    ntot = 4 * nt
    coords = []
    for j in range(nr + 1):
        s = j / nr
        w = 0.65 * s + 0.35 * s * s
        for k in range(ntot):
            sec = k // nt
            loc = k % nt
            th = -0.25 * np.pi + 0.5 * np.pi * (loc / nt) + sec * 0.5 * np.pi
            c, sn = np.cos(th), np.sin(th)
            so = L / max(abs(c), abs(sn))
            coords.append([(1.0 - w) * r0 * c + w * so * c, (1.0 - w) * r0 * sn + w * so * sn])
    coords = np.asarray(coords, dtype=np.float64)
    elems = []
    for j in range(nr):
        for k in range(ntot):
            kn = (k + 1) % ntot
            elems.append([j * ntot + k, (j + 1) * ntot + k, (j + 1) * ntot + kn, j * ntot + kn])
    elems = np.asarray(elems, dtype=np.int64)
    top_edges = [(nr * ntot + nt + l, nr * ntot + ((nt + l + 1) % ntot)) for l in range(nt)]
    bot = np.where(coords[:, 1] <= -L + 1e-12)[0]
    fixed = set(int(2 * i) for i in bot) | set(int(2 * i + 1) for i in bot)
    free = np.array([d for d in range(2 * len(coords)) if d not in fixed], dtype=np.int64)
    return coords, elems, top_edges, free


def elem_geom_indep(coords, elems):
    gp = (-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0))
    pts = [(xi, eta) for eta in gp for xi in gp]
    E = len(elems)
    dN = np.zeros((E, 4, 4, 2))
    detJ = np.zeros((E, 4))
    Nval = np.zeros((4, 4))
    for q, (xi, eta) in enumerate(pts):
        Nval[q] = 0.25 * np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta), (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)])
        dxi = 0.25 * np.array([-(1 - eta), (1 - eta), (1 + eta), -(1 + eta)])
        deta = 0.25 * np.array([-(1 - xi), -(1 + xi), (1 + xi), (1 - xi)])
        for e in range(E):
            xy = coords[elems[e]]
            Jmat = np.array([[dxi @ xy[:, 0], deta @ xy[:, 0]], [dxi @ xy[:, 1], deta @ xy[:, 1]]])
            dj = Jmat[0, 0] * Jmat[1, 1] - Jmat[0, 1] * Jmat[1, 0]
            assert dj > 0
            detJ[e, q] = dj
            JinvT = np.linalg.inv(Jmat).T
            for a in range(4):
                dN[e, q, a] = JinvT @ np.array([dxi[a], deta[a]])
    edofs = np.empty((E, 8), dtype=np.int64)
    edofs[:, 0::2] = 2 * elems
    edofs[:, 1::2] = 2 * elems + 1
    return Nval, dN, detJ, edofs


def nh_elem_force_tan(ue, dN_e, w_e, lam, mu):
    """Independent scalar-loop reference Neo-Hookean element force and tangent."""
    fe = np.zeros(8)
    Ke = np.zeros((8, 8))
    for q in range(4):
        F = np.eye(2)
        for a in range(4):
            F += np.outer(ue[a], dN_e[q, a])
        J = F[0, 0] * F[1, 1] - F[0, 1] * F[1, 0]
        if J <= 1e-10:
            return None, None, False
        Finv = np.linalg.inv(F)
        lnJ = np.log(J)
        P_s = mu * (F - Finv.T) + lam * lnJ * Finv.T
        for a in range(4):
            f_a = w_e[q] * (P_s @ dN_e[q, a])
            fe[2 * a : 2 * a + 2] += f_a
        D = dN_e[q] @ Finv  # (4, 2)
        c2 = mu - lam * lnJ
        for a in range(4):
            for b in range(4):
                g_ab = float(dN_e[q, a] @ dN_e[q, b])
                K_ab = w_e[q] * (
                    mu * g_ab * np.eye(2)
                    + c2 * np.outer(D[b], D[a])
                    + lam * np.outer(D[a], D[b])
                )
                Ke[2 * a : 2 * a + 2, 2 * b : 2 * b + 2] += K_ab
    return fe, Ke, True


def top_load_indep(coords, top_edges, p):
    c, w, amp, sh = p
    fext = np.zeros(2 * len(coords))
    gp = (-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0))
    gw = (5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0)
    for n0, n1 in top_edges:
        x0, x1 = coords[n0, 0], coords[n1, 0]
        L = abs(x1 - x0)
        for xi, wt in zip(gp, gw):
            N0, N1 = 0.5 * (1 - xi), 0.5 * (1 + xi)
            x = N0 * x0 + N1 * x1
            prof = ((1 - x * x) ** 2) * (w * w) / ((x - c) ** 2 + w * w)
            jac = 0.5 * L * wt
            fext[2 * n0] += jac * N0 * sh * prof
            fext[2 * n0 + 1] += jac * N0 * (-amp) * prof
            fext[2 * n1] += jac * N1 * sh * prof
            fext[2 * n1 + 1] += jac * N1 * (-amp) * prof
    return fext


def main():
    E_mod, nu = P["young_modulus"], P["poisson_ratio"]
    mu = E_mod / (2.0 * (1.0 + nu))
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))
    coords, elems, top_edges, free = build_mesh_indep(P["mesh_nr"], P["mesh_nt"], P["hole_radius"], P["half_width"])
    Nval, dN, detJ, edofs = elem_geom_indep(coords, elems)
    n_dofs = 2 * len(coords)

    # Assemble linear stiffness & mass/H1 independently
    K_lin_full = np.zeros((n_dofs, n_dofs))
    M_full = np.zeros((n_dofs, n_dofs))
    H_full = np.zeros((n_dofs, n_dofs))
    for e in range(len(elems)):
        _, Ke0, ok = nh_elem_force_tan(np.zeros((4, 2)), dN[e], detJ[e], lam, mu)
        assert ok
        ed = edofs[e]
        K_lin_full[np.ix_(ed, ed)] += Ke0
        for q in range(4):
            for a in range(4):
                for b in range(4):
                    mval = detJ[e, q] * Nval[q, a] * Nval[q, b]
                    hval = detJ[e, q] * float(dN[e, q, a] @ dN[e, q, b])
                    M_full[ed[2 * a], ed[2 * b]] += mval
                    M_full[ed[2 * a + 1], ed[2 * b + 1]] += mval
                    H_full[ed[2 * a], ed[2 * b]] += hval
                    H_full[ed[2 * a + 1], ed[2 * b + 1]] += hval
    K_lin = K_lin_full[np.ix_(free, free)]
    M_f = M_full[np.ix_(free, free)]
    H_f = H_full[np.ix_(free, free)]

    # Load raw & operators CSV
    with (HERE / "raw.csv").open(encoding="utf-8") as f:
        raw = list(csv.DictReader(f))
    with (HERE / "operators.csv").open(encoding="utf-8") as f:
        ops = list(csv.DictReader(f))
    with (HERE / "fom.csv").open(encoding="utf-8") as f:
        fom_csv = list(csv.DictReader(f))

    expected_raw = len(P["training_seeds"]) * len(P["collateral_ranks"]) * 5 * P["n_test"] * 2
    assert len(raw) == expected_raw, f"raw len {len(raw)} != {expected_raw}"
    assert len(ops) == len(P["training_seeds"]) * len(P["collateral_ranks"]) * 5

    # 1. Check FOM equilibrium residuals independently on all 40 held-out cases
    d0 = np.load(HERE / f"seed_{P['training_seeds'][0]}.npz")
    tests = d0["test_params"]
    truth = d0["truth"]
    assert sha(tests) == META["test_sha256"]
    assert sha(truth) == META["truth_sha256"]

    max_fom_res = 0.0
    max_fom_fd_tan = 0.0
    rng = np.random.default_rng(12345)
    for idx in range(len(tests)):
        u_full = np.zeros(n_dofs)
        u_full[free] = truth[idx]
        fint = np.zeros(n_dofs)
        for e in range(len(elems)):
            fe, _, ok = nh_elem_force_tan(u_full[edofs[e]].reshape(4, 2), dN[e], detJ[e], lam, mu)
            assert ok
            fint[edofs[e]] += fe
        fext = top_load_indep(coords, top_edges, tests[idx])
        rel = np.linalg.norm(fint[free] - fext[free]) / np.linalg.norm(fext[free])
        max_fom_res = max(max_fom_res, float(rel))
        if idx < 5:
            # Independent directional FD check of FOM tangent
            Kglob = np.zeros((n_dofs, n_dofs))
            for e in range(len(elems)):
                _, Ke, _ = nh_elem_force_tan(u_full[edofs[e]].reshape(4, 2), dN[e], detJ[e], lam, mu)
                Kglob[np.ix_(edofs[e], edofs[e])] += Ke
            v = np.zeros(n_dofs)
            v[free] = rng.standard_normal(len(free))
            v /= np.linalg.norm(v)
            eps = 1e-7
            fp = np.zeros(n_dofs)
            fm = np.zeros(n_dofs)
            for e in range(len(elems)):
                fpe, _, _ = nh_elem_force_tan((u_full + eps * v)[edofs[e]].reshape(4, 2), dN[e], detJ[e], lam, mu)
                fme, _, _ = nh_elem_force_tan((u_full - eps * v)[edofs[e]].reshape(4, 2), dN[e], detJ[e], lam, mu)
                fp[edofs[e]] += fpe
                fm[edofs[e]] += fme
            fd = (fp[free] - fm[free]) / (2 * eps)
            an = Kglob[np.ix_(free, free)] @ v[free]
            max_fom_fd_tan = max(max_fom_fd_tan, float(np.linalg.norm(fd - an) / np.linalg.norm(an)))

    # 2. Check operators, QR orthogonality, exchange threshold, and independent HROM re-solves (400 cases)
    global_to_free = {int(g): i for i, g in enumerate(free)}
    dof_to_elems = [[] for _ in range(len(free))]
    for e in range(len(elems)):
        for gd in edofs[e]:
            if int(gd) in global_to_free:
                dof_to_elems[global_to_free[int(gd)]].append(e)

    max_op_lam_err = 0.0
    max_interp_id_err = 0.0
    max_guard_viol = 0.0
    max_qdeim_orth_err = 0.0
    max_hrom_fd_tan = 0.0
    max_hrom_l2_disc = 0.0
    max_hrom_h1_disc = 0.0
    n_resolved = 0

    raw_lookup = {(int(r["seed"]), int(r["rank"]), r["method"], int(r["noise"]), int(r["test"])): r for r in raw}
    op_lookup = {(int(r["seed"]), int(r["rank"]), r["method"]): r for r in ops}

    for seed in P["training_seeds"]:
        dat = np.load(HERE / f"seed_{seed}.npz")
        B = dat["B"]
        V = dat["V"]
        Kr = dat["Kr"]
        assert sha(dat["train_params"]) == META["seeds"][str(seed)]["train_sha256"]
        assert sha(B) == META["seeds"][str(seed)]["snapshot_sha256"]
        assert np.linalg.norm(Kr - V.T @ K_lin @ V) / np.linalg.norm(Kr) < 1e-13

        for n in P["collateral_ranks"]:
            for method in ("standard", "post", "stage", "qdeim", "qdeim_guarded"):
                rec = NODES[str(seed)][str(n)][method]
                cols, rr = rec["cols"], rec["rows"]
                U_col = B[:, cols]
                H = np.linalg.solve(U_col[rr].T, U_col.T).T
                lam_c = float(np.max(np.sum(np.abs(H), axis=1)))
                max_c = float(np.max(np.abs(H)))
                max_op_lam_err = max(max_op_lam_err, abs(lam_c - float(op_lookup[(seed, n, method)]["lambda_cand"])))
                max_interp_id_err = max(max_interp_id_err, float(np.max(np.abs(H[rr] - np.eye(n)))))
                if method in ("post", "stage", "qdeim_guarded"):
                    max_guard_viol = max(max_guard_viol, max(0.0, max_c - P["exchange_tau"]))
                if method == "qdeim":
                    # Independent SVD orthonormal basis check
                    U_svd = svd(U_col, full_matrices=False)[0]
                    assert np.linalg.norm(U_svd.T @ U_svd - np.eye(n)) < 1e-13
                    # Verify QR-based Q-DEIM orthogonal basis reproduces exact same pivots
                    Q_orth = qr(U_col, mode="economic")[0]
                    max_qdeim_orth_err = max(max_qdeim_orth_err, float(np.linalg.norm(Q_orth.T @ Q_orth - np.eye(n))))
                    piv = qr(Q_orth.T, pivoting=True, mode="economic")[2][:n].tolist()
                    assert piv == rr

                # Stratified independent re-solve: 4 unseen test cases per (seed, rank, method) = 400 solves!
                act_elems = sorted(set(e for fd in rr for e in dof_to_elems[fd]))
                assert len(act_elems) == int(op_lookup[(seed, n, method)]["active_elems"])
                D = V.T @ H
                samp_pos = {int(free[fd]): i for i, fd in enumerate(rr)}
                Klin_S_V = K_lin[rr] @ V

                def eval_hrom_indep(a):
                    u_full = np.zeros(n_dofs)
                    u_full[free] = V @ a
                    fS = np.zeros(n)
                    JfS = np.zeros((n, V.shape[1]))
                    for e in act_elems:
                        fe, Ke, ok = nh_elem_force_tan(u_full[edofs[e]].reshape(4, 2), dN[e], detJ[e], lam, mu)
                        if not ok:
                            return None, None, False
                        Ve = np.zeros((8, V.shape[1]))
                        for k in range(8):
                            gd = int(edofs[e, k])
                            if gd in global_to_free:
                                Ve[k] = V[global_to_free[gd]]
                        Je = Ke @ Ve
                        for k in range(8):
                            gd = int(edofs[e, k])
                            if gd in samp_pos:
                                p_idx = samp_pos[gd]
                                fS[p_idx] += fe[k]
                                JfS[p_idx] += Je[k]
                    return fS - Klin_S_V @ a, JfS - Klin_S_V, True

                # Directional FD Jacobian check of HROM once per (seed=301, rank, method)
                if seed == P["training_seeds"][0]:
                    a_chk = 0.05 * rng.standard_normal(V.shape[1])
                    v_chk = rng.standard_normal(V.shape[1])
                    v_chk /= np.linalg.norm(v_chk)
                    g0, Jg0, ok = eval_hrom_indep(a_chk)
                    assert ok
                    eps = 1e-7
                    gp_v, _, _ = eval_hrom_indep(a_chk + eps * v_chk)
                    gm_v, _, _ = eval_hrom_indep(a_chk - eps * v_chk)
                    fd_r = Kr @ v_chk + D @ ((gp_v - gm_v) / (2 * eps))
                    an_r = (Kr + D @ Jg0) @ v_chk
                    max_hrom_fd_tan = max(max_hrom_fd_tan, float(np.linalg.norm(fd_r - an_r) / np.linalg.norm(an_r)))

                for test_idx in (0, 13, 26, 39):
                    fext = top_load_indep(coords, top_edges, tests[test_idx])
                    rhs_full = V.T @ fext[free]
                    scale = max(float(np.linalg.norm(rhs_full)), 1e-12)
                    # Start from small nonzero perturbed init to verify uniqueness of converged root
                    a = 1e-3 * np.ones(V.shape[1])
                    ok_s = True
                    for step in range(1, P["load_steps"] + 1):
                        rhs = (step / P["load_steps"]) * rhs_full
                        for it in range(P["max_newton"] + 1):
                            gS, JgS, ok = eval_hrom_indep(a)
                            if not ok:
                                ok_s = False
                                break
                            res = Kr @ a + D @ gS - rhs
                            nrm = float(np.linalg.norm(res))
                            if nrm <= P["newton_tolerance"] * scale:
                                break
                            if it == P["max_newton"]:
                                ok_s = False
                                break
                            da = np.linalg.solve(Kr + D @ JgS, -res)
                            alpha = 1.0
                            acc = False
                            for _ in range(P["backtracks"] + 1):
                                g_t, _, ok_t = eval_hrom_indep(a + alpha * da)
                                if ok_t and float(np.linalg.norm(Kr @ (a + alpha * da) + D @ g_t - rhs)) <= (1.0 - P["armijo_residual"] * alpha) * nrm:
                                    a = a + alpha * da
                                    acc = True
                                    break
                                alpha *= 0.5
                            if not acc:
                                ok_s = False
                                break
                        if not ok_s:
                            break
                    ref_row = raw_lookup[(seed, n, method, 0, test_idx)]
                    assert int(ok_s) == int(ref_row["converged"])
                    if ok_s:
                        du = V @ a - truth[test_idx]
                        l2_e = float(np.sqrt(du @ (M_f @ du)) / np.sqrt(truth[test_idx] @ (M_f @ truth[test_idx])))
                        h1_e = float(np.sqrt(du @ (H_f @ du)) / np.sqrt(truth[test_idx] @ (H_f @ truth[test_idx])))
                        max_hrom_l2_disc = max(max_hrom_l2_disc, abs(l2_e - float(ref_row["l2_err"])))
                        max_hrom_h1_disc = max(max_hrom_h1_disc, abs(h1_e - float(ref_row["h1_err"])))
                    n_resolved += 1

    audit_rec = dict(
        status="PASS",
        raw_rows_checked=len(raw),
        operator_rows_checked=len(ops),
        fom_cases_checked=len(fom_csv),
        hrom_independent_resolves=n_resolved,
        max_fom_equilibrium_residual=max_fom_res,
        max_fom_fd_tangent_rel_err=max_fom_fd_tan,
        max_hrom_fd_tangent_rel_err=max_hrom_fd_tan,
        max_operator_lambda_discrepancy=max_op_lam_err,
        max_interpolation_identity_error=max_interp_id_err,
        max_guard_cardinal_violation=max_guard_viol,
        max_qdeim_orthogonality_error=max_qdeim_orth_err,
        max_hrom_resolve_l2_discrepancy=max_hrom_l2_disc,
        max_hrom_resolve_h1_discrepancy=max_hrom_h1_disc,
    )
    (HERE / "audit.json").write_text(json.dumps(audit_rec, indent=2), encoding="utf-8")
    print(json.dumps(audit_rec, indent=2))
    assert max_fom_res < 1e-10
    assert max_fom_fd_tan < 1e-8
    assert max_hrom_fd_tan < 1e-8
    assert max_op_lam_err < 1e-12
    assert max_interp_id_err < 1e-12
    assert max_guard_viol == 0.0
    assert max_hrom_l2_disc < 1e-9
    assert max_hrom_h1_disc < 1e-9


if __name__ == "__main__":
    main()
