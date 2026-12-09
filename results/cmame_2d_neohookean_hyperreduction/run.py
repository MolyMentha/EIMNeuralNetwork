"""Run the locked 2D plane-strain compressible Neo-Hookean perforated-plate hyper-reduction benchmark.

Usage:
    python -B run.py
"""
import os
for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_k] = "1"

import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.linalg import qr
from scipy.stats import qmc

HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))

GP2 = np.array([-1.0 / np.sqrt(3.0), 1.0 / np.sqrt(3.0)])
XI_ETA = np.array([(xi, eta) for eta in GP2 for xi in GP2])
N_REF = 0.25 * np.stack([
    (1.0 - XI_ETA[:, 0]) * (1.0 - XI_ETA[:, 1]),
    (1.0 + XI_ETA[:, 0]) * (1.0 - XI_ETA[:, 1]),
    (1.0 + XI_ETA[:, 0]) * (1.0 + XI_ETA[:, 1]),
    (1.0 - XI_ETA[:, 0]) * (1.0 + XI_ETA[:, 1]),
], axis=1)
DN_DXI = 0.25 * np.stack([
    -(1.0 - XI_ETA[:, 1]), (1.0 - XI_ETA[:, 1]),
    (1.0 + XI_ETA[:, 1]), -(1.0 + XI_ETA[:, 1]),
], axis=1)
DN_DETA = 0.25 * np.stack([
    -(1.0 - XI_ETA[:, 0]), -(1.0 + XI_ETA[:, 0]),
    (1.0 + XI_ETA[:, 0]), (1.0 - XI_ETA[:, 0]),
], axis=1)


def sha(arr):
    return hashlib.sha256(np.ascontiguousarray(arr, dtype="<f8").tobytes()).hexdigest()


def sample_design(n, seed):
    b = np.array(P["parameter_bounds"], dtype=np.float64)
    return b[:, 0] + (b[:, 1] - b[:, 0]) * qmc.LatinHypercube(len(b), seed=seed).random(n)


def build_perforated_plate_q1(nr, nt, r_hole, L):
    n_theta = 4 * nt
    s_vals = np.linspace(0.0, 1.0, nr + 1)
    s_radial = 0.65 * s_vals + 0.35 * (s_vals ** 2)
    coords = np.zeros(((nr + 1) * n_theta, 2), dtype=np.float64)
    for k in range(n_theta):
        sec = k // nt
        local_idx = k % nt
        phi = -0.25 * np.pi + (0.5 * np.pi) * (local_idx / nt)
        theta = phi + sec * 0.5 * np.pi
        xi0, yi0 = r_hole * np.cos(theta), r_hole * np.sin(theta)
        c, s = np.cos(theta), np.sin(theta)
        scale_out = L / max(abs(c), abs(s))
        xo, yo = scale_out * c, scale_out * s
        for j in range(nr + 1):
            w = s_radial[j]
            nid = j * n_theta + k
            coords[nid, 0] = (1.0 - w) * xi0 + w * xo
            coords[nid, 1] = (1.0 - w) * yi0 + w * yo
    elems = []
    for j in range(nr):
        for k in range(n_theta):
            kn = (k + 1) % n_theta
            n0 = j * n_theta + k
            n1 = (j + 1) * n_theta + k
            n2 = (j + 1) * n_theta + kn
            n3 = j * n_theta + kn
            elems.append([n0, n1, n2, n3])
    elems = np.array(elems, dtype=np.int64)
    top_edges = []
    for local_idx in range(nt):
        k0 = nt + local_idx
        k1 = (k0 + 1) % n_theta
        top_edges.append((nr * n_theta + k0, nr * n_theta + k1))
    bot_nodes = np.where(coords[:, 1] <= -L + 1e-12)[0]
    n_dofs = 2 * len(coords)
    fixed = np.concatenate([2 * bot_nodes, 2 * bot_nodes + 1])
    mask = np.ones(n_dofs, dtype=bool)
    mask[fixed] = False
    free_dofs = np.where(mask)[0]
    return coords, elems, top_edges, free_dofs


def precompute_geometry(coords, elems):
    xe = coords[elems]
    dx_dxi = np.einsum("qa,ea->eq", DN_DXI, xe[:, :, 0])
    dx_deta = np.einsum("qa,ea->eq", DN_DETA, xe[:, :, 0])
    dy_dxi = np.einsum("qa,ea->eq", DN_DXI, xe[:, :, 1])
    dy_deta = np.einsum("qa,ea->eq", DN_DETA, xe[:, :, 1])
    detJ = dx_dxi * dy_deta - dx_deta * dy_dxi
    assert np.all(detJ > 0.0)
    inv_det = 1.0 / detJ
    dN_dx = (dy_deta[:, :, None] * DN_DXI[None, :, :] - dy_dxi[:, :, None] * DN_DETA[None, :, :]) * inv_det[:, :, None]
    dN_dy = (-dx_deta[:, :, None] * DN_DXI[None, :, :] + dx_dxi[:, :, None] * DN_DETA[None, :, :]) * inv_det[:, :, None]
    dN_dX = np.stack([dN_dx, dN_dy], axis=-1)
    edofs = np.empty((len(elems), 8), dtype=np.int64)
    edofs[:, 0::2] = 2 * elems
    edofs[:, 1::2] = 2 * elems + 1
    return dN_dX, detJ, edofs


def build_mass_and_h1(dN_dX, detJ, edofs, n_dofs):
    E = len(edofs)
    # Scalar element mass M_ab = sum_q detJ * N_a * N_b
    M_ab = np.einsum("eq,qa,qb->eab", detJ, N_REF, N_REF)
    G_ab = np.einsum("eq,eqaJ,eqbJ->eab", detJ, dN_dX, dN_dX)
    Me = np.zeros((E, 4, 2, 4, 2), dtype=np.float64)
    He = np.zeros((E, 4, 2, 4, 2), dtype=np.float64)
    Me[:, :, 0, :, 0] = M_ab
    Me[:, :, 1, :, 1] = M_ab
    He[:, :, 0, :, 0] = G_ab
    He[:, :, 1, :, 1] = G_ab
    rows = np.repeat(edofs, 8, axis=1).ravel()
    cols = np.tile(edofs, (1, 8)).ravel()
    M_glob = sparse.coo_matrix((Me.reshape(-1), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    H_glob = sparse.coo_matrix((He.reshape(-1), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    return M_glob, H_glob


def assemble_neohookean_elem(ue, dN, w, lam, mu, need_tangent=True):
    """Purely local element evaluation on ue: (E, 4, 2)."""
    E = ue.shape[0]
    F = np.einsum("eai,eqaJ->eqiJ", ue, dN)
    F[:, :, 0, 0] += 1.0
    F[:, :, 1, 1] += 1.0
    J = F[:, :, 0, 0] * F[:, :, 1, 1] - F[:, :, 0, 1] * F[:, :, 1, 0]
    if np.any(J <= 1e-10):
        return None, None, False
    invJ = 1.0 / J
    Finv = np.empty_like(F)
    Finv[:, :, 0, 0] = F[:, :, 1, 1] * invJ
    Finv[:, :, 0, 1] = -F[:, :, 0, 1] * invJ
    Finv[:, :, 1, 0] = -F[:, :, 1, 0] * invJ
    Finv[:, :, 1, 1] = F[:, :, 0, 0] * invJ
    lnJ = np.log(J)
    P_stress = mu * F + (lam * lnJ - mu)[:, :, None, None] * np.swapaxes(Finv, -1, -2)
    fe = np.einsum("eq,eqiJ,eqaJ->eai", w, P_stress, dN).reshape(E, 8)
    if not need_tangent:
        return fe, None, True
    G_ab = np.einsum("eq,eqaJ,eqbJ->eab", w, dN, dN)
    Ke = np.zeros((E, 4, 2, 4, 2), dtype=np.float64)
    Ke[:, :, 0, :, 0] += mu * G_ab
    Ke[:, :, 1, :, 1] += mu * G_ab
    D = np.einsum("eqaJ,eqJk->eqak", dN, Finv)
    Ke += np.einsum("eq,eqak,eqbi->eaibk", w * (mu - lam * lnJ), D, D)
    Ke += np.einsum("eq,eqai,eqbk->eaibk", lam * w, D, D)
    return fe, Ke.reshape(E, 8, 8), True


def assemble_global(u_full, dN_dX, detJ, edofs, lam, mu, n_dofs, need_tangent=True):
    ue = u_full[edofs].reshape(len(edofs), 4, 2)
    fe, Ke, ok = assemble_neohookean_elem(ue, dN_dX, detJ, lam, mu, need_tangent)
    if not ok:
        return None, None, False
    f_glob = np.zeros(n_dofs, dtype=np.float64)
    np.add.at(f_glob, edofs, fe)
    if not need_tangent:
        return f_glob, None, True
    rows = np.repeat(edofs, 8, axis=1).ravel()
    cols = np.tile(edofs, (1, 8)).ravel()
    K_glob = sparse.coo_matrix((Ke.ravel(), (rows, cols)), shape=(n_dofs, n_dofs)).tocsr()
    return f_glob, K_glob, True


def build_top_load(coords, top_edges, mu_param):
    c, w, amp, shear = mu_param
    n_dofs = 2 * len(coords)
    fext = np.zeros(n_dofs, dtype=np.float64)
    gp3 = np.array([-np.sqrt(3.0 / 5.0), 0.0, np.sqrt(3.0 / 5.0)])
    gw3 = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    for n0, n1 in top_edges:
        x0, x1 = coords[n0, 0], coords[n1, 0]
        seg = abs(x1 - x0)
        for xi, wt in zip(gp3, gw3):
            N0, N1 = 0.5 * (1.0 - xi), 0.5 * (1.0 + xi)
            x = N0 * x0 + N1 * x1
            env = (1.0 - x * x) ** 2
            prof = env * (w * w) / ((x - c) ** 2 + w * w)
            ty = -amp * prof
            tx = shear * prof
            jac = 0.5 * seg * wt
            fext[2 * n0] += jac * N0 * tx
            fext[2 * n0 + 1] += jac * N0 * ty
            fext[2 * n1] += jac * N1 * tx
            fext[2 * n1 + 1] += jac * N1 * ty
    return fext


def solve_fom(dN_dX, detJ, edofs, free_dofs, lam, mu, fext, n_dofs):
    u = np.zeros(n_dofs, dtype=np.float64)
    fext_f = fext[free_dofs]
    scale = max(float(np.linalg.norm(fext_f)), 1e-12)
    n_steps = P["load_steps"]
    tol = P["fom_tolerance"]
    tot_it = 0
    tot_bt = 0
    last_rel = np.nan
    for step in range(1, n_steps + 1):
        rhs = (step / n_steps) * fext_f
        for it in range(P["max_newton"] + 1):
            fint, K, ok = assemble_global(u, dN_dX, detJ, edofs, lam, mu, n_dofs, True)
            if not ok:
                return u, False, tot_it, tot_bt, np.nan
            res = fint[free_dofs] - rhs
            nrm = float(np.linalg.norm(res))
            last_rel = nrm / scale
            if nrm <= tol * scale:
                break
            if it == P["max_newton"]:
                return u, False, tot_it, tot_bt, last_rel
            du = spsolve(K[free_dofs, :][:, free_dofs], -res)
            alpha = 1.0
            accepted = False
            for bt in range(P["backtracks"] + 1):
                u_try = u.copy()
                u_try[free_dofs] += alpha * du
                f_try, _, ok_try = assemble_global(u_try, dN_dX, detJ, edofs, lam, mu, n_dofs, False)
                if ok_try and float(np.linalg.norm(f_try[free_dofs] - rhs)) <= (1.0 - P["armijo_residual"] * alpha) * nrm:
                    u = u_try
                    tot_bt += bt
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                return u, False, tot_it, tot_bt, last_rel
            tot_it += 1
    return u, True, tot_it, tot_bt, last_rel


def prolongate_coarse_to_fine(u_coarse, nr_c, nt_c):
    """Exact Q1 prolongation from (nr_c, nt_c) O-grid to (2*nr_c, 2*nt_c) nested O-grid."""
    ntot_c = 4 * nt_c
    nr_f, nt_f = 2 * nr_c, 2 * nt_c
    ntot_f = 4 * nt_f
    U_c = u_coarse.reshape(nr_c + 1, ntot_c, 2)
    U_f = np.zeros((nr_f + 1, ntot_f, 2), dtype=np.float64)
    # Note: because s_radial(s) = 0.65*s + 0.35*s^2 is strictly nonlinear in j,
    # compute exact physical-space parameter weight alpha_j in (0, 1) for odd radial rows!
    s_c = np.linspace(0.0, 1.0, nr_c + 1)
    r_c = 0.65 * s_c + 0.35 * s_c ** 2
    s_f = np.linspace(0.0, 1.0, nr_f + 1)
    r_f = 0.65 * s_f + 0.35 * s_f ** 2
    # Even rows & even cols match exactly in radial/angular parameter
    U_f[0::2, 0::2, :] = U_c
    # Even rows, odd cols: linear midpoint along angle within each sector
    U_c_next = np.roll(U_c, -1, axis=1)
    U_f[0::2, 1::2, :] = 0.5 * (U_c + U_c_next)
    # Odd rows: linear interpolation in physical radial coordinate along each ray
    for jc in range(nr_c):
        alpha = (r_f[2 * jc + 1] - r_c[jc]) / (r_c[jc + 1] - r_c[jc])
        U_f[2 * jc + 1, :, :] = (1.0 - alpha) * U_f[2 * jc, :, :] + alpha * U_f[2 * jc + 2, :, :]
    return U_f.reshape(-1)


def Hmat(B, rr):
    return np.linalg.solve(B[rr].T, B.T).T


def swap_seim(B, rr, tau):
    rr = list(rr)
    swaps = 0
    scans = 0
    while True:
        H = Hmat(B, rr)
        scans += 1
        i, j = np.unravel_index(np.argmax(np.abs(H)), H.shape)
        if abs(H[i, j]) <= tau:
            return rr, swaps, scans
        assert int(i) not in rr
        rr[int(j)] = int(i)
        swaps += 1
        assert swaps < 600


def enrich_eim(B, ranks, stage, tau):
    cols, rr = [], []
    saved = {}
    tot_swaps = 0
    tot_scans = 0
    for n in range(1, max(ranks) + 1):
        resid = B if not cols else B - Hmat(B[:, cols], rr) @ B[rr]
        i, j = np.unravel_index(np.argmax(np.abs(resid)), resid.shape)
        assert int(j) not in cols and int(i) not in rr
        cols.append(int(j))
        rr.append(int(i))
        if stage:
            rr, sw, sc = swap_seim(B[:, cols], rr, tau)
            tot_swaps += sw
            tot_scans += sc
        if n in ranks:
            saved[n] = (list(cols), list(rr), tot_swaps, tot_scans)
    return saved


def build_selectors(B, ranks, tau):
    std = enrich_eim(B, ranks, False, tau)
    stg = enrich_eim(B, ranks, True, tau)
    out = {}
    for n in ranks:
        c_std, s_std, _, _ = std[n]
        U_std = B[:, c_std]
        s_post, sw_post, sc_post = swap_seim(U_std, s_std, tau)
        Q_orth = qr(U_std, mode="economic")[0]
        s_q = qr(Q_orth.T, pivoting=True, mode="economic")[2][:n].tolist()
        s_qg, sw_qg, sc_qg = swap_seim(U_std, s_q, tau)
        c_stg, s_stg, sw_stg, sc_stg = stg[n]
        out[n] = {
            "standard": (c_std, s_std, 0, 0),
            "post": (c_std, s_post, sw_post, sc_post),
            "stage": (c_stg, s_stg, sw_stg, sc_stg),
            "qdeim": (c_std, s_q, 0, 0),
            "qdeim_guarded": (c_std, s_qg, sw_qg, sc_qg),
        }
    return out


def spatial_noise(coords, free_dofs, test_idx, scale):
    rng = np.random.default_rng(P["noise_seed_offset"] + test_idx)
    ph = 2.0 * np.pi * rng.random((2, 2))
    out = np.empty(len(free_dofs), dtype=np.float64)
    node_ids = free_dofs // 2
    comps = free_dofs % 2
    x = coords[node_ids, 0]
    y = coords[node_ids, 1]
    for d in (0, 1):
        m = comps == d
        out[m] = 0.5 * (
            np.sin(7.0 * np.pi * x[m] + 5.0 * np.pi * y[m] + ph[d, 0])
            + np.cos(11.0 * np.pi * x[m] - 9.0 * np.pi * y[m] + ph[d, 1])
        )
    return P["noise_eta"] * scale * out


def build_hrom_solver(U_col, rr, V, Kr, K_lin, dN_dX, detJ, edofs, free_dofs, global_to_free, dof_to_elems, lam, mu):
    """Strictly offline/online separated HROM kernel: online step NEVER touches full mesh."""
    n = len(rr)
    r = V.shape[1]
    H = Hmat(U_col, rr)
    lam_cand = float(np.max(np.sum(np.abs(H), axis=1)))
    max_card = float(np.max(np.abs(H)))
    D = V.T @ H  # (r, n)
    act_elems = np.array(sorted(set(e for fd in rr for e in dof_to_elems[fd])), dtype=np.int64)
    dN_act = np.ascontiguousarray(dN_dX[act_elems])
    w_act = np.ascontiguousarray(detJ[act_elems])
    ed_act = edofs[act_elems]  # (Ea, 8) global DOFs
    Ea = len(act_elems)

    # Compact local active DOF numbering (0..n_act_dofs-1) — ZERO full-mesh vectors online!
    uniq_gdofs, inv_idx = np.unique(ed_act, return_inverse=True)
    local_ed = inv_idx.reshape(Ea, 8)
    # Build V_local: (n_uniq_act_dofs, r), zero on Dirichlet DOFs
    V_local = np.zeros((len(uniq_gdofs), r), dtype=np.float64)
    fd_uniq = global_to_free[uniq_gdofs]
    m_free_u = fd_uniq >= 0
    V_local[m_free_u] = V[fd_uniq[m_free_u]]
    Ve = V_local[local_ed]  # (Ea, 8, r)

    # Map each (e, k) in act_elems x 8 to sampled index 0..n-1 or -1
    samp_map = {int(free_dofs[fd]): idx for idx, fd in enumerate(rr)}
    local_s_pos = np.full((Ea, 8), -1, dtype=np.int64)
    for e in range(Ea):
        for k in range(8):
            gd = int(ed_act[e, k])
            if gd in samp_map:
                local_s_pos[e, k] = samp_map[gd]
    Klin_S_V = np.ascontiguousarray(K_lin[rr, :] @ V)

    def eval_gnl_local(a, need_jac=True):
        # Strictly local evaluation: only n_uniq_act_dofs entries and Ea elements!
        u_loc = V_local @ a
        ue = u_loc[local_ed].reshape(Ea, 4, 2)
        fe, Ke, ok = assemble_neohookean_elem(ue, dN_act, w_act, lam, mu, need_jac)
        if not ok:
            return None, None, False
        fint_S = np.zeros(n, dtype=np.float64)
        for k in range(8):
            pos = local_s_pos[:, k]
            m = pos >= 0
            if np.any(m):
                np.add.at(fint_S, pos[m], fe[m, k])
        gnl_S = fint_S - Klin_S_V @ a
        if not need_jac:
            return gnl_S, None, True
        Je = np.einsum("eij,ejk->eik", Ke, Ve)
        Jfint_S = np.zeros((n, r), dtype=np.float64)
        for k in range(8):
            pos = local_s_pos[:, k]
            m = pos >= 0
            if np.any(m):
                np.add.at(Jfint_S, pos[m], Je[m, k])
        return gnl_S, Jfint_S - Klin_S_V, True

    def solve(rhs_full, noise_S):
        a = np.zeros(r, dtype=np.float64)
        scale = max(float(np.linalg.norm(rhs_full)), 1e-12)
        n_steps = P["load_steps"]
        tol = P["newton_tolerance"]
        tot_it = 0
        tot_bt = 0
        calls = 0
        last_rel = np.nan
        for step in range(1, n_steps + 1):
            fac = step / n_steps
            rhs = fac * rhs_full
            n_s = fac * noise_S
            for it in range(P["max_newton"] + 1):
                gS, JgS, ok = eval_gnl_local(a, True)
                calls += 1
                if not ok:
                    return a, False, tot_it, tot_bt, calls, np.nan
                res = Kr @ a + D @ (gS + n_s) - rhs
                nrm = float(np.linalg.norm(res))
                last_rel = nrm / scale
                if nrm <= tol * scale:
                    break
                if it == P["max_newton"]:
                    return a, False, tot_it, tot_bt, calls, last_rel
                try:
                    da = np.linalg.solve(Kr + D @ JgS, -res)
                except np.linalg.LinAlgError:
                    return a, False, tot_it, tot_bt, calls, last_rel
                alpha = 1.0
                accepted = False
                for bt in range(P["backtracks"] + 1):
                    a_try = a + alpha * da
                    g_try, _, ok_try = eval_gnl_local(a_try, False)
                    calls += 1
                    if ok_try and float(np.linalg.norm(Kr @ a_try + D @ (g_try + n_s) - rhs)) <= (1.0 - P["armijo_residual"] * alpha) * nrm:
                        a = a_try
                        tot_bt += bt
                        accepted = True
                        break
                    alpha *= 0.5
                if not accepted:
                    return a, False, tot_it, tot_bt, calls, last_rel
                tot_it += 1
        return a, True, tot_it, tot_bt, calls, last_rel

    return solve, eval_gnl_local, lam_cand, max_card, Ea


def solve_pod_full(V, dN_dX, detJ, edofs, free_dofs, lam, mu, n_dofs, rhs_full):
    r = V.shape[1]
    a = np.zeros(r, dtype=np.float64)
    scale = max(float(np.linalg.norm(rhs_full)), 1e-12)
    n_steps = P["load_steps"]
    tol = P["newton_tolerance"]
    u_full = np.zeros(n_dofs, dtype=np.float64)
    tot_it = 0
    tot_bt = 0
    last_rel = np.nan
    for step in range(1, n_steps + 1):
        rhs = (step / n_steps) * rhs_full
        for it in range(P["max_newton"] + 1):
            u_full[free_dofs] = V @ a
            fint, K, ok = assemble_global(u_full, dN_dX, detJ, edofs, lam, mu, n_dofs, True)
            if not ok:
                return a, False, tot_it, tot_bt, np.nan
            res = V.T @ fint[free_dofs] - rhs
            nrm = float(np.linalg.norm(res))
            last_rel = nrm / scale
            if nrm <= tol * scale:
                break
            if it == P["max_newton"]:
                return a, False, tot_it, tot_bt, last_rel
            Jred = V.T @ (K[free_dofs, :][:, free_dofs] @ V)
            da = np.linalg.solve(Jred, -res)
            alpha = 1.0
            accepted = False
            for bt in range(P["backtracks"] + 1):
                a_try = a + alpha * da
                u_full[free_dofs] = V @ a_try
                f_try, _, ok_try = assemble_global(u_full, dN_dX, detJ, edofs, lam, mu, n_dofs, False)
                if ok_try and float(np.linalg.norm(V.T @ f_try[free_dofs] - rhs)) <= (1.0 - P["armijo_residual"] * alpha) * nrm:
                    a = a_try
                    tot_bt += bt
                    accepted = True
                    break
                alpha *= 0.5
            if not accepted:
                return a, False, tot_it, tot_bt, last_rel
            tot_it += 1
    return a, True, tot_it, tot_bt, last_rel


def csvout(name, rows):
    with (HERE / name).open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    t0 = time.time()
    E_mod, nu = P["young_modulus"], P["poisson_ratio"]
    mu = E_mod / (2.0 * (1.0 + nu))
    lam = E_mod * nu / ((1.0 + nu) * (1.0 - 2.0 * nu))

    # Build coarse (FOM) and fine (refinement check) meshes
    coords, elems, top_edges, free_dofs = build_perforated_plate_q1(
        P["mesh_nr"], P["mesh_nt"], P["hole_radius"], P["half_width"]
    )
    dN_dX, detJ, edofs = precompute_geometry(coords, elems)
    n_dofs = 2 * len(coords)
    M_glob, H_glob = build_mass_and_h1(dN_dX, detJ, edofs, n_dofs)
    M_f = M_glob[free_dofs, :][:, free_dofs]
    H_f = H_glob[free_dofs, :][:, free_dofs]
    _, K_lin_full, _ = assemble_global(np.zeros(n_dofs), dN_dX, detJ, edofs, lam, mu, n_dofs, True)
    K_lin = K_lin_full[free_dofs, :][:, free_dofs]

    global_to_free = np.full(n_dofs, -1, dtype=np.int64)
    global_to_free[free_dofs] = np.arange(len(free_dofs))
    dof_to_elems = [[] for _ in range(len(free_dofs))]
    for e_idx in range(len(elems)):
        for gdof in edofs[e_idx]:
            fd = global_to_free[gdof]
            if fd >= 0:
                dof_to_elems[fd].append(e_idx)

    # Fine mesh for mesh-refinement verification
    coords_f, elems_f, top_edges_f, free_dofs_f = build_perforated_plate_q1(
        P["refined_nr"], P["refined_nt"], P["hole_radius"], P["half_width"]
    )
    dN_f, detJ_f, edofs_f = precompute_geometry(coords_f, elems_f)
    n_dofs_f = 2 * len(coords_f)
    M_fine, H_fine = build_mass_and_h1(dN_f, detJ_f, edofs_f, n_dofs_f)

    def norm_l2(v_f):
        return float(np.sqrt(v_f @ (M_f @ v_f)))

    def norm_h1(v_f):
        return float(np.sqrt(v_f @ (H_f @ v_f)))

    tests = sample_design(P["n_test"], P["test_seed"])
    print(f"Solving {len(tests)} held-out FOM + fine-mesh checks...", flush=True)
    test_fom = []
    test_fext = []
    fom_rows = []
    for idx, p in enumerate(tests):
        fe = build_top_load(coords, top_edges, p)
        u, ok, it, bt, rel = solve_fom(dN_dX, detJ, edofs, free_dofs, lam, mu, fe, n_dofs)
        assert ok, f"FOM failed on test {idx}"
        u_lin = spsolve(K_lin, fe[free_dofs])
        nl_ratio = norm_l2(u[free_dofs] - u_lin) / norm_l2(u[free_dofs])

        fe_fine = build_top_load(coords_f, top_edges_f, p)
        u_fine, ok_f, it_f, _, rel_f = solve_fom(dN_f, detJ_f, edofs_f, free_dofs_f, lam, mu, fe_fine, n_dofs_f)
        assert ok_f, f"Fine FOM failed on test {idx}"
        u_prol = prolongate_coarse_to_fine(u, P["mesh_nr"], P["mesh_nt"])
        diff_f = u_prol - u_fine
        mesh_l2 = float(np.sqrt(diff_f @ (M_fine @ diff_f)) / np.sqrt(u_fine @ (M_fine @ u_fine)))
        mesh_h1 = float(np.sqrt(diff_f @ (H_fine @ diff_f)) / np.sqrt(u_fine @ (H_fine @ u_fine)))

        test_fom.append(u[free_dofs])
        test_fext.append(fe[free_dofs])
        fom_rows.append(dict(
            test=idx, fom_iters=it, fom_backtracks=bt, fom_residual=rel,
            fine_iters=it_f, fine_residual=rel_f,
            max_disp=float(np.max(np.abs(u))),
            nl_vs_lin_l2=nl_ratio, mesh_l2=mesh_l2, mesh_h1=mesh_h1,
        ))
    csvout("fom.csv", fom_rows)
    truth = np.stack(test_fom)  # (n_test, n_free)
    truth_l2 = np.array([norm_l2(u) for u in test_fom])
    truth_h1 = np.array([norm_h1(u) for u in test_fom])
    print(f"Held-out FOM+fine done in {time.time()-t0:.1f}s | "
          f"mesh RMS L2={np.sqrt(np.mean([r['mesh_l2']**2 for r in fom_rows])):.3e}, "
          f"H1={np.sqrt(np.mean([r['mesh_h1']**2 for r in fom_rows])):.3e} | "
          f"max nl_vs_lin={max(r['nl_vs_lin_l2'] for r in fom_rows):.3f}", flush=True)

    raw_rows = []
    op_rows = []
    pod_rows = []
    nodes_record = {}
    meta_seeds = {}

    ranks = P["collateral_ranks"]
    r_state = P["state_pod_rank"]
    tau = P["exchange_tau"]

    for seed in P["training_seeds"]:
        ts = time.time()
        train_p = sample_design(P["n_train"], seed)
        U_snap, G_snap = [], []
        for p in train_p:
            fe = build_top_load(coords, top_edges, p)
            u, ok, _, _, _ = solve_fom(dN_dX, detJ, edofs, free_dofs, lam, mu, fe, n_dofs)
            assert ok
            uf = u[free_dofs]
            U_snap.append(uf)
            G_snap.append(fe[free_dofs] - K_lin @ uf)
        Y = np.column_stack(U_snap)
        B = np.column_stack(G_snap)
        V = np.linalg.svd(Y, full_matrices=False)[0][:, :r_state]
        Kr = V.T @ (K_lin @ V)
        noise_scale = float(np.max(np.abs(B)))
        meta_seeds[str(seed)] = dict(
            train_sha256=sha(train_p), state_sha256=sha(Y),
            snapshot_sha256=sha(B), noise_scale=noise_scale,
        )

        # Full-assembly POD control
        rhs_tests = [V.T @ fe for fe in test_fext]
        pod_coords = []
        for idx, rhs in enumerate(rhs_tests):
            a_pod, ok_p, it_p, bt_p, rel_p = solve_pod_full(V, dN_dX, detJ, edofs, free_dofs, lam, mu, n_dofs, rhs)
            assert ok_p
            u_pod = V @ a_pod
            pod_coords.append(a_pod)
            pod_rows.append(dict(
                seed=seed, test=idx, converged=int(ok_p), iters=it_p, backtracks=bt_p,
                residual=rel_p,
                l2_err=norm_l2(u_pod - test_fom[idx]) / truth_l2[idx],
                h1_err=norm_h1(u_pod - test_fom[idx]) / truth_h1[idx],
            ))

        # Precompute spatially paired noise fields for this seed's noise_scale
        noise_fields = [spatial_noise(coords, free_dofs, idx, noise_scale) for idx in range(len(tests))]

        sels = build_selectors(B, ranks, tau)
        nodes_record[str(seed)] = {}
        for n in ranks:
            nodes_record[str(seed)][str(n)] = {}
            for method, (cols, rr, swaps, scans) in sels[n].items():
                U_col = B[:, cols]
                solver, _, lam_c, max_card, n_act = build_hrom_solver(
                    U_col, rr, V, Kr, K_lin, dN_dX, detJ, edofs, free_dofs,
                    global_to_free, dof_to_elems, lam, mu
                )
                # Condition number of selected raw collateral submatrix
                cond_B = float(np.linalg.cond(U_col[rr, :]))
                # Also evaluate interpolation error on held-out nonlinear force snapshots?
                # Wait: compute held-out collateral Lebesgue on all free DOFs = lam_c
                op_rows.append(dict(
                    seed=seed, rank=n, method=method, lambda_cand=lam_c,
                    max_cardinal=max_card, cond_B=cond_B, active_elems=n_act,
                    total_elems=len(elems), swaps=swaps, scans=scans,
                ))
                nodes_record[str(seed)][str(n)][method] = dict(cols=cols, rows=rr, swaps=swaps, scans=scans)

                for idx, rhs in enumerate(rhs_tests):
                    zero_n = np.zeros(n, dtype=np.float64)
                    a0, ok0, it0, bt0, c0, rel0 = solver(rhs, zero_n)
                    u0 = V @ a0 if ok0 else np.full_like(test_fom[idx], np.nan)
                    l2_0 = norm_l2(u0 - test_fom[idx]) / truth_l2[idx] if ok0 else np.nan
                    h1_0 = norm_h1(u0 - test_fom[idx]) / truth_h1[idx] if ok0 else np.nan
                    raw_rows.append(dict(
                        seed=seed, rank=n, method=method, noise=0, test=idx,
                        converged=int(ok0), iters=it0, backtracks=bt0, calls=c0,
                        residual=rel0, l2_err=l2_0, h1_err=h1_0, shift_l2=0.0,
                    ))

                    n_S = noise_fields[idx][rr]
                    a1, ok1, it1, bt1, c1, rel1 = solver(rhs, n_S)
                    u1 = V @ a1 if ok1 else np.full_like(test_fom[idx], np.nan)
                    l2_1 = norm_l2(u1 - test_fom[idx]) / truth_l2[idx] if ok1 else np.nan
                    h1_1 = norm_h1(u1 - test_fom[idx]) / truth_h1[idx] if ok1 else np.nan
                    sh = norm_l2(u1 - u0) / truth_l2[idx] if (ok0 and ok1) else np.nan
                    raw_rows.append(dict(
                        seed=seed, rank=n, method=method, noise=1, test=idx,
                        converged=int(ok1), iters=it1, backtracks=bt1, calls=c1,
                        residual=rel1, l2_err=l2_1, h1_err=h1_1, shift_l2=sh,
                    ))

        np.savez_compressed(
            HERE / f"seed_{seed}.npz",
            train_params=train_p, test_params=tests,
            V=V, Kr=Kr, Y=Y, B=B, truth=truth,
            pod_coords=np.stack(pod_coords),
        )
        print(f"Seed {seed} finished in {time.time()-ts:.1f}s (elapsed {time.time()-t0:.1f}s)", flush=True)

    csvout("raw.csv", raw_rows)
    csvout("operators.csv", op_rows)
    csvout("pod.csv", pod_rows)
    (HERE / "nodes.json").write_text(json.dumps(nodes_record, indent=2), encoding="utf-8")
    (HERE / "meta.json").write_text(json.dumps(dict(
        seeds=meta_seeds,
        n_elems=len(elems), n_nodes=len(coords), n_free_dofs=len(free_dofs),
        fine_elems=len(elems_f), fine_free_dofs=len(free_dofs_f),
        test_sha256=sha(tests), truth_sha256=sha(truth),
    ), indent=2), encoding="utf-8")

    # Aggregate summary: per seed RMS over 40 tests, then median over 5 seeds
    summary_rows = []
    # POD summary
    pod_l2_s, pod_h1_s = [], []
    for seed in P["training_seeds"]:
        sub = [r for r in pod_rows if r["seed"] == seed]
        pod_l2_s.append(float(np.sqrt(np.mean([r["l2_err"] ** 2 for r in sub]))))
        pod_h1_s.append(float(np.sqrt(np.mean([r["h1_err"] ** 2 for r in sub]))))
    summary_rows.append(dict(
        rank=0, method="pod_full", lambda_med=np.nan, max_card_med=np.nan,
        active_elems_med=len(elems), swaps_med=0.0, swaps_total=0,
        clean_conv=len(pod_rows), clean_total=len(pod_rows),
        noisy_conv=0, noisy_total=0,
        clean_l2_rms_med=float(np.median(pod_l2_s)),
        clean_h1_rms_med=float(np.median(pod_h1_s)),
        clean_l2_max_med=float(np.median([max(r["l2_err"] for r in pod_rows if r["seed"] == s) for s in P["training_seeds"]])),
        noise_shift_rms_med=np.nan, iters_med=float(np.median([r["iters"] for r in pod_rows])),
    ))

    for n in ranks:
        for method in ("standard", "post", "stage", "qdeim", "qdeim_guarded"):
            ops = [r for r in op_rows if r["rank"] == n and r["method"] == method]
            c_rows = [r for r in raw_rows if r["rank"] == n and r["method"] == method and r["noise"] == 0]
            n_rows = [r for r in raw_rows if r["rank"] == n and r["method"] == method and r["noise"] == 1]
            l2_s, h1_s, l2_mx_s, sh_s = [], [], [], []
            for seed in P["training_seeds"]:
                sc = [r for r in c_rows if r["seed"] == seed and r["converged"] == 1]
                sn = [r for r in n_rows if r["seed"] == seed and r["converged"] == 1 and not np.isnan(r["shift_l2"])]
                l2_s.append(float(np.sqrt(np.mean([r["l2_err"] ** 2 for r in sc]))) if sc else np.nan)
                h1_s.append(float(np.sqrt(np.mean([r["h1_err"] ** 2 for r in sc]))) if sc else np.nan)
                l2_mx_s.append(float(max(r["l2_err"] for r in sc)) if sc else np.nan)
                sh_s.append(float(np.sqrt(np.mean([r["shift_l2"] ** 2 for r in sn]))) if sn else np.nan)
            summary_rows.append(dict(
                rank=n, method=method,
                lambda_med=float(np.median([r["lambda_cand"] for r in ops])),
                max_card_med=float(np.median([r["max_cardinal"] for r in ops])),
                active_elems_med=float(np.median([r["active_elems"] for r in ops])),
                swaps_med=float(np.median([r["swaps"] for r in ops])),
                swaps_total=int(sum(r["swaps"] for r in ops)),
                clean_conv=int(sum(r["converged"] for r in c_rows)),
                clean_total=len(c_rows),
                noisy_conv=int(sum(r["converged"] for r in n_rows)),
                noisy_total=len(n_rows),
                clean_l2_rms_med=float(np.nanmedian(l2_s)),
                clean_h1_rms_med=float(np.nanmedian(h1_s)),
                clean_l2_max_med=float(np.nanmedian(l2_mx_s)),
                noise_shift_rms_med=float(np.nanmedian(sh_s)),
                iters_med=float(np.median([r["iters"] for r in c_rows if r["converged"] == 1])),
            ))
    csvout("summary.csv", summary_rows)
    print("\n=== SUMMARY ===")
    for r in summary_rows:
        print(f"n={r['rank']:2d} {r['method']:14s} | Lam={r['lambda_med']:6.2f} | actE={r['active_elems_med']:5.1f} | "
              f"sw(tot)={r['swaps_total']:3d} | conv={r['clean_conv']}/{r['clean_total']},{r['noisy_conv']}/{r['noisy_total']} | "
              f"L2={r['clean_l2_rms_med']:.3e} | H1={r['clean_h1_rms_med']:.3e} | maxL2={r['clean_l2_max_med']:.3e} | "
              f"shift={r['noise_shift_rms_med']:.3e}")


if __name__ == "__main__":
    main()
