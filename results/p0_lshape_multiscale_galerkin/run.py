"""P0 Benchmark (Pure P2 AFEM Reference): L-shaped Poisson (f=1) Multiscale Ritz-Galerkin.

Evaluates all 10 paired seeds and real dimensions n in {20, 40, 80, 120, 160}
strictly against the independent adaptive P2 AFEM reference (P2AFEMReference.mat:
60,664 adaptive P2 triangles, 121,921 DOFs, exact degree-5 7-point Dunavant
quadrature per triangle — zero rational/analytic truth bias).
"""
from __future__ import annotations

import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.linalg import cho_factor, cho_solve, qr

HERE = Path(__file__).resolve().parent
SCRIPTS_ARCHIVE = HERE.parent.parent / "_archive_unrelated" / "scripts"
sys.path.insert(0, str(SCRIPTS_ARCHIVE))

import iclr_unified_lshape_common as common  # noqa: E402
import iclr_weak_lshape as weak  # noqa: E402
from cauchynn_pde.utils.reference_data import loadmat_any  # noqa: E402


DEVICE = common.DEVICE
PROB = common.LShapePoisson()
P2_REF_PATH = Path(r"D:\Matlab Files\EINN\PoissonAFEM_Lshape\P2AFEMReference.mat")

SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
RANKS = [20, 40, 80, 120, 160]
TAU = 1.05
RCOND_SVD = 1e-13


def load_p2_afem_quadrature():
    """Precompute exact 7-point degree-5 Dunavant quadrature points, weights, and P2 AFEM (u, ux, uy)."""
    d = loadmat_any(str(P2_REF_PATH))
    node = np.asarray(d["node"], dtype=np.float64)
    nodeP2 = np.asarray(d["nodeP2"], dtype=np.float64)
    elem = np.asarray(d["elem"], dtype=np.int64) - 1
    elemP2 = np.asarray(d["elemP2"], dtype=np.int64) - 1
    uh = np.asarray(d["uh"], dtype=np.float64).reshape(-1)
    area = np.asarray(d["area"], dtype=np.float64).reshape(-1)
    stored_energy_norm = float(np.asarray(d["energyUh"]).item())
    rel_estimator = float(np.asarray(d["relEstimator"]).item())

    # Detect local P2 edge midpoint pairs on triangle 0
    v_tri0 = node[elem[0]]
    p_tri0 = nodeP2[elemP2[0]]
    pairs = []
    for j in range(3, 6):
        for a, b in [(0, 1), (1, 2), (2, 0)]:
            if np.allclose(p_tri0[j], 0.5 * (v_tri0[a] + v_tri0[b])):
                pairs.append((a, b))
    assert len(pairs) == 3, f"Failed to detect P2 edge pairs: {pairs}"

    # Barycentric gradients dlambda: (E, 2, 3)
    v0, v1, v2 = node[elem[:, 0]], node[elem[:, 1]], node[elem[:, 2]]
    e0, e1, e2 = v2 - v1, v0 - v2, v1 - v0
    signed_2A = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    dlam = np.zeros((len(elem), 2, 3), dtype=np.float64)
    dlam[:, 0, 0] = -e0[:, 1] / signed_2A
    dlam[:, 1, 0] = e0[:, 0] / signed_2A
    dlam[:, 0, 1] = -e1[:, 1] / signed_2A
    dlam[:, 1, 1] = e1[:, 0] / signed_2A
    dlam[:, 0, 2] = -e2[:, 1] / signed_2A
    dlam[:, 1, 2] = e2[:, 0] / signed_2A

    # 7-point degree-5 Dunavant rule on reference triangle
    a1, b1 = 0.059715871789770, 0.470142064105115
    c1, d1 = 0.797426985353087, 0.101286507323456
    bary = np.array([
        [1 / 3, 1 / 3, 1 / 3],
        [a1, b1, b1], [b1, a1, b1], [b1, b1, a1],
        [c1, d1, d1], [d1, c1, d1], [d1, d1, c1],
    ], dtype=np.float64)
    qw = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3, dtype=np.float64)
    qw = qw / qw.sum()

    u_loc = uh[elemP2]  # (E, 6)
    n_e = len(elem)
    n_q = len(qw)
    xy_all = np.empty((n_q, n_e, 2), dtype=np.float64)
    w_all = np.empty((n_q, n_e), dtype=np.float64)
    u_all = np.empty((n_q, n_e), dtype=np.float64)
    ux_all = np.empty((n_q, n_e), dtype=np.float64)
    uy_all = np.empty((n_q, n_e), dtype=np.float64)

    for q in range(n_q):
        l0, l1, l2 = bary[q]
        lam = [l0, l1, l2]
        xy_all[q] = l0 * v0 + l1 * v1 + l2 * v2
        w_all[q] = area * qw[q]
        N = np.array([
            l0 * (2 * l0 - 1), l1 * (2 * l1 - 1), l2 * (2 * l2 - 1),
            4 * lam[pairs[0][0]] * lam[pairs[0][1]],
            4 * lam[pairs[1][0]] * lam[pairs[1][1]],
            4 * lam[pairs[2][0]] * lam[pairs[2][1]],
        ], dtype=np.float64)
        dN_dl = np.zeros((6, 3), dtype=np.float64)
        for i in range(3):
            dN_dl[i, i] = 4 * lam[i] - 1
        for j, (a, b) in enumerate(pairs):
            dN_dl[3 + j, a] = 4 * lam[b]
            dN_dl[3 + j, b] = 4 * lam[a]
        u_all[q] = u_loc @ N
        c_dl = u_loc @ dN_dl
        ux_all[q] = np.sum(c_dl * dlam[:, 0, :], axis=1)
        uy_all[q] = np.sum(c_dl * dlam[:, 1, :], axis=1)

    xy_flat = xy_all.reshape(-1, 2)
    w_flat = w_all.reshape(-1)
    u_flat = u_all.reshape(-1)
    ux_flat = ux_all.reshape(-1)
    uy_flat = uy_all.reshape(-1)

    ref_h1_sq = float(np.sum(w_flat * (ux_flat**2 + uy_flat**2)))
    ref_l2_sq = float(np.sum(w_flat * u_flat**2))
    assert abs(math.sqrt(ref_h1_sq) - stored_energy_norm) < 1e-12, "P2 AFEM reconstruction mismatch!"

    meta = dict(
        p2_afem_triangles=int(n_e),
        p2_afem_dofs=int(len(uh)),
        p2_afem_quad_points=int(len(w_flat)),
        p2_afem_energy_norm=stored_energy_norm,
        p2_afem_energy=-0.5 * ref_h1_sq,
        p2_afem_rel_estimator=rel_estimator,
        p2_afem_l2_sq=ref_l2_sq,
        p2_afem_h1_sq=ref_h1_sq,
    )
    return xy_flat, w_flat, u_flat, ux_flat, uy_flat, meta


def graded_gauss_lshape(order_inner=10, order_outer=26, n_layers=8, ratio=0.25):
    xi_i, wi_i = np.polynomial.legendre.leggauss(order_inner)
    ti, wi = 0.5 * (xi_i + 1.0), 0.5 * wi_i
    xi_o, wi_o = np.polynomial.legendre.leggauss(order_outer)
    to, wo = 0.5 * (xi_o + 1.0), 0.5 * wi_o
    edges_pos = [0.0] + [ratio**k for k in range(n_layers, 0, -1)] + [1.0]
    edges_neg = [-e for e in reversed(edges_pos)]

    def make_1d(edges):
        pts, wts = [], []
        for a, b in zip(edges[:-1], edges[1:]):
            if (b - a) >= 0.2:
                pts.append(a + (b - a) * to)
                wts.append((b - a) * wo)
            else:
                pts.append(a + (b - a) * ti)
                wts.append((b - a) * wi)
        return np.concatenate(pts), np.concatenate(wts)

    xp, wxp = make_1d(edges_pos)
    xn, wxn = make_1d(edges_neg)
    ap, aw = [], []
    for (xs, wxs), (ys, wys) in [((xp, wxp), (xp, wxp)), ((xn, wxn), (xp, wxp)), ((xn, wxn), (xn, wxn))]:
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        ap.append(np.column_stack([X.ravel(), Y.ravel()]))
        aw.append(np.outer(wxs, wys).ravel())
    return (
        torch.as_tensor(np.concatenate(ap, axis=0), device=DEVICE, dtype=torch.float64),
        torch.as_tensor(np.concatenate(aw, axis=0), device=DEVICE, dtype=torch.float64),
    )


def build_corner_graded_candidates(n_cl=25, n_rad=12, n_ang=15, r_min=2e-4, staggered=False):
    k = np.arange(n_cl)
    cl = 0.5 * (1.0 - np.cos(np.pi * k / (n_cl - 1)))
    u = cl[1:-1]
    ap = []
    for xs, ys in [(u, u), (-u, u), (-u, -u)]:
        X, Y = np.meshgrid(xs, ys, indexing="ij")
        ap.append(np.column_stack([X.ravel(), Y.ravel()]))
    ap.append(np.column_stack([np.zeros_like(u), u]))
    ap.append(np.column_stack([-u, np.zeros_like(u)]))
    rs = np.geomspace(r_min, 0.25, n_rad)
    if staggered:
        rs = np.sqrt(rs[:-1] * rs[1:])
        ths = np.linspace(0.03 * np.pi, 1.47 * np.pi, n_ang)
    else:
        ths = np.linspace(0.05 * np.pi, 1.45 * np.pi, n_ang)
    R, T = np.meshgrid(rs, ths, indexing="ij")
    ap.append(np.column_stack([(R * np.cos(T)).ravel(), (R * np.sin(T)).ravel()]))
    return torch.as_tensor(np.concatenate(ap, axis=0), device=DEVICE, dtype=torch.float64)


def build_dictionary_params(seed: int, regime: str):
    rng = np.random.default_rng(seed)
    if regime == "fixed_sep":
        outer_theta = common._sample_pole_pool(300, PROB.bbox, seed)
        return (torch.as_tensor(outer_theta, device=DEVICE, dtype=torch.float64), None, False)
    if regime == "multiscale_s1":
        outer_theta = common._sample_pole_pool(280, PROB.bbox, seed)
        radii = 10.0 ** rng.uniform(-3.3, 0.0, size=24)
        angles = rng.uniform(-0.40 * np.pi, -0.10 * np.pi, size=24)
        corner_p = radii * np.exp(1j * angles)
        return (
            torch.as_tensor(outer_theta, device=DEVICE, dtype=torch.float64),
            torch.as_tensor(corner_p, device=DEVICE, dtype=torch.complex128),
            True,
        )
    raise ValueError(f"Unknown regime: {regime}")


def eval_pool(points, pc_theta, corner_p, include_s1: bool, col_scales=None):
    phi, phix, phiy, _ = PROB.boundary_factor(points)
    x, y = points[:, 0], points[:, 1]
    z = torch.complex(x, y)
    vl, gxl, gyl = [], [], []
    if include_s1:
        theta = torch.atan2(y, x)
        theta = torch.where(theta < 0, theta + 2.0 * math.pi, theta)
        r = torch.sqrt(x * x + y * y).clamp_min(1e-30)
        chi = (1.0 - x * x) * (1.0 - y * y)
        chix = -2.0 * x * (1.0 - y * y)
        chiy = -2.0 * y * (1.0 - x * x)
        alpha = 2.0 / 3.0
        sv = (r**alpha) * torch.sin(alpha * theta)
        ram1 = r ** (alpha - 1.0)
        sx = alpha * ram1 * torch.sin((alpha - 1.0) * theta)
        sy = alpha * ram1 * torch.cos((alpha - 1.0) * theta)
        vl.append((chi * sv)[:, None])
        gxl.append((chix * sv + chi * sx)[:, None])
        gyl.append((chiy * sv + chi * sy)[:, None])
    if pc_theta is not None and len(pc_theta) > 0:
        vo, gxo, gyo = weak.rational_basis_value_gradient(PROB, points, pc_theta)
        vl.append(vo)
        gxl.append(gxo)
        gyl.append(gyo)
    if corner_p is not None and len(corner_p) > 0:
        inv = 1.0 / (z[:, None] - corner_p[None, :])
        inv2 = inv * inv
        vc = phi[:, None] * inv
        gxc = phix[:, None] * inv - phi[:, None] * inv2
        gyc = phiy[:, None] * inv - 1j * phi[:, None] * inv2
        for arr, lst in [(vc, vl), (gxc, gxl), (gyc, gyl)]:
            lst.append(torch.stack([arr.real, arr.imag], dim=-1).reshape(len(points), -1))
    V = torch.cat(vl, dim=1)
    Gx = torch.cat(gxl, dim=1)
    Gy = torch.cat(gyl, dim=1)
    if col_scales is not None:
        V = V / col_scales[None, :]
        Gx = Gx / col_scales[None, :]
        Gy = Gy / col_scales[None, :]
    return V, Gx, Gy


def point_exchange_gpu(A_sub: torch.Tensor, nodes: list[int], tau: float = TAU, max_swaps: int = 3000):
    nodes = list(nodes)
    B = A_sub[nodes, :]
    H = torch.linalg.solve(B.T, A_sub.T).T
    swaps = 0
    while swaps < max_swaps:
        absH = torch.abs(H)
        flat_idx = int(torch.argmax(absH).item())
        m_star, j_star = divmod(flat_idx, H.shape[1])
        if float(absH[m_star, j_star].item()) <= tau:
            break
        piv = H[m_star, j_star]
        col = H[:, j_star].clone()
        row = H[m_star, :].clone()
        H = H - torch.outer(col, row) / piv
        H[:, j_star] = col / piv
        nodes[j_star] = m_star
        swaps += 1
    B = A_sub[nodes, :]
    H = torch.linalg.solve(B.T, A_sub.T).T
    max_h = float(torch.max(torch.abs(H)).item())
    assert max_h <= tau + 1e-9, f"Guard violated: max|H|={max_h}"
    return nodes, H, swaps


def run_eim_trajectory_gpu(A: torch.Tensor, max_n: int, ranks: list[int], stagewise: bool, tau: float, pin_first: bool):
    selected, nodes = [], []
    cum_swaps = 0
    snaps = {}
    f0 = 0 if pin_first else int(torch.argmax(torch.max(torch.abs(A), dim=0).values).item())
    x0 = int(torch.argmax(torch.abs(A[:, f0])).item())
    selected.append(f0)
    nodes.append(x0)
    H = A[:, [f0]] / A[x0, f0]
    if 1 in ranks:
        snaps[1] = (list(selected), list(nodes), cum_swaps)
    for k in range(2, max_n + 1):
        R = A - H @ A[nodes, :]
        max_r = torch.max(torch.abs(R), dim=0).values
        max_r[selected] = -1.0
        fk = int(torch.argmax(max_r).item())
        xk = int(torch.argmax(torch.abs(R[:, fk])).item())
        selected.append(fk)
        nodes.append(xk)
        if stagewise:
            nodes, H, sw = point_exchange_gpu(A[:, selected], nodes, tau=tau)
            cum_swaps += sw
        else:
            B = A[nodes, :][:, selected]
            H = torch.linalg.solve(B.T, A[:, selected].T).T
        if k in ranks:
            snaps[k] = (list(selected), list(nodes), cum_swaps)
    return snaps


def qdeim_nodes(A_sub_np: np.ndarray) -> list[int]:
    U, _ = np.linalg.qr(A_sub_np, mode="reduced")
    _, _, piv = qr(U.T, pivoting=True)
    return [int(i) for i in piv[:A_sub_np.shape[1]]]


def eval_fields_against_p2_afem(
    coeff_list_full: list[torch.Tensor],
    pc_theta,
    corner_p,
    include_s1: bool,
    scales: torch.Tensor,
    afem_xy: np.ndarray,
    afem_w: np.ndarray,
    afem_u: np.ndarray,
    afem_ux: np.ndarray,
    afem_uy: np.ndarray,
    ref_l2_sq: float,
    ref_h1_sq: float,
    batch_size: int = 32768,
):
    """Evaluate a batch of coefficient vectors (in full dictionary coordinates) against the 60,664-elem P2 AFEM."""
    C = torch.stack(coeff_list_full, dim=1)  # (M_dict, K)
    K = C.shape[1]
    l2_err_sq = np.zeros(K, dtype=np.float64)
    h1_err_sq = np.zeros(K, dtype=np.float64)
    energy_vals = np.zeros(K, dtype=np.float64)

    with torch.no_grad():
        for start in range(0, len(afem_xy), batch_size):
            stop = min(start + batch_size, len(afem_xy))
            pts = torch.as_tensor(afem_xy[start:stop], device=DEVICE, dtype=torch.float64)
            V, Gx, Gy = eval_pool(pts, pc_theta, corner_p, include_s1, col_scales=scales)
            u_p = (V @ C).cpu().numpy()
            ux_p = (Gx @ C).cpu().numpy()
            uy_p = (Gy @ C).cpu().numpy()
            w = afem_w[start:stop, None]
            du = u_p - afem_u[start:stop, None]
            dux = ux_p - afem_ux[start:stop, None]
            duy = uy_p - afem_uy[start:stop, None]
            l2_err_sq += np.sum(w * (du * du), axis=0)
            h1_err_sq += np.sum(w * (dux * dux + duy * duy), axis=0)
            energy_vals += np.sum(w * (0.5 * (ux_p * ux_p + uy_p * uy_p) - u_p), axis=0)

    rel_l2 = np.sqrt(l2_err_sq / ref_l2_sq)
    rel_h1 = np.sqrt(h1_err_sq / ref_h1_sq)
    return rel_l2, rel_h1, energy_vals


def main():
    t0 = time.perf_counter()
    print(f"Device: {DEVICE}")
    afem_xy, afem_w, afem_u, afem_ux, afem_uy, afem_meta = load_p2_afem_quadrature()
    print(
        f"Loaded pure P2 AFEM ref: {afem_meta['p2_afem_triangles']} tris, "
        f"{afem_meta['p2_afem_dofs']} DOFs, {afem_meta['p2_afem_quad_points']} quad pts, "
        f"E_h={afem_meta['p2_afem_energy']:.12f}"
    )

    sigma_pts = build_corner_graded_candidates(n_cl=25, n_rad=12, n_ang=15, r_min=2e-4, staggered=False)
    probe_pts = build_corner_graded_candidates(n_cl=44, n_rad=24, n_ang=29, r_min=1e-4, staggered=True)
    qpts, qwts = graded_gauss_lshape(order_inner=10, order_outer=26, n_layers=8, ratio=0.25)
    rhs_q = PROB.rhs(qpts)
    swq = torch.sqrt(qwts)[:, None]
    sqrt_qwts_1d = torch.sqrt(qwts)

    rows = []
    max_n = max(RANKS)

    for regime in ["fixed_sep", "multiscale_s1"]:
        pin_first = (regime == "multiscale_s1")
        print(f"\n=== Regime: {regime} ===")
        for seed in SEEDS:
            ts = time.perf_counter()
            pc_t, cp_t, inc_s1 = build_dictionary_params(seed, regime)
            V_sig, _, _ = eval_pool(sigma_pts, pc_t, cp_t, inc_s1)
            scales = torch.max(torch.abs(V_sig), dim=0).values.clamp_min(1e-15)
            A_sig_t = V_sig / scales[None, :]
            A_sig_np = A_sig_t.cpu().numpy()
            A_prb_np = eval_pool(probe_pts, pc_t, cp_t, inc_s1, col_scales=scales)[0].cpu().numpy()
            Vq, Gxq, Gyq = eval_pool(qpts, pc_t, cp_t, inc_s1, col_scales=scales)
            n_dict = Vq.shape[1]

            snaps_std = run_eim_trajectory_gpu(A_sig_t, max_n, RANKS, stagewise=False, tau=TAU, pin_first=pin_first)
            snaps_stg = run_eim_trajectory_gpu(A_sig_t, max_n, RANKS, stagewise=True, tau=TAU, pin_first=pin_first)

            rng_rfm = np.random.default_rng(seed + 10000)
            if pin_first:
                rfm_perm = [0] + (1 + rng_rfm.permutation(n_dict - 1)).tolist()
            else:
                rfm_perm = rng_rfm.permutation(n_dict).tolist()

            # Collect all coefficient vectors for this seed to batch-evaluate against P2 AFEM in ONE GPU pass!
            pending_recs = []
            coeff_batch = []  # list of full-length (n_dict,) tensors
            coeff_slots = []  # map (rec_idx, field_key) -> slot_in_batch

            for n in RANKS:
                sel_std, nod_std, _ = snaps_std[n]
                nod_post, _, sw_post = point_exchange_gpu(A_sig_t[:, sel_std], nod_std, tau=TAU)
                nod_qd = qdeim_nodes(A_sig_np[:, sel_std])
                nod_qdg, _, sw_qdg = point_exchange_gpu(A_sig_t[:, sel_std], nod_qd, tau=TAU)
                sel_stg, nod_stg, sw_stg = snaps_stg[n]
                sel_rfm = rfm_perm[:n]

                # Cache raw space solves/QR per distinct trial space (rfm, std, stage)
                space_cache = {}
                for tag, sel in [("rfm", sel_rfm), ("std", sel_std), ("stg", sel_stg)]:
                    idx_t = torch.as_tensor(sel, device=DEVICE, dtype=torch.long)
                    Vs, Gxs, Gys = Vq[:, idx_t], Gxq[:, idx_t], Gyq[:, idx_t]
                    coeffs_svd, diag_tr = weak.solve_ritz_from_matrices(Vs, Gxs, Gys, qwts, rhs_q, rcond=RCOND_SVD)

                    Wgrad_t = torch.cat([swq * Gxs, swq * Gys], dim=0)
                    Wval_t = swq * Vs
                    R_grad = torch.linalg.qr(Wgrad_t, mode="r").R.cpu().numpy()
                    R_val = torch.linalg.qr(Wval_t, mode="r").R.cpu().numpy()
                    s_raw = np.linalg.svd(R_grad, compute_uv=False)
                    cond_Kraw = float((s_raw[0] / max(s_raw[-1], 1e-300)) ** 2)
                    gnorm = np.linalg.norm(R_grad, axis=0)
                    s_jac = np.linalg.svd(R_grad / gnorm[None, :], compute_uv=False)
                    cond_Kjac = float((s_jac[0] / max(s_jac[-1], 1e-300)) ** 2)
                    s_mraw = np.linalg.svd(R_val, compute_uv=False)
                    cond_Mraw = float((s_mraw[0] / max(s_mraw[-1], 1e-300)) ** 2)

                    K_raw = R_grad.T @ R_grad
                    f_raw = (Wval_t.T @ sqrt_qwts_1d).cpu().numpy()
                    try:
                        c_raw = cho_solve(cho_factor(K_raw), f_raw)
                        c_raw_t = torch.as_tensor(c_raw, device=DEVICE, dtype=torch.float64)
                        chol_raw_ok = 1
                    except Exception:
                        c_raw_t = None
                        chol_raw_ok = 0

                    space_cache[tag] = (
                        idx_t, coeffs_svd, diag_tr, R_grad, R_val, f_raw,
                        cond_Kraw, cond_Kjac, cond_Mraw, c_raw_t, chol_raw_ok,
                    )

                for method, tag, sel, nod, sw in [
                    ("rfm", "rfm", sel_rfm, None, 0),
                    ("standard", "std", sel_std, nod_std, 0),
                    ("post", "std", sel_std, nod_post, sw_post),
                    ("stage", "stg", sel_stg, nod_stg, sw_stg),
                    ("qdeim", "std", sel_std, nod_qd, 0),
                    ("qdeim_guarded", "std", sel_std, nod_qdg, sw_qdg),
                ]:
                    (
                        idx_t, coeffs_svd, diag_tr, R_grad, R_val, f_raw,
                        cond_Kraw, cond_Kjac, cond_Mraw, c_raw_t, chol_raw_ok,
                    ) = space_cache[tag]

                    rec = dict(
                        regime=regime,
                        seed=seed,
                        rank=n,
                        method=method,
                        relL2_svd=float("nan"),
                        relH1_svd=float("nan"),
                        relL2_chol_raw=float("nan"),
                        relH1_chol_raw=float("nan"),
                        chol_raw_ok=chol_raw_ok,
                        relL2_chol_card=float("nan"),
                        relH1_chol_card=float("nan"),
                        chol_card_ok=0,
                        retained_rank=int(diag_tr["retainedRank"]),
                        energy_train=float(diag_tr["energy"]),
                        energy_p2afem=float("nan"),
                        energy_diff=float("nan"),
                        lambda_sigma=float("nan"),
                        lambda_probe=float("nan"),
                        max_h_sigma=float("nan"),
                        cond_B=float("nan"),
                        cond_Kraw=cond_Kraw,
                        cond_Kjac=cond_Kjac,
                        cond_Mraw=cond_Mraw,
                        cond_Kcard=float("nan"),
                        cond_Mcard=float("nan"),
                        swaps=int(sw),
                    )
                    rec_idx = len(pending_recs)
                    pending_recs.append(rec)

                    def enqueue(vec_sub: torch.Tensor, key: str):
                        full_c = torch.zeros(n_dict, device=DEVICE, dtype=torch.float64)
                        full_c[idx_t] = vec_sub
                        slot = len(coeff_batch)
                        coeff_batch.append(full_c)
                        coeff_slots.append((rec_idx, key, slot))

                    enqueue(coeffs_svd, "svd")
                    if c_raw_t is not None:
                        enqueue(c_raw_t, "chol_raw")

                    if nod is not None:
                        B = A_sig_np[np.ix_(nod, sel)]
                        rec["cond_B"] = float(np.linalg.cond(B))
                        H_sig = np.linalg.solve(B.T, A_sig_np[:, sel].T).T
                        H_prb = np.linalg.solve(B.T, A_prb_np[:, sel].T).T
                        rec["lambda_sigma"] = float(np.max(np.sum(np.abs(H_sig), axis=1)))
                        rec["lambda_probe"] = float(np.max(np.sum(np.abs(H_prb), axis=1)))
                        rec["max_h_sigma"] = float(np.max(np.abs(H_sig)))

                        R_grad_card = np.linalg.solve(B.T, R_grad.T).T
                        R_val_card = np.linalg.solve(B.T, R_val.T).T
                        s_card = np.linalg.svd(R_grad_card, compute_uv=False)
                        rec["cond_Kcard"] = float((s_card[0] / max(s_card[-1], 1e-300)) ** 2)
                        s_mcard = np.linalg.svd(R_val_card, compute_uv=False)
                        rec["cond_Mcard"] = float((s_mcard[0] / max(s_mcard[-1], 1e-300)) ** 2)

                        K_card = R_grad_card.T @ R_grad_card
                        f_card = np.linalg.solve(B.T, f_raw)
                        try:
                            c_card = cho_solve(cho_factor(K_card), f_card)
                            c_in_raw = np.linalg.solve(B, c_card)
                            enqueue(torch.as_tensor(c_in_raw, device=DEVICE, dtype=torch.float64), "chol_card")
                            rec["chol_card_ok"] = 1
                        except Exception:
                            rec["chol_card_ok"] = 0

            # Single batched GPU pass over all 424,648 P2 AFEM quadrature points!
            rel_l2, rel_h1, e_p2 = eval_fields_against_p2_afem(
                coeff_batch, pc_t, cp_t, inc_s1, scales,
                afem_xy, afem_w, afem_u, afem_ux, afem_uy,
                afem_meta["p2_afem_l2_sq"], afem_meta["p2_afem_h1_sq"],
            )
            for rec_idx, key, slot in coeff_slots:
                rec = pending_recs[rec_idx]
                if key == "svd":
                    rec["relL2_svd"] = float(rel_l2[slot])
                    rec["relH1_svd"] = float(rel_h1[slot])
                    rec["energy_p2afem"] = float(e_p2[slot])
                    rec["energy_diff"] = abs(rec["energy_train"] - rec["energy_p2afem"])
                elif key == "chol_raw":
                    rec["relL2_chol_raw"] = float(rel_l2[slot])
                    rec["relH1_chol_raw"] = float(rel_h1[slot])
                elif key == "chol_card":
                    rec["relL2_chol_card"] = float(rel_l2[slot])
                    rec["relH1_chol_card"] = float(rel_h1[slot])

            rows.extend(pending_recs)
            print(f"  seed {seed} done in {time.perf_counter() - ts:.1f}s")

    # Save raw CSV
    raw_path = HERE / "raw.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Save summary CSV
    metrics = [
        "relL2_svd", "relH1_svd", "relL2_chol_raw", "relH1_chol_raw",
        "relL2_chol_card", "relH1_chol_card", "lambda_sigma", "lambda_probe",
        "cond_B", "cond_Kraw", "cond_Kjac", "cond_Kcard", "cond_Mcard",
        "swaps", "energy_diff", "retained_rank",
    ]
    sum_rows = []
    for regime in ["fixed_sep", "multiscale_s1"]:
        for n in RANKS:
            for method in ["rfm", "standard", "post", "stage", "qdeim", "qdeim_guarded"]:
                sub = [r for r in rows if r["regime"] == regime and r["rank"] == n and r["method"] == method]
                rec = dict(
                    regime=regime,
                    rank=n,
                    method=method,
                    n_seeds=len(sub),
                    chol_raw_ok=sum(r["chol_raw_ok"] for r in sub),
                    chol_card_ok=sum(r["chol_card_ok"] for r in sub),
                )
                for m in metrics:
                    vals = [r[m] for r in sub if not math.isnan(r[m])]
                    if vals:
                        rec[f"{m}_med"] = float(np.median(vals))
                        rec[f"{m}_q25"] = float(np.percentile(vals, 25))
                        rec[f"{m}_q75"] = float(np.percentile(vals, 75))
                    else:
                        rec[f"{m}_med"] = rec[f"{m}_q25"] = rec[f"{m}_q75"] = float("nan")
                sum_rows.append(rec)

    sum_path = HERE / "summary.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    proto = dict(
        problem="L-shaped Poisson -Delta u = 1 on (-1,1)^2 \\ ([0,1]x[-1,0]), u=0 on dOmega",
        reference="Pure adaptive P2 AFEM (P2AFEMReference.mat)",
        seeds=SEEDS,
        ranks=RANKS,
        tau=TAU,
        rcond_svd=RCOND_SVD,
        n_sigma=int(len(sigma_pts)),
        n_probe=int(len(probe_pts)),
        n_quad_train=int(len(qpts)),
        **afem_meta,
        elapsed_seconds=round(time.perf_counter() - t0, 2),
    )
    (HERE / "protocol.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")

    print(f"\nCompleted in {proto['elapsed_seconds']}s against pure P2 AFEM. Summary at n=80,120,160:")
    for regime in ["fixed_sep", "multiscale_s1"]:
        print(f"\n--- {regime} ---")
        for n in [80, 120, 160]:
            print(f"  [n={n}]")
            for r in [x for x in sum_rows if x["regime"] == regime and x["rank"] == n]:
                print(
                    f"    {r['method']:13s} | L2={r['relL2_svd_med']:.3e} |H1|={r['relH1_svd_med']:.3e} "
                    f"| chRaw={r['chol_raw_ok']:2d}/10 chCrd={r['chol_card_ok']:2d}/10 "
                    f"| LamS={r['lambda_sigma_med']:6.2f} LamZ={r['lambda_probe_med']:6.2f} "
                    f"| Kraw={r['cond_Kraw_med']:.2e} Kcard={r['cond_Kcard_med']:.2e} Mcrd={r['cond_Mcard_med']:.2e} "
                    f"| sw={r['swaps_med']:5.1f}"
                )


if __name__ == "__main__":
    main()
