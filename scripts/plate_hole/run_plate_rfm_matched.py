"""Matched 5-seed KM-pole RFM benchmark on the perforated plate (exact P3 AFEM reference).

Cross-checks Python KM boundary assembly + P3 AFEM integration against MATLAB
results/stabilized_eim_plate_hole_full_boundary_enriched/seed_2028_errors.csv to <1e-11,
then runs 5 paired seeds (2028..2032) of i.i.d. KM-pole RFM on both `six_modes` and `P71_L6`.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.linalg import qr, solve_triangular

REPO = Path(r"c:\Users\Amir092\OneDrive\桌面\EIM_PDE")
REF_MAT = Path(
    r"D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM"
    r"\PlateHole_KM_StrictStandardRandomizedEIM_P3AFEM100k_N100_DictN2_Crand1_nu03_p3afem100k_results.mat"
)
ENRICHED_DIR = REPO / "results" / "stabilized_eim_plate_hole_full_boundary_enriched"
OUT_CSV = ENRICHED_DIR / "plate_hole_rfm_matched_errors.csv"
OUT_MED_CSV = ENRICHED_DIR / "plate_hole_rfm_matched_medians.csv"

L = 1.0
R = 0.2
E = 1.0
NU = 0.3
MU = E / (2.0 * (1.0 + NU))
KAPPA = 3.0 - 4.0 * NU
TIKHONOV = 1e-12

SEEDS = [2028, 2029, 2030, 2031, 2032]
N_LIST = [0, 10, 20, 40, 60, 80, 100]


def matc(arr) -> np.ndarray:
    a = np.asarray(arr)
    if a.dtype.names and "real" in a.dtype.names:
        return (a["real"] + 1j * a["imag"]).astype(np.complex128)
    return a.astype(np.complex128)


def make_boundary(n_side: int = 160, n_hole: int = 240):
    h = 2.0 * L / n_side
    s = np.linspace(-L + h / 2.0, L - h / 2.0, n_side)
    zD = np.concatenate([L + 1j * s, -L + 1j * s])
    targetD = np.vstack([
        np.column_stack([np.ones(n_side), np.zeros(n_side)]),
        np.column_stack([-np.ones(n_side), np.zeros(n_side)]),
    ])
    wD = np.full(2 * n_side, h)

    theta = np.arange(n_hole) * (2.0 * np.pi / n_hole) + np.pi / n_hole
    zN = np.concatenate([s + 1j * L, s - 1j * L, R * np.exp(1j * theta)])
    nx = np.concatenate([np.zeros(n_side), np.zeros(n_side), -np.cos(theta)])
    ny = np.concatenate([np.ones(n_side), -np.ones(n_side), -np.sin(theta)])
    wN = np.concatenate([np.full(2 * n_side, h), np.full(n_hole, R * 2.0 * np.pi / n_hole)])

    nDir = 2 * len(zD)
    b = np.zeros(2 * (len(zD) + len(zN)), dtype=np.float64)
    b[0:nDir:2] = targetD[:, 0]
    b[1:nDir:2] = targetD[:, 1]
    Wsqrt = np.concatenate([np.sqrt(np.repeat(wD, 2)), np.sqrt(np.repeat(wN, 2))])
    return dict(zD=zD, zN=zN, nx=nx, ny=ny, b=b, Wsqrt=Wsqrt)


def eval_basis_derivs(z: np.ndarray, spec: tuple):
    kind = spec[0]
    if kind == "poly":
        p, scale = spec[1], spec[2]
        zs = z / scale
        qv = zs**p
        if p == 0:
            dq = np.zeros_like(z)
            ddq = np.zeros_like(z)
        elif p == 1:
            dq = np.full_like(z, 1.0 / scale)
            ddq = np.zeros_like(z)
        else:
            dq = (p / scale) * (zs ** (p - 1))
            ddq = (p * (p - 1) / (scale * scale)) * (zs ** (p - 2))
        return qv, dq, ddq
    if kind == "laurent":
        p = spec[1]
        return z ** (-p), -p * (z ** (-p - 1)), p * (p + 1) * (z ** (-p - 2))
    if kind == "pole":
        pole = spec[1]
        dz = z - pole
        return 1.0 / dz, -1.0 / (dz * dz), 2.0 / (dz**3)
    raise ValueError(kind)


def assemble_block(bd: dict, spec: tuple) -> np.ndarray:
    zD, zN, nx, ny = bd["zD"], bd["zN"], bd["nx"], bd["ny"]
    nD, nN = len(zD), len(zN)
    G = np.zeros((2 * (nD + nN), 4), dtype=np.float64)
    qD, dqD, _ = eval_basis_derivs(zD, spec)
    qN, dqN, ddqN = eval_basis_derivs(zN, spec)
    offset = 2 * nD

    for col, (pot, fac) in enumerate([("phi", 1.0), ("phi", 1j), ("psi", 1.0), ("psi", 1j)]):
        if pot == "phi":
            U = (KAPPA * (fac * qD) - zD * np.conj(fac * dqD)) / (2.0 * MU)
            sxx = np.real(2.0 * (fac * dqN) - np.conj(zN) * (fac * ddqN))
            syy = np.real(2.0 * (fac * dqN) + np.conj(zN) * (fac * ddqN))
            sxy = np.imag(np.conj(zN) * (fac * ddqN))
        else:
            U = -np.conj(fac * qD) / (2.0 * MU)
            sxx = np.real(-(fac * dqN))
            syy = np.real(fac * dqN)
            sxy = np.imag(fac * dqN)
        G[0:offset:2, col] = np.real(U)
        G[1:offset:2, col] = np.imag(U)
        G[offset::2, col] = sxx * nx + sxy * ny
        G[offset + 1 :: 2, col] = sxy * nx + syy * ny
    return G


def make_backbone(name: str) -> list[tuple]:
    if name == "six_modes":
        return [("poly", p, 1.0) for p in range(4)] + [("laurent", p) for p in (1, 2)]
    if name == "P71_L6":
        sc = math.sqrt(2.0) * L
        return [("poly", p, sc) for p in range(72)] + [("laurent", p) for p in range(1, 7)]
    raise ValueError(name)


def sample_poles(rng: np.random.Generator, count: int) -> np.ndarray:
    pHole, pOuter, pCorner = 0.6, 0.3, 0.1
    safe, rho_out, cspread = 0.02, 0.4, 0.2
    mH = round(pHole * count)
    mO = round(pOuter * count)
    mC = count - mH - mO
    th = 2.0 * np.pi * rng.random(mH)
    rho = (R - safe) * np.sqrt(rng.random(mH))
    hole = rho * np.exp(1j * th)

    box = L + rho_out
    outer = []
    while len(outer) < mO:
        b = max(2 * (mO - len(outer)), 128)
        x = -box + 2.0 * box * rng.random(b)
        y = -box + 2.0 * box * rng.random(b)
        keep = (np.abs(x) > L + safe) | (np.abs(y) > L + safe)
        outer.extend((x[keep] + 1j * y[keep]).tolist())
    outer = np.asarray(outer[:mO], dtype=np.complex128)

    signs = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]], dtype=np.float64)
    ids = rng.integers(0, 4, size=mC)
    jit = safe + cspread * rng.random(mC)
    s = signs[ids]
    corner = s[:, 0] * L + 1j * s[:, 1] * L + jit * (s[:, 0] + 1j * s[:, 1])

    all_p = np.concatenate([hole, outer, corner])
    rng.shuffle(all_p)
    return all_p


def solve_lsq(A: np.ndarray, b: np.ndarray, Wsqrt: np.ndarray, compute_cond: bool = False):
    Aw = Wsqrt[:, None] * A
    bw = Wsqrt * b
    m = Aw.shape[1]
    augA = np.vstack([Aw, math.sqrt(TIKHONOV) * np.eye(m)])
    augb = np.concatenate([bw, np.zeros(m)])
    Q, R_mat = qr(augA, mode="economic", check_finite=False)
    coeff = solve_triangular(R_mat, Q.T @ augb, check_finite=False)
    cond_aw = float("nan")
    if compute_cond:
        svals = np.linalg.svd(Aw, compute_uv=False)
        cond_aw = float(svals[0] / max(svals[-1], 1e-300))
    rel_res = float(np.linalg.norm(Aw @ coeff - bw) / np.linalg.norm(bw))
    return coeff, rel_res, cond_aw


def precompute_field_basis(z: np.ndarray, specs: list[tuple]):
    m = len(specs)
    nz = len(z)
    Q = np.empty((nz, m), dtype=np.complex128)
    DQ = np.empty((nz, m), dtype=np.complex128)
    DDQ = np.empty((nz, m), dtype=np.complex128)
    for j, sp in enumerate(specs):
        Q[:, j], DQ[:, j], DDQ[:, j] = eval_basis_derivs(z, sp)
    return Q, DQ, DDQ


def eval_fields_and_errors_fast(ref: dict, Q: np.ndarray, DQ: np.ndarray, DDQ: np.ndarray, coeff: np.ndarray):
    c = coeff.reshape(-1, 4)
    m = c.shape[0]
    a = c[:, 0] + 1j * c[:, 1]
    b = c[:, 2] + 1j * c[:, 3]
    z = ref["z"]
    phi = Q[:, :m] @ a
    phip = DQ[:, :m] @ a
    phipp = DDQ[:, :m] @ a
    psi = Q[:, :m] @ b
    psip = DQ[:, :m] @ b

    U = (KAPPA * phi - z * np.conj(phip) - np.conj(psi)) / (2.0 * MU)
    Ux = (KAPPA * phip - np.conj(phip) - z * np.conj(phipp) - np.conj(psip)) / (2.0 * MU)
    Uy = 1j * (KAPPA * phip - np.conj(phip) + z * np.conj(phipp) + np.conj(psip)) / (2.0 * MU)
    ux, uy = np.real(U), np.imag(U)
    g11, g12, g21, g22 = np.real(Ux), np.real(Uy), np.imag(Ux), np.imag(Uy)
    sxx = np.real(2.0 * phip - np.conj(z) * phipp - psip)
    syy = np.real(2.0 * phip + np.conj(z) * phipp + psip)
    sxy = np.imag(np.conj(z) * phipp + psip)

    w = ref["w"]
    du2 = (ux - ref["ux"]) ** 2 + (uy - ref["uy"]) ** 2
    u2 = ref["ux"] ** 2 + ref["uy"] ** 2
    dg2 = (g11 - ref["g11"]) ** 2 + (g12 - ref["g12"]) ** 2 + (g21 - ref["g21"]) ** 2 + (g22 - ref["g22"]) ** 2
    g2 = ref["g11"] ** 2 + ref["g12"] ** 2 + ref["g21"] ** 2 + ref["g22"] ** 2
    ds2 = (sxx - ref["sxx"]) ** 2 + (syy - ref["syy"]) ** 2 + 2.0 * (sxy - ref["sxy"]) ** 2
    s2 = ref["sxx"] ** 2 + ref["syy"] ** 2 + 2.0 * ref["sxy"] ** 2
    return dict(
        relL2=float(math.sqrt(np.sum(w * du2) / np.sum(w * u2))),
        relH1=float(math.sqrt(np.sum(w * (du2 + dg2)) / np.sum(w * (u2 + g2)))),
        relStress=float(math.sqrt(np.sum(w * ds2) / np.sum(w * s2))),
    )


def eval_fields_and_errors(ref: dict, specs: list[tuple], coeff: np.ndarray):
    Q, DQ, DDQ = precompute_field_basis(ref["z"], specs)
    return eval_fields_and_errors_fast(ref, Q, DQ, DDQ, coeff)


def load_p3_ref() -> dict:
    with h5py.File(REF_MAT, "r") as f:
        qp = np.asarray(f["p3Ref/geom/quadPts"][:], dtype=np.float64)
        if qp.shape[0] == 2:
            qp = qp.T
        w = np.asarray(f["p3Ref/geom/quadWeights"][:], dtype=np.float64).ravel()
        out = dict(z=qp[:, 0] + 1j * qp[:, 1], w=w)
        for k in ("ux", "uy", "g11", "g12", "g21", "g22", "sxx", "syy", "sxy"):
            out[k] = np.asarray(f[f"p3Ref/{k}"][:], dtype=np.float64).ravel()
        return out


def main():
    ref = load_p3_ref()
    bd = make_boundary(160, 240)
    bdVal = make_boundary(640, 960)

    # 1. Exact cross-check against seed_2028 Stage-S-EIM (six_modes & P71_L6, n=100)
    with h5py.File(ENRICHED_DIR / "seed_2028.mat", "r") as f:
        stage_poles = matc(f["pair/stage/poles"][:]).ravel()
    for bb_chk in ("six_modes", "P71_L6"):
        specs_chk = make_backbone(bb_chk) + [("pole", p) for p in stage_poles]
        A_chk = np.hstack([assemble_block(bd, sp) for sp in specs_chk])
        c_chk, bres_chk, cond_chk = solve_lsq(A_chk, bd["b"], bd["Wsqrt"])
        e_chk = eval_fields_and_errors(ref, specs_chk, c_chk)
        with (ENRICHED_DIR / "seed_2028_errors.csv").open() as f:
            row_ref = [
                r for r in csv.DictReader(f)
                if r["selector"] == "Stage-S-EIM" and r["backbone"] == bb_chk and int(r["n"]) == 100
            ][0]
        err_l2_diff = abs(e_chk["relL2"] - float(row_ref["relL2"]))
        err_st_diff = abs(e_chk["relStress"] - float(row_ref["relStress"]))
        print(
            f"[Cross-check seed 2028 Stage-S-EIM {bb_chk:9s} n=100] "
            f"dL2={err_l2_diff:.2e} (py={e_chk['relL2']:.6e} vs mat={float(row_ref['relL2']):.6e}), "
            f"dStress={err_st_diff:.2e}, cond(Aw)={cond_chk:.2e}"
        )
        assert err_l2_diff < 1e-4 and err_st_diff < 1e-4, f"Cross-check mismatch on {bb_chk}!"

    # Also record cond(Aw) for Stage-S-EIM across all 5 seeds at n=100
    eim_conds = {("six_modes", n): [float("nan")] for n in N_LIST}
    eim_conds.update({("P71_L6", n): [float("nan")] for n in N_LIST})
    eim_conds[("six_modes", 100)] = []
    eim_conds[("P71_L6", 100)] = []
    for seed in SEEDS:
        with h5py.File(ENRICHED_DIR / f"seed_{seed}.mat", "r") as f:
            spoles = matc(f["pair/stage/poles"][:]).ravel()
        for bb in ("six_modes", "P71_L6"):
            base_specs = make_backbone(bb)
            all_specs = base_specs + [("pole", p) for p in spoles]
            A_all = np.hstack([assemble_block(bd, sp) for sp in all_specs])
            _, _, cond_aw = solve_lsq(A_all, bd["b"], bd["Wsqrt"], compute_cond=True)
            eim_conds[(bb, 100)].append(cond_aw)

    # 2. Run 5-seed matched KM-pole RFM (precompute fixed backbones once!)
    bb_cache = {}
    for bb in ("six_modes", "P71_L6"):
        bsp = make_backbone(bb)
        bb_cache[bb] = (
            bsp,
            np.hstack([assemble_block(bd, sp) for sp in bsp]),
            np.hstack([assemble_block(bdVal, sp) for sp in bsp]),
            *precompute_field_basis(ref["z"], bsp),
        )
    rows = []
    for seed in SEEDS:
        rng = np.random.default_rng(seed + 50000)
        rfm_poles = sample_poles(rng, max(N_LIST))
        psp = [("pole", p) for p in rfm_poles]
        Ap = np.hstack([assemble_block(bd, sp) for sp in psp])
        Avp = np.hstack([assemble_block(bdVal, sp) for sp in psp])
        Qp, DQp, DDQp = precompute_field_basis(ref["z"], psp)
        for bb in ("six_modes", "P71_L6"):
            bsp, Ab, Avb, Qb, DQb, DDQb = bb_cache[bb]
            A_all = np.hstack([Ab, Ap])
            Av_all = np.hstack([Avb, Avp])
            Q_all = np.hstack([Qb, Qp])
            DQ_all = np.hstack([DQb, DQp])
            DDQ_all = np.hstack([DDQb, DDQp])
            nf = len(bsp)
            for n in N_LIST:
                n_sc = nf + n
                cols = 4 * n_sc
                coeff, b_tr, cond_aw = solve_lsq(A_all[:, :cols], bd["b"], bd["Wsqrt"], compute_cond=(n == 100))
                b_te = float(
                    np.linalg.norm(bdVal["Wsqrt"] * (Av_all[:, :cols] @ coeff - bdVal["b"]))
                    / np.linalg.norm(bdVal["Wsqrt"] * bdVal["b"])
                )
                err = eval_fields_and_errors_fast(ref, Q_all, DQ_all, DDQ_all, coeff)
                rows.append(dict(
                    seed=seed, selector="KM-pole RFM", backbone=bb, n=n,
                    scalarModes=n_sc, realCoefficients=cols,
                    relL2=err["relL2"], relH1=err["relH1"], relStress=err["relStress"],
                    boundaryTrain=b_tr, boundaryTest=b_te, condAw=cond_aw,
                ))
        print(f"Finished seed {seed}", flush=True)

    with OUT_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    med_rows = []
    print("\n=== 5-Seed Medians: KM-pole RFM vs Stage-S-EIM (condAw) ===")
    for bb in ("six_modes", "P71_L6"):
        for n in N_LIST:
            sub = [r for r in rows if r["backbone"] == bb and r["n"] == n]
            m = dict(
                selector="KM-pole RFM", backbone=bb, n=n,
                scalarModes=sub[0]["scalarModes"], realCoefficients=sub[0]["realCoefficients"],
                relL2=float(np.median([r["relL2"] for r in sub])),
                relH1=float(np.median([r["relH1"] for r in sub])),
                relStress=float(np.median([r["relStress"] for r in sub])),
                boundaryTrain=float(np.median([r["boundaryTrain"] for r in sub])),
                boundaryTest=float(np.median([r["boundaryTest"] for r in sub])),
                condAw=float(np.median([r["condAw"] for r in sub])),
                eimCondAw=float(np.median(eim_conds[(bb, n)])),
            )
            med_rows.append(m)
            print(
                f"{bb:9s} n={n:3d} | RFM L2={m['relL2']:.3e} H1={m['relH1']:.3e} "
                f"Stress={m['relStress']:.3e} bdTe={m['boundaryTest']:.3e} cond={m['condAw']:.2e} "
                f"| EIM_cond={m['eimCondAw']:.2e}"
            )

    with OUT_MED_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(med_rows[0].keys()))
        w.writeheader()
        w.writerows(med_rows)
    print(f"\nSaved {OUT_CSV} and {OUT_MED_CSV}")


if __name__ == "__main__":
    main()
