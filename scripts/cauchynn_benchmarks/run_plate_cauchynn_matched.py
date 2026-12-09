"""Matched GPU KM-CauchyNN benchmark for Section 6.4: Perforated Elastic Plate.

Uses the exact Kolosov-Muskhelishvili holomorphic representation, boundary quadrature
(n_side=160, n_hole=240), 5 paired seeds (2028..2032), pole initialization law, and
99,396-DOF P3 AFEM reference from scripts/plate_hole/run_plate_rfm_matched.py.

Jointly optimizes KM coefficients + exterior complex Cauchy poles (constrained outside
Omega_bar with safety margin 0.02) on the column-normalized weighted boundary loss
||W^{1/2}(A(p) c - b)||_2^2 / ||W^{1/2} b||_2^2 via Adam (cosine LR) and guarded L-BFGS.

Outputs:
  results/cauchynn_benchmarks/plate_cauchynn_raw.csv
  results/cauchynn_benchmarks/plate_cauchynn_summary.csv
  results/cauchynn_benchmarks/plate_cauchynn_protocol.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts" / "plate_hole"))
import run_plate_rfm_matched as plate_ref  # noqa: E402

OUT_DIR = REPO / "results" / "cauchynn_benchmarks"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [2028, 2029, 2030, 2031, 2032]
N_LIST = [40, 60, 80, 100]
SAFE = 0.02


def project_poles_exterior(p_re: torch.Tensor, p_im: torch.Tensor, is_hole: torch.Tensor):
    """Smoothly constrain hole poles to |p| <= R - SAFE and outer poles outside [-L-SAFE, L+SAFE]^2."""
    with torch.no_grad():
        # Hole poles: keep inside disk radius R - SAFE
        r = torch.sqrt(p_re * p_re + p_im * p_im).clamp_min(1e-12)
        max_r = plate_ref.R - SAFE
        mask_h = is_hole & (r > max_r)
        if mask_h.any():
            sc = max_r / r[mask_h]
            p_re[mask_h] *= sc
            p_im[mask_h] *= sc

        # Outer poles: keep outside [-L - SAFE, L + SAFE]^2
        lim = plate_ref.L + SAFE
        in_box = (~is_hole) & (torch.abs(p_re) < lim) & (torch.abs(p_im) < lim)
        if in_box.any():
            dx = lim - torch.abs(p_re[in_box])
            dy = lim - torch.abs(p_im[in_box])
            push_x = dx <= dy
            re_sub = p_re[in_box]
            im_sub = p_im[in_box]
            re_sub = torch.where(push_x, torch.where(re_sub >= 0, lim, -lim), re_sub)
            im_sub = torch.where(~push_x, torch.where(im_sub >= 0, lim, -lim), im_sub)
            p_re[in_box] = re_sub
            p_im[in_box] = im_sub


class KMCauchyNN(torch.nn.Module):
    """Holomorphic KM-CauchyNN with fixed backbone + n trainable exterior Cauchy poles."""

    def __init__(self, Ab_np: np.ndarray, init_poles: np.ndarray, bd_t: dict):
        super().__init__()
        self.n_poles = len(init_poles)
        Wsqrt = bd_t["Wsqrt"]

        # Backbone weighted matrix + column norms (fair O(1) conditioning for Adam)
        Ab_w = torch.as_tensor(Ab_np, device=DEVICE, dtype=torch.float64) * Wsqrt[:, None]
        bb_scales = torch.linalg.norm(Ab_w, dim=0).clamp_min(1e-12)
        self.register_buffer("Ab_w_norm", Ab_w / bb_scales[None, :])
        self.register_buffer("bb_scales", bb_scales)

        is_hole = np.abs(init_poles) < plate_ref.R
        self.register_buffer("is_hole", torch.as_tensor(is_hole, device=DEVICE, dtype=torch.bool))
        self.p_re = torch.nn.Parameter(torch.as_tensor(init_poles.real.copy(), device=DEVICE, dtype=torch.float64))
        self.p_im = torch.nn.Parameter(torch.as_tensor(init_poles.imag.copy(), device=DEVICE, dtype=torch.float64))

        with torch.no_grad():
            Ap_w0 = self.assemble_poles_weighted(bd_t)
            p_scales = torch.linalg.norm(Ap_w0, dim=0).clamp_min(1e-12)
        self.register_buffer("p_scales", p_scales)

        self.c_bb = torch.nn.Parameter(torch.zeros(Ab_np.shape[1], device=DEVICE, dtype=torch.float64))
        self.c_p = torch.nn.Parameter(torch.zeros(4 * self.n_poles, device=DEVICE, dtype=torch.float64))

    def assemble_poles_weighted(self, bd_t: dict) -> torch.Tensor:
        zD, zN, nx, ny, Wsqrt = bd_t["zD"], bd_t["zN"], bd_t["nx"], bd_t["ny"], bd_t["Wsqrt"]
        poles = torch.complex(self.p_re, self.p_im)  # (n,)

        dzD = zD[:, None] - poles[None, :]
        invD = 1.0 / dzD
        qD = invD
        dqD = -invD * invD

        dzN = zN[:, None] - poles[None, :]
        invN = 1.0 / dzN
        dqN = -invN * invN
        ddqN = 2.0 * invN * invN * invN

        inv_2mu = 1.0 / (2.0 * plate_ref.MU)
        K = plate_ref.KAPPA
        zcN = torch.conj(zN)[:, None]
        nD, nN, n = len(zD), len(zN), self.n_poles

        # 4 real columns per pole: (phi, 1), (phi, i), (psi, 1), (psi, i)
        # Dirichlet rows (2*nD, n, 4)
        U0 = (K * qD - zD[:, None] * torch.conj(dqD)) * inv_2mu
        U1 = (K * (1j * qD) - zD[:, None] * torch.conj(1j * dqD)) * inv_2mu
        U2 = -torch.conj(qD) * inv_2mu
        U3 = -torch.conj(1j * qD) * inv_2mu

        GD = torch.empty((2 * nD, n, 4), device=DEVICE, dtype=torch.float64)
        for j, U in enumerate([U0, U1, U2, U3]):
            GD[0::2, :, j] = U.real
            GD[1::2, :, j] = U.imag

        # Neumann rows (2*nN, n, 4)
        GN = torch.empty((2 * nN, n, 4), device=DEVICE, dtype=torch.float64)
        nx_c, ny_c = nx[:, None], ny[:, None]
        # phi * 1
        t0 = zcN * ddqN
        sxx, syy, sxy = (2.0 * dqN - t0).real, (2.0 * dqN + t0).real, t0.imag
        GN[0::2, :, 0] = sxx * nx_c + sxy * ny_c
        GN[1::2, :, 0] = sxy * nx_c + syy * ny_c
        # phi * i
        t1 = zcN * (1j * ddqN)
        dq1 = 1j * dqN
        sxx, syy, sxy = (2.0 * dq1 - t1).real, (2.0 * dq1 + t1).real, t1.imag
        GN[0::2, :, 1] = sxx * nx_c + sxy * ny_c
        GN[1::2, :, 1] = sxy * nx_c + syy * ny_c
        # psi * 1
        sxx, syy, sxy = (-dqN).real, dqN.real, dqN.imag
        GN[0::2, :, 2] = sxx * nx_c + sxy * ny_c
        GN[1::2, :, 2] = sxy * nx_c + syy * ny_c
        # psi * i
        sxx, syy, sxy = (-dq1).real, dq1.real, dq1.imag
        GN[0::2, :, 3] = sxx * nx_c + sxy * ny_c
        GN[1::2, :, 3] = sxy * nx_c + syy * ny_c

        G = torch.cat([GD, GN], dim=0).reshape(2 * (nD + nN), 4 * n)
        return Wsqrt[:, None] * G

    def residual_weighted(self, bd_t: dict) -> torch.Tensor:
        zD, zN, nx, ny, Wsqrt = bd_t["zD"], bd_t["zN"], bd_t["nx"], bd_t["ny"], bd_t["Wsqrt"]
        poles = torch.complex(self.p_re, self.p_im)
        c_raw = (self.c_p / self.p_scales).reshape(self.n_poles, 4)
        a_c = torch.complex(c_raw[:, 0], c_raw[:, 1])
        b_c = torch.complex(c_raw[:, 2], c_raw[:, 3])

        invD = 1.0 / (zD[:, None] - poles[None, :])
        invD2 = invD * invD
        phiD = invD @ a_c
        phipD = -(invD2 @ a_c)
        psiD = invD @ b_c
        U_D = (plate_ref.KAPPA * phiD - zD * torch.conj(phipD) - torch.conj(psiD)) / (2.0 * plate_ref.MU)

        invN = 1.0 / (zN[:, None] - poles[None, :])
        invN2 = invN * invN
        invN3 = invN2 * invN
        phipN = -(invN2 @ a_c)
        phippN = 2.0 * (invN3 @ a_c)
        psipN = -(invN2 @ b_c)
        term = torch.conj(zN) * phippN + psipN
        sxx = (2.0 * phipN - term).real
        syy = (2.0 * phipN + term).real
        sxy = term.imag
        tx = sxx * nx + sxy * ny
        ty = sxy * nx + syy * ny

        pred_p = torch.cat([
            torch.stack([U_D.real, U_D.imag], dim=-1).reshape(-1),
            torch.stack([tx, ty], dim=-1).reshape(-1),
        ])
        pred = self.Ab_w_norm @ self.c_bb + Wsqrt * pred_p
        return pred - bd_t["bw"]

    @torch.no_grad()
    def extract_raw_poles_and_coeff(self):
        poles = (self.p_re.cpu().numpy() + 1j * self.p_im.cpu().numpy()).astype(np.complex128)
        c_bb_raw = (self.c_bb / self.bb_scales).cpu().numpy()
        c_p_raw = (self.c_p / self.p_scales).cpu().numpy()
        return poles, np.concatenate([c_bb_raw, c_p_raw])


def train_km_cauchynn(Ab_np, init_poles, bd_t, epochs: int, lbfgs_steps: int):
    model = KMCauchyNN(Ab_np, init_poles, bd_t).to(DEVICE)
    bw_norm_sq = float(torch.sum(bd_t["bw"] ** 2))

    opt = torch.optim.Adam([
        {"params": [model.c_bb, model.c_p], "lr": 1e-2},
        {"params": [model.p_re, model.p_im], "lr": 5e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def loss_fn():
        r = model.residual_weighted(bd_t)
        return torch.sum(r * r) / bw_norm_sq

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_l = float("inf")
    best_state = None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = loss_fn()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        project_poles_exterior(model.p_re, model.p_im, model.is_hole)
        sched.step()
        v = float(loss.detach())
        if math.isfinite(v) and v < best_l:
            best_l = v
            best_state = {k: val.detach().clone() for k, val in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_adam = time.perf_counter() - t0
    state_adam = {k: val.detach().clone() for k, val in model.state_dict().items()}
    l_adam = best_l

    # Guarded L-BFGS polish (only coefficients + poles; project poles safely)
    t1 = time.perf_counter()
    if lbfgs_steps > 0:
        lbfgs = torch.optim.LBFGS(
            model.parameters(),
            lr=1.0,
            max_iter=lbfgs_steps,
            history_size=100,
            tolerance_grad=1e-13,
            tolerance_change=1e-15,
            line_search_fn="strong_wolfe",
        )

        def closure():
            lbfgs.zero_grad(set_to_none=True)
            project_poles_exterior(model.p_re, model.p_im, model.is_hole)
            loss = loss_fn()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            project_poles_exterior(model.p_re, model.p_im, model.is_hole)
            with torch.no_grad():
                l_new = float(loss_fn())
            if not math.isfinite(l_new) or l_new > l_adam:
                model.load_state_dict(state_adam)
        except Exception:
            model.load_state_dict(state_adam)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_lbfgs = t_adam + (time.perf_counter() - t1)
    state_lbfgs = {k: val.detach().clone() for k, val in model.state_dict().items()}
    return model, state_adam, t_adam, state_lbfgs, t_lbfgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--n-list", nargs="+", type=int, default=N_LIST)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=300)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"Device: {DEVICE} | seeds={args.seeds} | n_list={args.n_list} | epochs={args.epochs} | lbfgs={args.lbfgs_steps}")

    ref = plate_ref.load_p3_ref()
    bd = plate_ref.make_boundary(160, 240)
    bd_t = dict(
        zD=torch.as_tensor(bd["zD"], device=DEVICE, dtype=torch.complex128),
        zN=torch.as_tensor(bd["zN"], device=DEVICE, dtype=torch.complex128),
        nx=torch.as_tensor(bd["nx"], device=DEVICE, dtype=torch.float64),
        ny=torch.as_tensor(bd["ny"], device=DEVICE, dtype=torch.float64),
        Wsqrt=torch.as_tensor(bd["Wsqrt"], device=DEVICE, dtype=torch.float64),
        bw=torch.as_tensor(bd["Wsqrt"] * bd["b"], device=DEVICE, dtype=torch.float64),
    )

    bb_cache = {}
    for bb in ("P71_L6", "six_modes"):
        bsp = plate_ref.make_backbone(bb)
        Ab = np.hstack([plate_ref.assemble_block(bd, sp) for sp in bsp])
        Qb, DQb, DDQb = plate_ref.precompute_field_basis(ref["z"], bsp)
        bb_cache[bb] = (bsp, Ab, Qb, DQb, DDQb)

    # Verify our PyTorch pole assembly matches NumPy assemble_block to machine precision
    rng_chk = np.random.default_rng(12345)
    p_chk = plate_ref.sample_poles(rng_chk, 5)
    Ap_np = np.hstack([plate_ref.assemble_block(bd, ("pole", p)) for p in p_chk])
    m_chk = KMCauchyNN(bb_cache["six_modes"][1], p_chk, bd_t).to(DEVICE)
    with torch.no_grad():
        Ap_pt = m_chk.assemble_poles_weighted(bd_t).cpu().numpy()
        m_chk.c_bb.normal_()
        m_chk.c_p.normal_()
        r_fast = m_chk.residual_weighted(bd_t).cpu().numpy()
        r_full = (m_chk.Ab_w_norm @ m_chk.c_bb + (m_chk.assemble_poles_weighted(bd_t) / m_chk.p_scales[None, :]) @ m_chk.c_p - bd_t["bw"]).cpu().numpy()
    diff_asm = np.max(np.abs(Ap_pt - bd["Wsqrt"][:, None] * Ap_np))
    diff_res = np.max(np.abs(r_fast - r_full))
    print(f"[Cross-check PyTorch vs NumPy KM pole assembly] max abs diff = {diff_asm:.2e}, fast residual diff = {diff_res:.2e}")
    assert diff_asm < 1e-12 and diff_res < 1e-12

    rows = []
    configs = [("P71_L6", n) for n in args.n_list] + [("six_modes", max(args.n_list))]
    for bb, n in configs:
        bsp, Ab, Qb, DQb, DDQb = bb_cache[bb]
        for seed in args.seeds:
            rng = np.random.default_rng(seed + 50000)
            init_poles = plate_ref.sample_poles(rng, max(args.n_list))[:n]
            model, sa, ta, sl, tl = train_km_cauchynn(Ab, init_poles, bd_t, args.epochs, args.lbfgs_steps)
            for meth, st, tm in [("km_cauchynn_adam", sa, ta), ("km_cauchynn_lbfgs", sl, tl)]:
                model.load_state_dict(st)
                poles, coeff = model.extract_raw_poles_and_coeff()
                # Compute exact P3 AFEM errors and Aw condition number
                psp = [("pole", p) for p in poles]
                Qp, DQp, DDQp = plate_ref.precompute_field_basis(ref["z"], psp)
                Q_all = np.hstack([Qb, Qp])
                DQ_all = np.hstack([DQb, DQp])
                DDQ_all = np.hstack([DDQb, DDQp])
                err = plate_ref.eval_fields_and_errors_fast(ref, Q_all, DQ_all, DDQ_all, coeff)

                Ap = np.hstack([plate_ref.assemble_block(bd, sp) for sp in psp])
                Aw = bd["Wsqrt"][:, None] * np.hstack([Ab, Ap])
                bw = bd["Wsqrt"] * bd["b"]
                b_tr = float(np.linalg.norm(Aw @ coeff - bw) / np.linalg.norm(bw))
                cond_aw = float("nan")
                if n == max(args.n_list):
                    sv = np.linalg.svd(Aw, compute_uv=False)
                    cond_aw = float(sv[0] / max(sv[-1], 1e-300))

                rows.append(dict(
                    backbone=bb, n=n, scalarModes=len(bsp) + n, seed=seed, method=meth,
                    relL2=err["relL2"], relH1=err["relH1"], relStress=err["relStress"],
                    boundaryTrain=b_tr, condAw=cond_aw, train_time=tm,
                ))
        print(f"  {bb:9s} n={n:3d} done ({len(args.seeds)} seeds, elapsed={time.perf_counter()-t_start:.1f}s)", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    raw_path = OUT_DIR / f"plate_cauchynn_raw{suffix}.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sum_rows = []
    for bb, n in configs:
        for meth in ["km_cauchynn_adam", "km_cauchynn_lbfgs"]:
            sub = [r for r in rows if r["backbone"] == bb and r["n"] == n and r["method"] == meth]
            rec = dict(backbone=bb, n=n, scalarModes=sub[0]["scalarModes"], method=meth, n_seeds=len(sub))
            for k in ["relL2", "relH1", "relStress", "boundaryTrain", "condAw", "train_time"]:
                vals = [r[k] for r in sub if not math.isnan(r[k])]
                rec[f"{k}_med"] = float(np.median(vals)) if vals else float("nan")
            sum_rows.append(rec)

    sum_path = OUT_DIR / f"plate_cauchynn_summary{suffix}.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    proto = dict(
        device=str(DEVICE), seeds=args.seeds, n_list=args.n_list,
        epochs=args.epochs, lbfgs_steps=args.lbfgs_steps,
        elapsed_seconds=round(time.perf_counter() - t_start, 2),
    )
    (OUT_DIR / f"plate_cauchynn_protocol{suffix}.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")

    print(f"\n=== Summary (elapsed={proto['elapsed_seconds']}s) ===")
    for r in sum_rows:
        print(
            f"{r['backbone']:9s} n={r['n']:3d} | {r['method']:18s} | "
            f"e_u={r['relL2_med']:.3e} H1={r['relH1_med']:.3e} e_sig={r['relStress_med']:.3e} "
            f"| bdTr={r['boundaryTrain_med']:.3e} cond={r['condAw_med']:.2e} | t={r['train_time_med']:.2f}s"
        )


if __name__ == "__main__":
    main()
