"""Matched GPU CauchyNN benchmark for Section 6.2: Singular L-shaped Poisson (f=1).

Evaluates 10 paired seeds (101..110) and real trial dimensions n in {20, 40, 80, 120, 160}
strictly against the 121,921-DOF pure adaptive P2 AFEM reference (P2AFEMReference.mat),
matching results/p0_lshape_multiscale_galerkin/run.py in every detail:
  - Same R-function boundary factor phi_L (exact homogeneous Dirichlet BC)
  - Same graded composite Gauss-Legendre quadrature (33,708 points) for weak Ritz energy
  - Same 424,648 degree-5 Dunavant P2 AFEM evaluation points
  - Same unit-supremum column normalization on Sigma for K_raw conditioning and Cholesky test

Uses direct real/imag contraction in the forward pass (mathematically identical to full
basis assembly, 4-5x faster on GPU in IEEE float64).

Outputs:
  results/cauchynn_benchmarks/lshape_cauchynn_raw.csv
  results/cauchynn_benchmarks/lshape_cauchynn_summary.csv
  results/cauchynn_benchmarks/lshape_cauchynn_protocol.json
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
import torch.nn.functional as F
from scipy.linalg import cho_factor, cho_solve

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "results" / "p0_lshape_multiscale_galerkin"))
sys.path.insert(0, str(REPO / "_archive_unrelated" / "scripts"))

import run as lshape_ref  # noqa: E402
import iclr_unified_lshape_common as common  # noqa: E402

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROB = lshape_ref.PROB
OUT_DIR = REPO / "results" / "cauchynn_benchmarks"

SEEDS = [101, 102, 103, 104, 105, 106, 107, 108, 109, 110]
RANKS = [20, 40, 80, 120, 160]


def inv_softplus(y: np.ndarray) -> np.ndarray:
    y = np.maximum(y, 1e-6)
    return np.where(y > 20.0, y, np.log(np.expm1(y)))


def s1_value_grad(points: torch.Tensor):
    x, y = points[:, 0], points[:, 1]
    theta = torch.atan2(y, x)
    theta = torch.where(theta < 0, theta + 2.0 * math.pi, theta)
    r = torch.sqrt(x * x + y * y).clamp_min(1e-30)
    chi = (1.0 - x * x) * (1.0 - y * y)
    chix = -2.0 * x * (1.0 - y * y)
    chiy = -2.0 * y * (1.0 - x * x)
    alpha = 2.0 / 3.0
    sv = (r ** alpha) * torch.sin(alpha * theta)
    ram1 = r ** (alpha - 1.0)
    sx = alpha * ram1 * torch.sin((alpha - 1.0) * theta)
    sy = alpha * ram1 * torch.cos((alpha - 1.0) * theta)
    return chi * sv, chix * sv + chi * sx, chiy * sv + chi * sy


class ProductCauchyNet(torch.nn.Module):
    """Boundary-conforming CauchyNN on Omega_L."""

    def __init__(self, n_real: int, regime: str, seed: int, sigma_pts: torch.Tensor):
        super().__init__()
        assert n_real % 2 == 0 and n_real >= 4
        self.n_real = n_real
        self.regime = regime
        self.gap_outer = 0.08
        rng = np.random.default_rng(seed)

        if regime == "fixed_sep":
            self.include_s1 = False
            n_outer = n_real // 2
            n_corner = 0
            self.drop_last_corner_imag = False
        elif regime == "multiscale_s1":
            self.include_s1 = True
            n_corner = max(2, min(24, round(0.10 * n_real / 2)))
            n_outer = (n_real - 2 * n_corner) // 2
            self.drop_last_corner_imag = True
        else:
            raise ValueError(regime)

        self.n_outer = n_outer
        self.n_corner = n_corner

        theta_init = common._sample_pole_pool(n_outer, PROB.bbox, seed)
        sx = np.where(theta_init[:, 0] >= 0.0, 1.0, -1.0)
        sy = np.where(theta_init[:, 2] >= 0.0, 1.0, -1.0)
        gx = np.maximum(np.abs(theta_init[:, 0]) - (1.0 + self.gap_outer), 1e-4)
        gy = np.maximum(np.abs(theta_init[:, 2]) - (1.0 + self.gap_outer), 1e-4)

        self.register_buffer("sx", torch.as_tensor(sx, device=DEVICE, dtype=torch.float64))
        self.register_buffer("sy", torch.as_tensor(sy, device=DEVICE, dtype=torch.float64))
        self.raw_gx = torch.nn.Parameter(torch.as_tensor(inv_softplus(gx), device=DEVICE, dtype=torch.float64))
        self.raw_gy = torch.nn.Parameter(torch.as_tensor(inv_softplus(gy), device=DEVICE, dtype=torch.float64))
        self.b1i = torch.nn.Parameter(torch.as_tensor(theta_init[:, 1].copy(), device=DEVICE, dtype=torch.float64))
        self.b2i = torch.nn.Parameter(torch.as_tensor(theta_init[:, 3].copy(), device=DEVICE, dtype=torch.float64))

        if n_corner > 0:
            radii = 10.0 ** rng.uniform(-3.3, 0.0, size=n_corner)
            angles = rng.uniform(-0.40 * np.pi, -0.10 * np.pi, size=n_corner)
            self.log_rc = torch.nn.Parameter(torch.as_tensor(np.log(radii), device=DEVICE, dtype=torch.float64))
            u_ang = np.clip((angles - (-0.48 * np.pi)) / (0.46 * np.pi), 1e-3, 1.0 - 1e-3)
            self.raw_ang = torch.nn.Parameter(
                torch.as_tensor(np.log(u_ang / (1.0 - u_ang)), device=DEVICE, dtype=torch.float64)
            )

        with torch.no_grad():
            phi_s, phix_s, phiy_s, _ = PROB.boundary_factor(sigma_pts)
            V0, _, _ = self.eval_basis_val_grad(sigma_pts, (phi_s, phix_s, phiy_s), use_scales=False)
            col_scales = torch.max(torch.abs(V0), dim=0).values.clamp_min(1e-12)
        self.register_buffer("init_scales", col_scales)
        self.coeff = torch.nn.Parameter(torch.zeros(n_real, device=DEVICE, dtype=torch.float64))

    def outer_poles(self):
        b1r = self.sx * (1.0 + self.gap_outer + F.softplus(self.raw_gx))
        b2r = self.sy * (1.0 + self.gap_outer + F.softplus(self.raw_gy))
        return torch.complex(b1r, self.b1i), torch.complex(b2r, self.b2i)

    def corner_poles(self):
        r = torch.exp(self.log_rc.clamp(math.log(3e-4), math.log(4.0)))
        ang = -0.48 * math.pi + 0.46 * math.pi * torch.sigmoid(self.raw_ang)
        return torch.polar(r, ang)

    def eval_field_fast(self, x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, phi_t, s1_t=None):
        """Fast direct contraction for (u, ux, uy) without allocating full basis matrices."""
        phi, phix, phiy = phi_t
        c = self.coeff / self.init_scales
        offset = 0

        if self.include_s1:
            sv, sx, sy = s1_t
            c0 = c[0]
            u = c0 * sv
            ux = c0 * sx
            uy = c0 * sy
            offset = 1
        else:
            u = torch.zeros_like(x)
            ux = torch.zeros_like(x)
            uy = torch.zeros_like(x)

        # Outer product-Cauchy poles
        n_o = self.n_outer
        co = c[offset : offset + 2 * n_o]
        w_o = torch.complex(co[0::2], -co[1::2])  # Re(K * conj(w)) = Re(K)*a + Im(K)*b -> Re(K @ w_o)
        offset += 2 * n_o

        b1, b2 = self.outer_poles()
        inv_a = 1.0 / (b1[None, :] - x[:, None])
        inv_b = 1.0 / (b2[None, :] - y[:, None])
        K = inv_a * inv_b
        fc = (K @ w_o).real
        fxc = ((K * inv_a) @ w_o).real
        fyc = ((K * inv_b) @ w_o).real
        u = u + phi * fc
        ux = ux + phix * fc + phi * fxc
        uy = uy + phiy * fc + phi * fyc

        # Fourth-quadrant corner poles
        if self.n_corner > 0:
            n_c = self.n_corner
            cc = c[offset:]
            re_c = cc[0::2]
            if self.drop_last_corner_imag:
                im_c = torch.cat([cc[1::2], torch.zeros(1, device=c.device, dtype=c.dtype)])
            else:
                im_c = cc[1::2]
            w_c = torch.complex(re_c, -im_c)
            cp = self.corner_poles()
            inv = 1.0 / (z[:, None] - cp[None, :])
            inv2 = inv * inv
            gc = (inv @ w_c).real
            # d/dx (1/(z-p)) = -1/(z-p)^2, d/dy (1/(z-p)) = -i/(z-p)^2
            g2 = inv2 @ w_c
            gxc = -g2.real
            gyc = -(1j * g2).real
            u = u + phi * gc
            ux = ux + phix * gc + phi * gxc
            uy = uy + phiy * gc + phi * gyc

        return u, ux, uy

    def eval_laplacian_fast(self, x: torch.Tensor, y: torch.Tensor, phi_full):
        """Fast direct contraction for -Delta u (fixed_sep strong-form PINN)."""
        phi, phix, phiy, lap_phi = phi_full
        c = self.coeff / self.init_scales
        w_o = torch.complex(c[0::2], -c[1::2])
        b1, b2 = self.outer_poles()
        inv_a = 1.0 / (b1[None, :] - x[:, None])
        inv_b = 1.0 / (b2[None, :] - y[:, None])
        K = inv_a * inv_b
        fc = (K @ w_o).real
        fxc = ((K * inv_a) @ w_o).real
        fyc = ((K * inv_b) @ w_o).real
        lapfc = (2.0 * (K * (inv_a * inv_a + inv_b * inv_b)) @ w_o).real
        return -(lap_phi * fc + 2.0 * (phix * fxc + phiy * fyc) + phi * lapfc)

    def eval_basis_val_grad(self, pts: torch.Tensor, phi_tuple=None, use_scales: bool = True):
        if phi_tuple is None:
            phi, phix, phiy, _ = PROB.boundary_factor(pts)
        else:
            phi, phix, phiy = phi_tuple
        x, y = pts[:, 0], pts[:, 1]
        vl, gxl, gyl = [], [], []

        if self.include_s1:
            sv, sx, sy = s1_value_grad(pts)
            vl.append(sv[:, None])
            gxl.append(sx[:, None])
            gyl.append(sy[:, None])

        b1, b2 = self.outer_poles()
        inv_a = 1.0 / (b1[None, :] - x[:, None])
        inv_b = 1.0 / (b2[None, :] - y[:, None])
        K = inv_a * inv_b
        Kx = K * inv_a
        Ky = K * inv_b
        v_o = phi[:, None] * K
        gx_o = phix[:, None] * K + phi[:, None] * Kx
        gy_o = phiy[:, None] * K + phi[:, None] * Ky
        for arr, lst in [(v_o, vl), (gx_o, gxl), (gy_o, gyl)]:
            lst.append(torch.stack([arr.real, arr.imag], dim=-1).reshape(len(pts), -1))

        if self.n_corner > 0:
            cp = self.corner_poles()
            z = torch.complex(x, y)
            inv = 1.0 / (z[:, None] - cp[None, :])
            inv2 = inv * inv
            vc = phi[:, None] * inv
            gxc = phix[:, None] * inv - phi[:, None] * inv2
            gyc = phiy[:, None] * inv - 1j * phi[:, None] * inv2
            n_keep = 2 * self.n_corner - (1 if self.drop_last_corner_imag else 0)
            for arr, lst in [(vc, vl), (gxc, gxl), (gyc, gyl)]:
                mat = torch.stack([arr.real, arr.imag], dim=-1).reshape(len(pts), -1)
                lst.append(mat[:, :n_keep])

        V = torch.cat(vl, dim=1)
        Gx = torch.cat(gxl, dim=1)
        Gy = torch.cat(gyl, dim=1)
        if use_scales:
            V = V / self.init_scales[None, :]
            Gx = Gx / self.init_scales[None, :]
            Gy = Gy / self.init_scales[None, :]
        return V, Gx, Gy


@torch.no_grad()
def evaluate_model_p2_afem(model: ProductCauchyNet, afem_xy, afem_w, afem_u, afem_ux, afem_uy, ref_l2_sq, ref_h1_sq):
    l2_sq = 0.0
    h1_sq = 0.0
    e_val = 0.0
    bs = 65536
    for s in range(0, len(afem_xy), bs):
        e = min(s + bs, len(afem_xy))
        pts = torch.as_tensor(afem_xy[s:e], device=DEVICE, dtype=torch.float64)
        phi, phix, phiy, _ = PROB.boundary_factor(pts)
        s1_t = s1_value_grad(pts) if model.include_s1 else None
        z = torch.complex(pts[:, 0], pts[:, 1]) if model.n_corner > 0 else None
        u_t, ux_t, uy_t = model.eval_field_fast(pts[:, 0], pts[:, 1], z, (phi, phix, phiy), s1_t)
        u, ux, uy = u_t.cpu().numpy(), ux_t.cpu().numpy(), uy_t.cpu().numpy()
        w = afem_w[s:e]
        du = u - afem_u[s:e]
        dux = ux - afem_ux[s:e]
        duy = uy - afem_uy[s:e]
        l2_sq += float(np.sum(w * du * du))
        h1_sq += float(np.sum(w * (dux * dux + duy * duy)))
        e_val += float(np.sum(w * (0.5 * (ux * ux + uy * uy) - u)))
    return math.sqrt(l2_sq / ref_l2_sq), math.sqrt(h1_sq / ref_h1_sq), e_val


@torch.no_grad()
def measure_basis_conditioning(model: ProductCauchyNet, sigma_pts, phi_sig, qpts, phi_q, swq, sqrt_qwts_1d):
    Vs, _, _ = model.eval_basis_val_grad(sigma_pts, phi_sig, use_scales=False)
    col_scales = torch.max(torch.abs(Vs), dim=0).values.clamp_min(1e-15)
    Vq, Gxq, Gyq = model.eval_basis_val_grad(qpts, phi_q, use_scales=False)
    Vq = Vq / col_scales[None, :]
    Gxq = Gxq / col_scales[None, :]
    Gyq = Gyq / col_scales[None, :]
    Wgrad = torch.cat([swq * Gxq, swq * Gyq], dim=0)
    R_grad = torch.linalg.qr(Wgrad, mode="r").R.cpu().numpy()
    svals = np.linalg.svd(R_grad, compute_uv=False)
    cond_Kraw = float((svals[0] / max(svals[-1], 1e-300)) ** 2)
    K_raw = R_grad.T @ R_grad
    f_raw = ((swq * Vq).T @ sqrt_qwts_1d).cpu().numpy()
    try:
        _ = cho_solve(cho_factor(K_raw), f_raw)
        chol_ok = 1
    except Exception:
        chol_ok = 0
    return cond_Kraw, chol_ok


def train_ritz(
    model: ProductCauchyNet,
    qx: torch.Tensor,
    qy: torch.Tensor,
    qz: torch.Tensor,
    phi_q,
    s1_q,
    qwts: torch.Tensor,
    epochs: int = 2000,
    lr_coeff: float = 1e-2,
    lr_poles: float = 1e-3,
    lbfgs_steps: int = 300,
):
    pole_params = [p for name, p in model.named_parameters() if name != "coeff"]
    opt = torch.optim.Adam([
        {"params": [model.coeff], "lr": lr_coeff},
        {"params": pole_params, "lr": lr_poles},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def energy_loss():
        u, ux, uy = model.eval_field_fast(qx, qy, qz, phi_q, s1_q)
        return torch.sum(qwts * (0.5 * (ux * ux + uy * uy) - u))

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_e = float("inf")
    best_state = None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = energy_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        v = float(loss.detach())
        if math.isfinite(v) and v < best_e:
            best_e = v
            best_state = {k: val.detach().clone() for k, val in model.state_dict().items()}
    if best_state is not None:
        model.load_state_dict(best_state)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_adam = time.perf_counter() - t0
    state_adam = {k: val.detach().clone() for k, val in model.state_dict().items()}
    e_adam = best_e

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
            loss = energy_loss()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            with torch.no_grad():
                e_new = float(energy_loss())
            if not math.isfinite(e_new) or e_new > e_adam:
                model.load_state_dict(state_adam)
                e_lbfgs = e_adam
            else:
                e_lbfgs = e_new
        except Exception:
            model.load_state_dict(state_adam)
            e_lbfgs = e_adam
    else:
        e_lbfgs = e_adam
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_lbfgs = t_adam + (time.perf_counter() - t1)
    state_lbfgs = {k: val.detach().clone() for k, val in model.state_dict().items()}
    return state_adam, e_adam, t_adam, state_lbfgs, e_lbfgs, t_lbfgs


def train_pinn(
    model: ProductCauchyNet,
    seed: int,
    n_colloc: int = 4096,
    epochs: int = 2000,
    lr_coeff: float = 5e-3,
    lr_poles: float = 5e-4,
    lbfgs_steps: int = 300,
):
    rng = np.random.default_rng(seed + 777)
    x_np = PROB.sample_interior(n_colloc, rng)
    x_col = torch.as_tensor(x_np, device=DEVICE, dtype=torch.float64)
    cx, cy = x_col[:, 0], x_col[:, 1]
    phi_full = PROB.boundary_factor(x_col)
    pole_params = [p for name, p in model.named_parameters() if name != "coeff"]
    opt = torch.optim.Adam([
        {"params": [model.coeff], "lr": lr_coeff},
        {"params": pole_params, "lr": lr_poles},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def pinn_loss():
        neg_lap_u = model.eval_laplacian_fast(cx, cy, phi_full)
        return torch.mean((neg_lap_u - 1.0) ** 2)

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_l = float("inf")
    best_state = None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = pinn_loss()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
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
            loss = pinn_loss()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            with torch.no_grad():
                l_new = float(pinn_loss())
            if not math.isfinite(l_new) or l_new > l_adam:
                model.load_state_dict(state_adam)
                l_lbfgs = l_adam
            else:
                l_lbfgs = l_new
        except Exception:
            model.load_state_dict(state_adam)
            l_lbfgs = l_adam
    else:
        l_lbfgs = l_adam
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_lbfgs = t_adam + (time.perf_counter() - t1)
    state_lbfgs = {k: val.detach().clone() for k, val in model.state_dict().items()}
    return state_adam, l_adam, t_adam, state_lbfgs, l_lbfgs, t_lbfgs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--ranks", nargs="+", type=int, default=RANKS)
    parser.add_argument("--fixed-ritz-ranks", nargs="+", type=int, default=[160])
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lbfgs-steps", type=int, default=300)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"Device: {DEVICE} | seeds={args.seeds} | ranks={args.ranks} | epochs={args.epochs} | lbfgs={args.lbfgs_steps}")

    afem_xy, afem_w, afem_u, afem_ux, afem_uy, afem_meta = lshape_ref.load_p2_afem_quadrature()
    sigma_pts = lshape_ref.build_corner_graded_candidates(n_cl=25, n_rad=12, n_ang=15, r_min=2e-4, staggered=False)
    phi_sig_full = PROB.boundary_factor(sigma_pts)
    phi_sig = (phi_sig_full[0], phi_sig_full[1], phi_sig_full[2])

    qpts, qwts = lshape_ref.graded_gauss_lshape(order_inner=10, order_outer=26, n_layers=8, ratio=0.25)
    qx, qy = qpts[:, 0], qpts[:, 1]
    qz = torch.complex(qx, qy)
    phi_q_full = PROB.boundary_factor(qpts)
    phi_q = (phi_q_full[0], phi_q_full[1], phi_q_full[2])
    s1_q = s1_value_grad(qpts)
    swq = torch.sqrt(qwts)[:, None]
    sqrt_qwts_1d = torch.sqrt(qwts)

    # Exactness self-check: fast contraction vs full basis assembly (< 1e-14)
    m_chk = ProductCauchyNet(40, "multiscale_s1", 101, sigma_pts).to(DEVICE)
    with torch.no_grad():
        m_chk.coeff.normal_()
        V_c, Gx_c, Gy_c = m_chk.eval_basis_val_grad(qpts[:256], (phi_q[0][:256], phi_q[1][:256], phi_q[2][:256]), True)
        u1, ux1, uy1 = V_c @ m_chk.coeff, Gx_c @ m_chk.coeff, Gy_c @ m_chk.coeff
        u2, ux2, uy2 = m_chk.eval_field_fast(
            qx[:256], qy[:256], qz[:256],
            (phi_q[0][:256], phi_q[1][:256], phi_q[2][:256]),
            (s1_q[0][:256], s1_q[1][:256], s1_q[2][:256]),
        )
        diff = max(float(torch.max(torch.abs(u1 - u2))), float(torch.max(torch.abs(ux1 - ux2))), float(torch.max(torch.abs(uy1 - uy2))))
        print(f"[Cross-check fast contraction vs full basis] max abs diff = {diff:.2e}")
        assert diff < 1e-12

    rows = []
    for n in args.ranks:
        for seed in args.seeds:
            # 1. Strong-form CauchyNN-PINN (fixed_sep)
            m_pinn = ProductCauchyNet(n, "fixed_sep", seed, sigma_pts).to(DEVICE)
            sa, la, ta, sl, ll, tl = train_pinn(m_pinn, seed, epochs=args.epochs, lbfgs_steps=args.lbfgs_steps)
            for meth, st, loss_v, tm in [
                ("cauchynn_pinn_adam", sa, la, ta),
                ("cauchynn_pinn_lbfgs", sl, ll, tl),
            ]:
                m_pinn.load_state_dict(st)
                rl2, rh1, ep2 = evaluate_model_p2_afem(
                    m_pinn, afem_xy, afem_w, afem_u, afem_ux, afem_uy,
                    afem_meta["p2_afem_l2_sq"], afem_meta["p2_afem_h1_sq"],
                )
                cond_k, chol_ok = measure_basis_conditioning(m_pinn, sigma_pts, phi_sig, qpts, phi_q, swq, sqrt_qwts_1d)
                rows.append(dict(
                    regime="fixed_sep", method=meth, rank=n, seed=seed,
                    relL2=rl2, relH1=rh1, energy_p2afem=ep2, train_loss=loss_v,
                    cond_Kraw=cond_k, chol_raw_ok=chol_ok, train_time=tm,
                ))

            # 2. Weak-form CauchyNN-DeepRitz (multiscale_s1 at all ranks; fixed_sep at fixed_ritz_ranks)
            ritz_regimes = ["multiscale_s1"] + (["fixed_sep"] if n in args.fixed_ritz_ranks else [])
            for regime in ritz_regimes:
                m_ritz = ProductCauchyNet(n, regime, seed, sigma_pts).to(DEVICE)
                sa, ea, ta, sl, el, tl = train_ritz(
                    m_ritz, qx, qy, qz, phi_q, s1_q, qwts, epochs=args.epochs, lbfgs_steps=args.lbfgs_steps,
                )
                for meth, st, ev, tm in [
                    ("cauchynn_ritz_adam", sa, ea, ta),
                    ("cauchynn_ritz_lbfgs", sl, el, tl),
                ]:
                    m_ritz.load_state_dict(st)
                    rl2, rh1, ep2 = evaluate_model_p2_afem(
                        m_ritz, afem_xy, afem_w, afem_u, afem_ux, afem_uy,
                        afem_meta["p2_afem_l2_sq"], afem_meta["p2_afem_h1_sq"],
                    )
                    cond_k, chol_ok = measure_basis_conditioning(m_ritz, sigma_pts, phi_sig, qpts, phi_q, swq, sqrt_qwts_1d)
                    rows.append(dict(
                        regime=regime, method=meth, rank=n, seed=seed,
                        relL2=rl2, relH1=rh1, energy_p2afem=ep2, train_loss=ev,
                        cond_Kraw=cond_k, chol_raw_ok=chol_ok, train_time=tm,
                    ))
            print(f"  n={n:3d} seed={seed} done (elapsed={time.perf_counter()-t_start:.1f}s)", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    raw_path = OUT_DIR / f"lshape_cauchynn_raw{suffix}.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sum_rows = []
    combos = sorted({(r["regime"], r["method"], r["rank"]) for r in rows})
    for regime, method, n in combos:
        sub = [r for r in rows if r["regime"] == regime and r["method"] == method and r["rank"] == n]
        rec = dict(
            regime=regime, method=method, rank=n, n_seeds=len(sub),
            chol_raw_ok=sum(r["chol_raw_ok"] for r in sub),
        )
        for k in ["relL2", "relH1", "cond_Kraw", "train_time"]:
            vals = [r[k] for r in sub]
            rec[f"{k}_med"] = float(np.median(vals))
            rec[f"{k}_q25"] = float(np.percentile(vals, 25))
            rec[f"{k}_q75"] = float(np.percentile(vals, 75))
        sum_rows.append(rec)

    sum_path = OUT_DIR / f"lshape_cauchynn_summary{suffix}.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    proto = dict(
        device=str(DEVICE), seeds=args.seeds, ranks=args.ranks,
        epochs=args.epochs, lbfgs_steps=args.lbfgs_steps,
        elapsed_seconds=round(time.perf_counter() - t_start, 2),
        **afem_meta,
    )
    (OUT_DIR / f"lshape_cauchynn_protocol{suffix}.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")

    print(f"\n=== L-Shape Summary (elapsed={proto['elapsed_seconds']}s) ===")
    for r in sum_rows:
        print(
            f"{r['regime']:13s} | {r['method']:20s} | n={r['rank']:3d} | "
            f"L2={r['relL2_med']:.3e} |H1|={r['relH1_med']:.3e} | "
            f"chol={r['chol_raw_ok']:2d}/{r['n_seeds']} Kraw={r['cond_Kraw_med']:.2e} | t={r['train_time_med']:.2f}s"
        )


if __name__ == "__main__":
    main()
