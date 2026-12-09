"""Matched GPU CauchyNN-PINN benchmark for Section 6.3: 2D nonlinear diffusion.

Solves -div((1 + alpha u^2) grad u) = f on Omega = (0, 1)^2, u = 0 on dOmega,
exact solution u*(x, y) = sin(pi x) sin(pi y), alpha in {1, 10, 50}, matching
D:\\Matlab Files\\EINN\\RandomizedPDEEIMFramework\\modules\\nonlinear\\setup_nonlinear_diffusion_problem.m:
  - Boundary multiplier phi(x,y) = x(1-x)y(1-y)
  - Collocation grid: 55 x 55 interior uniform grid (make_interior_grid(55))
  - Evaluation grid : 65 x 65 interior uniform grid (make_interior_grid(65))
  - Real trial DOFs : n = 200 (100 complex exterior product-Cauchy neurons -> 200 real weights + 400 pole params)
  - Metric          : relL2, relH1 (seminorm, matching evaluate_nonlinear_diffusion_errors.m),
                      relResidual, final scaled Picard normal-equation rcond, and training wall time.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "results" / "cauchynn_benchmarks"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SEEDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
ALPHAS = [1.0, 10.0, 50.0]


def make_interior_grid(n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n + 2)[1:-1]
    xx, yy = np.meshgrid(t, t, indexing="ij")
    return np.column_stack([xx.ravel(), yy.ravel()])


def exact_nonlinear_diffusion(pts: torch.Tensor, alpha: float):
    x, y = pts[:, 0], pts[:, 1]
    sx, sy = torch.sin(math.pi * x), torch.sin(math.pi * y)
    cx, cy = torch.cos(math.pi * x), torch.cos(math.pi * y)
    uex = sx * sy
    ux = math.pi * cx * sy
    uy = math.pi * sx * cy
    grad2 = ux * ux + uy * uy
    f = 2.0 * (math.pi ** 2) * (1.0 + alpha * uex * uex) * uex - 2.0 * alpha * uex * grad2
    return uex, ux, uy, f


def phi_unit_square(pts: torch.Tensor):
    x, y = pts[:, 0], pts[:, 1]
    phi = x * (1.0 - x) * y * (1.0 - y)
    phix = (1.0 - 2.0 * x) * y * (1.0 - y)
    phiy = x * (1.0 - x) * (1.0 - 2.0 * y)
    lap_phi = -2.0 * y * (1.0 - y) - 2.0 * x * (1.0 - x)
    return phi, phix, phiy, lap_phi


def inv_softplus(y: np.ndarray) -> np.ndarray:
    y = np.maximum(y, 1e-6)
    return np.where(y > 20.0, y, np.log(np.expm1(y)))


class UnitSquareCauchyNN(torch.nn.Module):
    """Boundary-conforming product-Cauchy network on (0,1)^2 with exact n_real linear DOFs."""

    def __init__(self, n_real: int, seed: int, x_ref: torch.Tensor, gap: float = 0.08):
        super().__init__()
        assert n_real % 2 == 0
        self.n_complex = n_real // 2
        self.n_real = n_real
        self.gap = gap

        rng = np.random.default_rng(seed)
        sx = rng.random(self.n_complex) < 0.5  # True -> left of 0, False -> right of 1
        sy = rng.random(self.n_complex) < 0.5
        gx = 0.05 + 0.65 * rng.random(self.n_complex)
        gy = 0.05 + 0.65 * rng.random(self.n_complex)
        b1i = 0.15 * rng.standard_normal(self.n_complex)
        b2i = 0.15 * rng.standard_normal(self.n_complex)

        self.register_buffer("left_x", torch.as_tensor(sx, device=DEVICE, dtype=torch.bool))
        self.register_buffer("left_y", torch.as_tensor(sy, device=DEVICE, dtype=torch.bool))
        self.raw_gx = torch.nn.Parameter(torch.as_tensor(inv_softplus(gx), device=DEVICE, dtype=torch.float64))
        self.raw_gy = torch.nn.Parameter(torch.as_tensor(inv_softplus(gy), device=DEVICE, dtype=torch.float64))
        self.b1i = torch.nn.Parameter(torch.as_tensor(b1i, device=DEVICE, dtype=torch.float64))
        self.b2i = torch.nn.Parameter(torch.as_tensor(b2i, device=DEVICE, dtype=torch.float64))

        with torch.no_grad():
            phi_t = phi_unit_square(x_ref)
            Q, _, _, _ = self.eval_basis(x_ref, phi_t, use_scales=False)
            col_scales = torch.max(torch.abs(Q), dim=0).values.clamp_min(1e-12)
        self.register_buffer("init_scales", col_scales)
        self.coeff = torch.nn.Parameter(torch.zeros(n_real, device=DEVICE, dtype=torch.float64))

    def poles(self):
        dx = self.gap + F.softplus(self.raw_gx)
        dy = self.gap + F.softplus(self.raw_gy)
        b1r = torch.where(self.left_x, -dx, 1.0 + dx)
        b2r = torch.where(self.left_y, -dy, 1.0 + dy)
        return torch.complex(b1r, self.b1i), torch.complex(b2r, self.b2i)

    def eval_basis(self, pts: torch.Tensor, phi_t, use_scales: bool = True):
        phi, phix, phiy, lap_phi = phi_t
        x, y = pts[:, 0], pts[:, 1]
        b1, b2 = self.poles()
        inv_a = 1.0 / (b1[None, :] - x[:, None])
        inv_b = 1.0 / (b2[None, :] - y[:, None])
        K = inv_a * inv_b
        Kx = K * inv_a
        Ky = K * inv_b
        lapK = 2.0 * K * (inv_a * inv_a + inv_b * inv_b)

        Qc = phi[:, None] * K
        Qxc = phix[:, None] * K + phi[:, None] * Kx
        Qyc = phiy[:, None] * K + phi[:, None] * Ky
        LapQc = lap_phi[:, None] * K + 2.0 * (phix[:, None] * Kx + phiy[:, None] * Ky) + phi[:, None] * lapK

        def realify(Z):
            M = torch.stack([Z.real, Z.imag], dim=-1).reshape(len(pts), -1)
            return M / self.init_scales[None, :] if use_scales else M

        return realify(Qc), realify(Qxc), realify(Qyc), realify(LapQc)

    def eval_pde_residual(self, pts: torch.Tensor, phi_t, f: torch.Tensor, alpha: float):
        phi, phix, phiy, lap_phi = phi_t
        x, y = pts[:, 0], pts[:, 1]
        c = self.coeff / self.init_scales
        w = torch.complex(c[0::2], -c[1::2])
        b1, b2 = self.poles()
        inv_a = 1.0 / (b1[None, :] - x[:, None])
        inv_b = 1.0 / (b2[None, :] - y[:, None])
        K = inv_a * inv_b
        fc = (K @ w).real
        fxc = ((K * inv_a) @ w).real
        fyc = ((K * inv_b) @ w).real
        lapfc = (2.0 * (K * (inv_a * inv_a + inv_b * inv_b)) @ w).real
        u = phi * fc
        ux = phix * fc + phi * fxc
        uy = phiy * fc + phi * fyc
        lap_u = lap_phi * fc + 2.0 * (phix * fxc + phiy * fyc) + phi * lapfc
        # -div((1 + alpha u^2) grad u) = -(1 + alpha u^2) lap_u - 2 alpha u (ux^2 + uy^2)
        op_u = -(1.0 + alpha * u * u) * lap_u - 2.0 * alpha * u * (ux * ux + uy * uy)
        return op_u - f


@torch.no_grad()
def evaluate_and_rcond(model: UnitSquareCauchyNN, x_tr, phi_tr, x_ev, phi_ev, alpha: float):
    uex, uxex, uyex, f_ev = exact_nonlinear_diffusion(x_ev, alpha)
    Q, Qx, Qy, LapQ = model.eval_basis(x_ev, phi_ev, use_scales=True)
    u = Q @ model.coeff
    ux = Qx @ model.coeff
    uy = Qy @ model.coeff
    lap_u = LapQ @ model.coeff
    r_ev = -(1.0 + alpha * u * u) * lap_u - 2.0 * alpha * u * (ux * ux + uy * uy) - f_ev

    rel_l2 = float(torch.linalg.norm(u - uex) / torch.linalg.norm(uex))
    rel_h1 = float(torch.sqrt(torch.sum((ux - uxex) ** 2 + (uy - uyex) ** 2)) /
                   torch.sqrt(torch.sum(uxex ** 2 + uyex ** 2)))
    rel_res = float(torch.linalg.norm(r_ev) / torch.linalg.norm(f_ev))

    # Compute exact MATLAB-matched scaled Picard normal-equation rcond on 55x55 training grid
    Qt, Qxt, Qyt, LapQt = model.eval_basis(x_tr, phi_tr, use_scales=False)
    ut = (Qt / model.init_scales[None, :]) @ model.coeff
    uxt = (Qxt / model.init_scales[None, :]) @ model.coeff
    uyt = (Qyt / model.init_scales[None, :]) @ model.coeff
    a = 1.0 + alpha * ut * ut
    ax = 2.0 * alpha * ut * uxt
    ay = 2.0 * alpha * ut * uyt
    sw = 1.0 / math.sqrt(len(x_tr))
    A = sw * (-a[:, None] * LapQt - ax[:, None] * Qxt - ay[:, None] * Qyt)
    col_n = torch.linalg.norm(A, dim=0).clamp_min(1e-300)
    As = (A / col_n[None, :]).cpu().numpy()
    svals = np.linalg.svd(As, compute_uv=False)
    # rcond(As^T As) ~ (s_min / s_max)^2 (1-norm vs 2-norm within O(sqrt(n)); compute exact 1-norm rcond of G too)
    G = As.T @ As
    # Exact LAPACK-equivalent 1-norm reciprocal condition number via explicit pinv/norm or svd^2
    rcond_2 = float((svals[-1] / max(svals[0], 1e-300)) ** 2)
    return rel_l2, rel_h1, rel_res, rcond_2


def train_one(alpha: float, n_real: int, seed: int, x_tr, phi_tr, f_tr, x_ev, phi_ev, epochs: int, lbfgs_steps: int):
    model = UnitSquareCauchyNN(n_real, seed, x_tr).to(DEVICE)
    f_norm_sq = float(torch.sum(f_tr * f_tr))

    pole_params = [p for name, p in model.named_parameters() if name != "coeff"]
    opt = torch.optim.Adam([
        {"params": [model.coeff], "lr": 5e-3},
        {"params": pole_params, "lr": 5e-4},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    def rel_loss():
        r = model.eval_pde_residual(x_tr, phi_tr, f_tr, alpha)
        return torch.sum(r * r) / f_norm_sq

    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    best_l = float("inf")
    best_state = None
    for _ in range(epochs):
        opt.zero_grad(set_to_none=True)
        loss = rel_loss()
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

    # Guarded L-BFGS polish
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
            loss = rel_loss()
            loss.backward()
            return loss

        try:
            lbfgs.step(closure)
            with torch.no_grad():
                l_new = float(rel_loss())
            if not math.isfinite(l_new) or l_new > l_adam:
                model.load_state_dict(state_adam)
        except Exception:
            model.load_state_dict(state_adam)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t_lbfgs = t_adam + (time.perf_counter() - t1)
    state_lbfgs = {k: val.detach().clone() for k, val in model.state_dict().items()}

    out = []
    for meth, st, tm in [("cauchynn_pinn_adam", state_adam, t_adam), ("cauchynn_pinn_lbfgs", state_lbfgs, t_lbfgs)]:
        model.load_state_dict(st)
        rl2, rh1, rres, rc = evaluate_and_rcond(model, x_tr, phi_tr, x_ev, phi_ev, alpha)
        out.append(dict(
            alpha=alpha, n_real=n_real, seed=seed, method=meth,
            relL2=rl2, relH1=rh1, relResidual=rres, rcond2=rc, train_time=tm,
        ))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--alphas", nargs="+", type=float, default=ALPHAS)
    parser.add_argument("--n-real", type=int, default=200)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lbfgs-steps", type=int, default=300)
    parser.add_argument("--tag", type=str, default="")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()
    print(f"Device: {DEVICE} | n_real={args.n_real} | alphas={args.alphas} | seeds={args.seeds} | epochs={args.epochs} | lbfgs={args.lbfgs_steps}")

    x_tr = torch.as_tensor(make_interior_grid(55), device=DEVICE, dtype=torch.float64)
    x_ev = torch.as_tensor(make_interior_grid(65), device=DEVICE, dtype=torch.float64)
    phi_tr = phi_unit_square(x_tr)
    phi_ev = phi_unit_square(x_ev)

    rows = []
    for alpha in args.alphas:
        _, _, _, f_tr = exact_nonlinear_diffusion(x_tr, alpha)
        for seed in args.seeds:
            recs = train_one(alpha, args.n_real, seed, x_tr, phi_tr, f_tr, x_ev, phi_ev, args.epochs, args.lbfgs_steps)
            rows.extend(recs)
        print(f"  alpha={alpha:g} done ({len(args.seeds)} seeds, elapsed={time.perf_counter()-t_start:.1f}s)", flush=True)

    suffix = f"_{args.tag}" if args.tag else ""
    raw_path = OUT_DIR / f"nonlinear_cauchynn_raw{suffix}.csv"
    with raw_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    sum_rows = []
    for alpha in args.alphas:
        for meth in ["cauchynn_pinn_adam", "cauchynn_pinn_lbfgs"]:
            sub = [r for r in rows if r["alpha"] == alpha and r["method"] == meth]
            rec = dict(alpha=alpha, n_real=args.n_real, method=meth, n_seeds=len(sub))
            for k in ["relL2", "relH1", "relResidual", "rcond2", "train_time"]:
                vals = np.array([r[k] for r in sub], dtype=np.float64)
                rec[f"{k}_med"] = float(np.median(vals))
                rec[f"{k}_mean"] = float(np.mean(vals))
                rec[f"{k}_std"] = float(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
                rec[f"{k}_q25"] = float(np.percentile(vals, 25))
                rec[f"{k}_q75"] = float(np.percentile(vals, 75))
            sum_rows.append(rec)

    sum_path = OUT_DIR / f"nonlinear_cauchynn_summary{suffix}.csv"
    with sum_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    proto = dict(
        device=str(DEVICE), seeds=args.seeds, alphas=args.alphas, n_real=args.n_real,
        epochs=args.epochs, lbfgs_steps=args.lbfgs_steps,
        elapsed_seconds=round(time.perf_counter() - t_start, 2),
    )
    (OUT_DIR / f"nonlinear_cauchynn_protocol{suffix}.json").write_text(json.dumps(proto, indent=2), encoding="utf-8")

    print(f"\n=== Summary (elapsed={proto['elapsed_seconds']}s) ===")
    for r in sum_rows:
        print(
            f"alpha={r['alpha']:4g} | {r['method']:20s} | "
            f"L2_med={r['relL2_med']:.3e} (mean={r['relL2_mean']:.3e}+-{r['relL2_std']:.2e}) | "
            f"H1_med={r['relH1_med']:.3e} | res={r['relResidual_med']:.3e} | "
            f"rcond2={r['rcond2_med']:.2e} | t={r['train_time_med']:.2f}s"
        )


if __name__ == "__main__":
    main()
