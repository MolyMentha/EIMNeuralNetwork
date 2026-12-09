"""Full-domain Ritz readout of frozen boundary-conforming L-shape features.

No FEM reference participates in quadrature, rank selection, or the load.
The solve factors the weighted gradient matrix directly, without forming
or diagonalizing a normal-equation matrix. Truncation acts on gradient
singular values, not on eigenvalues of a formed stiffness matrix.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

import iclr_unified_lshape_common as common


def gauss_lshape(order=48, *, device=None, dtype=torch.float64):
    """Product Gauss--Legendre over the three open unit squares of Ω.

    Ω=(-1,1)^2\\([0,1]x[-1,0]). Interfaces have zero measure. There is
    deliberately no radius cutout near the re-entrant corner.
    """
    if int(order) != order or order < 1:
        raise ValueError("Gauss order must be a positive integer")
    abscissae, weights = np.polynomial.legendre.leggauss(int(order))
    unit = (abscissae + 1) / 2
    weight = weights / 2
    x, y = np.meshgrid(unit, unit, indexing="ij")
    local = np.column_stack([x.ravel(), y.ravel()])
    points = np.concatenate([local + [-1, -1], local + [-1, 0], local + [0, 0]])
    total_weights = np.tile(np.outer(weight, weight).ravel(), 3)
    device = common.DEVICE if device is None else torch.device(device)
    return (torch.as_tensor(points, device=device, dtype=dtype),
            torch.as_tensor(total_weights, device=device, dtype=dtype))


def rational_basis_value_gradient(problem, points, theta):
    """Real interleaved value/gradient columns, with autograd to poles intact."""
    phi, phix, phiy, _ = common.boundary_terms(problem, points)
    theta = theta.to(device=points.device, dtype=points.dtype)
    px = theta[:, 0] + 1j * theta[:, 1]
    py = theta[:, 2] + 1j * theta[:, 3]
    ax, ay = px[None, :] - points[:, 0:1], py[None, :] - points[:, 1:2]
    kernel = 1 / (ax * ay)
    value = phi[:, None] * kernel
    gx = phix[:, None] * kernel + phi[:, None] * kernel / ax
    gy = phiy[:, None] * kernel + phi[:, None] * kernel / ay

    def real_columns(z):
        return torch.stack([z.real, z.imag], dim=-1).reshape(len(points), -1)

    return real_columns(value), real_columns(gx), real_columns(gy)


@dataclass
class RitzFactor:
    """Column-scaled weighted-gradient SVD, reusable across right-hand sides."""

    gradient_factor: common.ScaledLSQFactor
    values: torch.Tensor | None = None
    weights: torch.Tensor | None = None

    @property
    def transform(self):
        """T maps orthonormal energy coordinates to raw real coefficients."""
        factor = self.gradient_factor
        v = factor.vh[factor.retained, :].mH
        singular = factor.singular_values[factor.retained]
        return (v / singular[None, :]) / factor.scale[:, None]

    @property
    def singular_values(self):
        return self.gradient_factor.singular_values

    @property
    def retainedRank(self):
        return int(self.gradient_factor.retained.sum().item())

    def solve_load(self, load):
        factor = self.gradient_factor
        if load.ndim not in (1, 2) or load.shape[0] != len(factor.scale):
            raise ValueError("load must have shape [n_columns] or [n_columns,n_rhs]")
        vector = load.ndim == 1
        load = load[:, None] if vector else load
        load = load.to(device=factor.vh.device, dtype=factor.vh.dtype)
        transform = self.transform
        coefficients = transform @ (transform.mH @ load)
        return coefficients[:, 0] if vector else coefficients

    def solve(self, load):
        return self.solve_load(load)

    def solve_rhs(self, values, weights=None, rhs=None):
        """Accept (values, weights, rhs), or (rhs) for a bound factor."""
        if rhs is None and weights is None:
            rhs = values
            values, weights = self.values, self.weights
            if values is None or weights is None:
                raise ValueError("single-argument solve_rhs requires factor_ritz_from_matrices")
        if rhs.ndim not in (1, 2) or rhs.shape[0] != len(weights):
            raise ValueError("rhs must have shape [quadrature_points] or [points,n_rhs]")
        weighted_rhs = weights * rhs if rhs.ndim == 1 else weights[:, None] * rhs
        return self.solve_load(values.mH @ weighted_rhs)

    def diagnostics(self):
        result = self.gradient_factor.diagnostics()
        result["solver"] = "column_scaled_weighted_gradient_svd_ritz"
        result["gradientRows"] = result.pop("n_rows")
        result["retainedRank"] = result["rank"]
        return result


def factor_ritz_from_gradients(gx, gy, weights, *, rcond=1e-10):
    if gx.ndim != 2 or gy.shape != gx.shape or len(weights) != gx.shape[0]:
        raise ValueError("gradient columns and quadrature weights do not match")
    if weights.ndim != 1 or not bool((weights > 0).all()):
        raise ValueError("quadrature weights must be positive")
    root_weights = torch.sqrt(weights)[:, None]
    weighted = torch.cat([root_weights * gx, root_weights * gy], dim=0)
    return RitzFactor(common.factor_scaled_lsq(weighted, rcond))


def factor_ritz_from_matrices(values, gx, gy, weights, *, rcond=1e-10):
    """Bind values/weights to a reusable gradient-SVD factor and transform."""
    factor = factor_ritz_from_gradients(gx, gy, weights, rcond=rcond)
    factor.values, factor.weights = values, weights
    return factor


def ritz_diagnostics(values, gx, gy, weights, rhs, coefficients):
    """Energy and first variation on the supplied (possibly independent) rule."""
    if coefficients.ndim != 1 or rhs.ndim != 1:
        raise ValueError("energy diagnostics currently require a single field")
    u, ux, uy = values @ coefficients, gx @ coefficients, gy @ coefficients
    semi_squared = torch.sum(weights * (ux.square() + uy.square()))
    l2_squared = torch.sum(weights * u.square())
    load_work = torch.sum(weights * rhs * u)
    load = values.T @ (weights * rhs)
    residual = gx.T @ (weights * ux) + gy.T @ (weights * uy) - load
    gradient_scale = torch.sqrt(torch.sum(weights[:, None] * (gx.square() + gy.square()), dim=0))
    gradient_scale = torch.where(gradient_scale > 0, gradient_scale, torch.ones_like(gradient_scale))
    residual_norm = torch.linalg.vector_norm(residual / gradient_scale)
    load_norm = torch.linalg.vector_norm(load / gradient_scale)
    return dict(
        energy=float((.5 * semi_squared - load_work).detach()),
        H1SemiSquared=float(semi_squared.detach()),
        L2Squared=float(l2_squared.detach()),
        loadWork=float(load_work.detach()),
        rawLoadMismatch=float(torch.linalg.vector_norm(residual).detach()),
        normalizedStationarity=float((residual_norm / load_norm).detach()) if load_norm > 0 else float("nan"),
    )


def solve_ritz_from_matrices(values, gx, gy, weights, rhs, *, rcond=1e-10):
    factor = factor_ritz_from_gradients(gx, gy, weights, rcond=rcond)
    coefficients = factor.solve_rhs(values, weights, rhs)
    diagnostics = factor.diagnostics()
    if coefficients.ndim == 1:
        diagnostics.update(ritz_diagnostics(values, gx, gy, weights, rhs, coefficients))
    return coefficients, diagnostics


def fit_ritz(problem, theta, *, quadrature_order=48, rcond=1e-10, rhs_function=None):
    points, weights = gauss_lshape(quadrature_order, device=theta.device, dtype=theta.dtype)
    values, gx, gy = rational_basis_value_gradient(problem, points, theta)
    rhs = problem.rhs(points) if rhs_function is None else rhs_function(points)
    coefficients, diagnostics = solve_ritz_from_matrices(values, gx, gy, weights, rhs, rcond=rcond)
    diagnostics.update(quadratureOrder=quadrature_order, nQuadraturePoints=len(points))
    return coefficients, diagnostics


def energy_diagnostics(problem, theta, coefficients, *, quadrature_order=64, rhs_function=None):
    points, weights = gauss_lshape(quadrature_order, device=theta.device, dtype=theta.dtype)
    values, gx, gy = rational_basis_value_gradient(problem, points, theta)
    rhs = problem.rhs(points) if rhs_function is None else rhs_function(points)
    result = ritz_diagnostics(values, gx, gy, weights, rhs, coefficients)
    result.update(quadratureOrder=quadrature_order, nQuadraturePoints=len(points))
    return result


def field_value_gradient(problem, points, theta, coefficients):
    return common.rational_solution_value_gradient(problem, points, theta, coefficients)
