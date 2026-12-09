"""Shared implementation for the ICLR L-shaped Poisson audit.

The routines in this module deliberately keep every frozen-feature method in
one PyTorch/FP64 stack.  The same collocation sampler, R-function multiplier,
strong residual, scaled least-squares readout, and AFEM error functional are
used throughout.  One complex rational atom contributes two real readout
directions; the Fourier baseline is therefore given two real directions per
reported atom.
"""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch


CAUCHY_ROOT = Path(os.environ.get(
    "EIM_CAUCHY_ROOT", os.environ.get("CAUCHY_ROOT", r"D:\Python Files\EIM_CauchyNN_Comparison")
))
if str(CAUCHY_ROOT) not in sys.path:
    sys.path.insert(0, str(CAUCHY_ROOT))

from cauchynn_pde.problems.lshape import LShapePoisson  # noqa: E402
from cauchynn_pde.training.pinn import _sample_pole_pool  # noqa: E402
from cauchynn_pde.utils.reference_data import (  # noqa: E402
    _p1_dlambda,
    _zero_based_index,
    get_lshape_reference,
    loadmat_any,
)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
REAL = torch.float64
COMPLEX = torch.complex128


def synchronize() -> None:
    if DEVICE.type == "cuda":
        torch.cuda.synchronize(DEVICE)


def elapsed(start: float) -> float:
    synchronize()
    return time.perf_counter() - start


def as_tensor(values, *, complex_values: bool = False) -> torch.Tensor:
    dtype = COMPLEX if complex_values else REAL
    return torch.as_tensor(values, dtype=dtype, device=DEVICE)


def boundary_terms(problem: LShapePoisson, points: torch.Tensor):
    return problem.boundary_factor(points)


def _complex_dtype(dtype: torch.dtype) -> torch.dtype:
    return torch.complex128 if dtype == torch.float64 else torch.complex64


def rational_values(
    problem: LShapePoisson, points: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Boundary-conforming complex rational atoms at ``points``."""
    phi = boundary_terms(problem, points)[0]
    theta = theta.to(device=points.device, dtype=points.dtype)
    complex_dtype = _complex_dtype(points.dtype)
    b1 = theta[:, 0].to(complex_dtype) + 1j * theta[:, 1].to(complex_dtype)
    b2 = theta[:, 2].to(complex_dtype) + 1j * theta[:, 3].to(complex_dtype)
    x = points[:, 0].to(complex_dtype)
    y = points[:, 1].to(complex_dtype)
    return phi[:, None] / (
        (b1[None, :] - x[:, None]) * (b2[None, :] - y[:, None])
    )


def rational_design(
    problem: LShapePoisson, points: torch.Tensor, theta: torch.Tensor
) -> torch.Tensor:
    """Strong operator columns ``-Delta(phi Re/Im K)``."""
    phi, phix, phiy, lap_phi = boundary_terms(problem, points)
    theta = theta.to(device=points.device, dtype=points.dtype)
    complex_dtype = _complex_dtype(points.dtype)
    b1 = theta[:, 0].to(complex_dtype) + 1j * theta[:, 1].to(complex_dtype)
    b2 = theta[:, 2].to(complex_dtype) + 1j * theta[:, 3].to(complex_dtype)
    x = points[:, 0].to(complex_dtype)
    y = points[:, 1].to(complex_dtype)
    ax = b1[None, :] - x[:, None]
    ay = b2[None, :] - y[:, None]
    kernel = 1.0 / (ax * ay)
    kernel_x = 1.0 / (ax**2 * ay)
    kernel_y = 1.0 / (ax * ay**2)
    lap_kernel = 2.0 / (ax**3 * ay) + 2.0 / (ax * ay**3)
    complex_column = -(
        lap_phi[:, None] * kernel
        + 2.0 * (phix[:, None] * kernel_x + phiy[:, None] * kernel_y)
        + phi[:, None] * lap_kernel
    )
    matrix = torch.empty(
        (points.shape[0], 2 * theta.shape[0]), dtype=points.dtype, device=points.device
    )
    matrix[:, 0::2] = complex_column.real
    matrix[:, 1::2] = complex_column.imag
    return matrix


def rational_solution_values(
    problem: LShapePoisson,
    points: torch.Tensor,
    theta: torch.Tensor,
    coefficients: torch.Tensor,
) -> torch.Tensor:
    values = rational_values(problem, points, theta)
    matrix = torch.empty(
        (points.shape[0], 2 * theta.shape[0]), dtype=points.dtype, device=points.device
    )
    matrix[:, 0::2] = values.real
    matrix[:, 1::2] = values.imag
    return matrix @ coefficients


def rational_solution_value_gradient(
    problem: LShapePoisson,
    points: torch.Tensor,
    theta: torch.Tensor,
    coefficients: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate a rational span and its two spatial derivatives."""
    phi, phix, phiy, _ = boundary_terms(problem, points)
    theta = theta.to(device=points.device, dtype=points.dtype)
    complex_dtype = _complex_dtype(points.dtype)
    b1 = theta[:, 0].to(complex_dtype) + 1j * theta[:, 1].to(complex_dtype)
    b2 = theta[:, 2].to(complex_dtype) + 1j * theta[:, 3].to(complex_dtype)
    x = points[:, 0].to(complex_dtype)
    y = points[:, 1].to(complex_dtype)
    ax = b1[None, :] - x[:, None]
    ay = b2[None, :] - y[:, None]
    kernel = 1.0 / (ax * ay)
    kernel_x = 1.0 / (ax**2 * ay)
    kernel_y = 1.0 / (ax * ay**2)
    a = coefficients[0::2]
    b = coefficients[1::2]
    field = kernel.real @ a + kernel.imag @ b
    field_x = kernel_x.real @ a + kernel_x.imag @ b
    field_y = kernel_y.real @ a + kernel_y.imag @ b
    # A matrix of readout coefficients evaluates multiple fields together.
    if coefficients.ndim == 2:
        phi, phix, phiy = phi[:, None], phix[:, None], phiy[:, None]
    value = phi * field
    gradient_x = phix * field + phi * field_x
    gradient_y = phiy * field + phi * field_y
    return value, gradient_x, gradient_y


def sample_fourier(n_real: int, seed: int, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(seed)
    omega = as_tensor(scale * rng.standard_normal((n_real, 2)))
    phase = as_tensor(rng.uniform(0.0, 2.0 * np.pi, n_real))
    return omega, phase


def fourier_values(
    problem: LShapePoisson,
    points: torch.Tensor,
    omega: torch.Tensor,
    phase: torch.Tensor,
) -> torch.Tensor:
    phi = boundary_terms(problem, points)[0]
    angle = points @ omega.T + phase[None, :]
    return phi[:, None] * torch.cos(angle)


def fourier_design(
    problem: LShapePoisson,
    points: torch.Tensor,
    omega: torch.Tensor,
    phase: torch.Tensor,
) -> torch.Tensor:
    phi, phix, phiy, lap_phi = boundary_terms(problem, points)
    angle = points @ omega.T + phase[None, :]
    cosine = torch.cos(angle)
    sine = torch.sin(angle)
    gx = -sine * omega[None, :, 0]
    gy = -sine * omega[None, :, 1]
    lap_g = -cosine * torch.sum(omega * omega, dim=1)[None, :]
    return -(
        lap_phi[:, None] * cosine
        + 2.0 * (phix[:, None] * gx + phiy[:, None] * gy)
        + phi[:, None] * lap_g
    )


def _synchronize_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _column_scaled_matrix(matrix: torch.Tensor):
    if matrix.ndim != 2 or min(matrix.shape) == 0:
        raise ValueError("matrix must be a nonempty two-dimensional tensor")
    if not matrix.is_floating_point() and not matrix.is_complex():
        raise TypeError("matrix must have floating-point or complex dtype")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("matrix contains non-finite entries")
    scale = torch.linalg.vector_norm(matrix, dim=0)
    # Keep exact zero columns zero and avoid an absolute floor that destroys
    # invariance under small but representable column scalings.
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    return matrix / scale[None, :], scale


@dataclass
class ScaledLSQFactor:
    """Reusable explicit TSVD of a column-normalized design matrix.

    Truncation and minimum norm apply to the normalized coordinates. This is
    not the minimum coefficient norm in the original, unscaled dictionary.
    The same retained singular subspace is used for every right-hand side.
    """

    u: torch.Tensor
    singular_values: torch.Tensor
    vh: torch.Tensor
    scale: torch.Tensor
    retained: torch.Tensor
    rcond: float
    n_rows: int

    def solve(self, rhs: torch.Tensor) -> torch.Tensor:
        if rhs.ndim not in (1, 2) or rhs.shape[0] != self.n_rows:
            raise ValueError("rhs must have shape [rows] or [rows, n_rhs]")
        rhs = rhs.to(device=self.u.device, dtype=self.u.dtype)
        if not bool(torch.isfinite(rhs).all()):
            raise ValueError("rhs contains non-finite entries")
        vector = rhs.ndim == 1
        target = rhs[:, None] if vector else rhs
        uk = self.u[:, self.retained]
        vk = self.vh[self.retained, :].mH
        sk = self.singular_values[self.retained]
        normalized_coeff = vk @ ((uk.mH @ target) / sk[:, None])
        result = normalized_coeff / self.scale[:, None]
        return result[:, 0] if vector else result

    def diagnostics(self) -> dict:
        rank = int(self.retained.sum().item())
        s = self.singular_values
        smallest = float(s[-1].item())
        condition = float(s[0].item()) / smallest if smallest > 0 else float("inf")
        kept = s[self.retained]
        return {
            "solver": "explicit_scaled_tsvd",
            "rcond": self.rcond,
            "rank": rank,
            "n_rows": self.n_rows,
            "n_columns": int(self.scale.numel()),
            "scaled_condition": condition,
            "retained_condition": float((kept[0] / kept[-1]).item()) if rank else float("inf"),
            "cutoff": self.rcond * float(s[0].item()),
            "singular_values": s.detach().cpu().numpy(),
        }


def factor_scaled_lsq(
    matrix: torch.Tensor, rcond: float | None = 1e-12
) -> ScaledLSQFactor:
    """Factor once for stable solves on either CPU or CUDA, including FP32."""
    scaled, scale = _column_scaled_matrix(matrix)
    if rcond is None:
        rcond = torch.finfo(matrix.real.dtype).eps * max(matrix.shape)
    if not np.isfinite(rcond) or rcond < 0:
        raise ValueError("rcond must be finite and nonnegative")
    u, singular, vh = torch.linalg.svd(scaled, full_matrices=False)
    retained = singular > float(rcond) * singular[0]
    return ScaledLSQFactor(u, singular, vh, scale, retained, float(rcond), matrix.shape[0])


def solve_scaled_lsq(
    matrix: torch.Tensor,
    rhs: torch.Tensor,
    rcond: float | None = 1e-12,
    *,
    method: str = "svd",
) -> tuple[torch.Tensor, float]:
    """Column-scaled readout, timed without matrix assembly.

    ``svd`` is an explicit TSVD on the input device. ``cpu_gelsd`` is an
    independent rank-revealing LAPACK cross-check. ``legacy_gels`` reproduces
    the full-rank-assuming solve used by the old CUDA implementation: its
    ``rcond`` argument DOES NOT implement truncation. Preserve legacy outputs
    as historical data, not as TSVD results.
    """
    if method not in {"svd", "legacy_gels", "cpu_gelsd"}:
        raise ValueError(f"unknown least-squares method: {method}")
    _synchronize_device(matrix.device)
    start = time.perf_counter()
    if method == "svd":
        coefficients = factor_scaled_lsq(matrix, rcond).solve(rhs)
    else:
        scaled, scale = _column_scaled_matrix(matrix)
        if rhs.ndim not in (1, 2) or rhs.shape[0] != matrix.shape[0]:
            raise ValueError("rhs must have shape [rows] or [rows, n_rhs]")
        target = rhs.to(device=matrix.device, dtype=matrix.dtype)
        vector = target.ndim == 1
        target = target[:, None] if vector else target
        if method == "cpu_gelsd":
            solution = torch.linalg.lstsq(
                scaled.cpu(), target.cpu(), rcond=rcond, driver="gelsd"
            ).solution.to(matrix.device)
        else:
            solution = torch.linalg.lstsq(scaled, target, driver="gels").solution
        coefficients = solution / scale[:, None]
        if vector:
            coefficients = coefficients[:, 0]
    _synchronize_device(matrix.device)
    return coefficients, time.perf_counter() - start


@dataclass
class MatrixDiagnostics:
    numerical_rank: int
    scaled_condition: float
    effective_rank: float
    effective_rank_fraction: float
    coherence: float
    singular_values: np.ndarray


def matrix_diagnostics(matrix: torch.Tensor) -> MatrixDiagnostics:
    scale = torch.linalg.vector_norm(matrix, dim=0)
    scale = torch.clamp(scale, min=torch.finfo(REAL).eps)
    normalized = matrix / scale[None, :]
    singular = torch.linalg.svdvals(normalized)
    tolerance = 1e-10 * singular[0]
    numerical_rank = int(torch.count_nonzero(singular > tolerance).item())
    positive = singular[singular > 0]
    condition = float((positive[0] / positive[-1]).item())
    energy = singular * singular
    probabilities = energy / torch.sum(energy)
    entropy = -torch.sum(probabilities * torch.log(torch.clamp(probabilities, min=1e-300)))
    effective_rank = float(torch.exp(entropy).item())
    gram = torch.abs(normalized.T @ normalized)
    gram.fill_diagonal_(0.0)
    coherence = float(torch.max(gram).item()) if gram.numel() else 0.0
    return MatrixDiagnostics(
        numerical_rank=numerical_rank,
        scaled_condition=condition,
        effective_rank=effective_rank,
        effective_rank_fraction=effective_rank / matrix.shape[1],
        coherence=coherence,
        singular_values=singular.detach().cpu().numpy(),
    )


@dataclass
class EIMSelection:
    theta: torch.Tensor
    snapshots: torch.Tensor
    magic_points: torch.Tensor
    candidate_counts: np.ndarray
    pivot_residuals: np.ndarray
    geometric_novelty: np.ndarray
    time_candidate_steps: np.ndarray
    time_pivot_steps: np.ndarray


def select_randomized_eim(
    problem: LShapePoisson,
    points: torch.Tensor,
    n_features: int,
    seed: int,
    candidate_multiplier: float = 2.0,
    min_candidates: int = 32,
) -> EIMSelection:
    """Randomized EIM with a fresh linear-size candidate batch per step."""
    n_points = points.shape[0]
    q = torch.zeros((n_points, n_features), dtype=COMPLEX, device=DEVICE)
    pivots = torch.zeros(n_features, dtype=torch.int64, device=DEVICE)
    selected = torch.zeros((n_features, 4), dtype=REAL, device=DEVICE)
    counts = np.zeros(n_features, dtype=np.int64)
    residual_pivots = np.zeros(n_features, dtype=float)
    candidate_time = np.zeros(n_features, dtype=float)
    pivot_time = np.zeros(n_features, dtype=float)

    for k in range(n_features):
        step = k + 1
        count = max(min_candidates, int(np.ceil(candidate_multiplier * step)))
        counts[k] = count
        synchronize()
        start = time.perf_counter()
        theta = as_tensor(
            _sample_pole_pool(count, problem.bbox, seed + 104729 * step)
        )
        atoms = rational_values(problem, points, theta)
        scale = torch.amax(torch.abs(atoms), dim=0)
        atoms = atoms / torch.clamp(scale, min=1e-14)[None, :]
        candidate_time[k] = elapsed(start)

        synchronize()
        start = time.perf_counter()
        if k:
            interpolation = q[pivots[:k], :k]
            coefficients = torch.linalg.solve(interpolation, atoms[pivots[:k], :])
            residual = atoms - q[:, :k] @ coefficients
        else:
            residual = atoms
        scores = torch.amax(torch.abs(residual), dim=0)
        winner = int(torch.argmax(scores).item())
        vector = residual[:, winner]
        pivot = int(torch.argmax(torch.abs(vector)).item())
        pivot_value = vector[pivot]
        pivot_abs = float(torch.abs(pivot_value).item())
        if not np.isfinite(pivot_abs) or pivot_abs < 1e-12:
            raise RuntimeError(f"randomized EIM stopped at step {step}")

        selected[k] = theta[winner]
        pivots[k] = pivot
        q[:, k] = vector / pivot_value
        residual_pivots[k] = pivot_abs
        pivot_time[k] = elapsed(start)

    # Mechanism diagnostics are computed after the timed selection so they do
    # not inflate the reported solver cost.
    novelty = iid_geometric_novelty(problem, points, selected)

    return EIMSelection(
        theta=selected,
        snapshots=q,
        magic_points=pivots,
        candidate_counts=counts,
        pivot_residuals=residual_pivots,
        geometric_novelty=novelty,
        time_candidate_steps=candidate_time,
        time_pivot_steps=pivot_time,
    )


def iid_geometric_novelty(
    problem: LShapePoisson, points: torch.Tensor, theta: torch.Tensor
) -> np.ndarray:
    atoms = rational_values(problem, points, theta)
    atoms = atoms / torch.clamp(torch.linalg.vector_norm(atoms, dim=0), min=1e-14)[None, :]
    novelty = np.ones(theta.shape[0], dtype=float)
    for k in range(1, theta.shape[0]):
        previous = atoms[:, :k]
        # A rank-revealing projection is needed for coherent dictionaries.
        # CUDA lstsq/gels assumes full rank and is not safe for this metric.
        u, singular, _ = torch.linalg.svd(previous, full_matrices=False)
        threshold = torch.finfo(atoms.real.dtype).eps * max(previous.shape) * singular[0]
        basis = u[:, singular > threshold]
        remainder = atoms[:, k] - basis @ (basis.mH @ atoms[:, k])
        novelty[k] = float(torch.linalg.vector_norm(remainder).item())
    return novelty


_REFERENCE_CACHE = None


def _reference_arrays():
    global _REFERENCE_CACHE
    if _REFERENCE_CACHE is None:
        reference_file = os.environ.get("EIM_LSHAPE_REFERENCE_FILE")
        matlab_root = os.environ.get("EIM_MATLAB_ROOT")
        if reference_file:
            data = loadmat_any(reference_file)
        elif matlab_root:
            data = loadmat_any(Path(matlab_root) / "PoissonAFEM_Lshape" / "P1AFEMReference.mat")
        else:
            data = get_lshape_reference()
        node = np.asarray(data["node"], dtype=float)
        elem = _zero_based_index(data["elem"])
        reference = np.asarray(data["uh"], dtype=float).reshape(-1)
        area = np.asarray(data["area"], dtype=float).reshape(-1)
        gradient = np.asarray(data["Duh"], dtype=float)
        dlambda = (
            np.asarray(data["Dlambda"], dtype=float)
            if "Dlambda" in data
            else _p1_dlambda(node, elem, area)
        )
        _REFERENCE_CACHE = node, elem, reference, area, gradient, dlambda
    return _REFERENCE_CACHE


def lshape_fem_errors_from_nodal(
    nodal_values: np.ndarray, elem_batch: int = 200000
) -> tuple[float, float]:
    """Use exactly the P1 AFEM projection functional used by CauchyNN."""
    _, elem, reference, area, grad_reference, dlambda = _reference_arrays()
    nodal_values = np.asarray(nodal_values, dtype=float).reshape(-1)
    num_l2 = den_l2 = num_h1 = den_h1 = 0.0
    quadrature = np.array([
        [2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
        [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
        [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0],
    ])
    for first in range(0, elem.shape[0], elem_batch):
        stop = min(first + elem_batch, elem.shape[0])
        local_elem = elem[first:stop]
        local_prediction = nodal_values[local_elem]
        local_reference = reference[local_elem]
        local_area = area[first:stop]
        local_dlambda = dlambda[first:stop]
        grad_prediction_x = np.einsum(
            "ei,ei->e", local_prediction, local_dlambda[:, 0, :]
        )
        grad_prediction_y = np.einsum(
            "ei,ei->e", local_prediction, local_dlambda[:, 1, :]
        )
        num_h1 += float(np.sum(local_area * (
            (grad_prediction_x - grad_reference[first:stop, 0]) ** 2
            + (grad_prediction_y - grad_reference[first:stop, 1]) ** 2
        )))
        den_h1 += float(np.sum(local_area * (
            grad_reference[first:stop, 0] ** 2
            + grad_reference[first:stop, 1] ** 2
        )))
        for barycentric in quadrature:
            prediction = local_prediction @ barycentric
            truth = local_reference @ barycentric
            weight = local_area / 3.0
            num_l2 += float(np.sum(weight * (prediction - truth) ** 2))
            den_l2 += float(np.sum(weight * truth**2))
    return (
        float(np.sqrt(num_l2 / max(den_l2, np.finfo(float).tiny))),
        float(np.sqrt(num_h1 / max(den_h1, np.finfo(float).tiny))),
    )


def evaluate_frozen_solution(
    value_function, batch_size: int = 50000
) -> tuple[float, float, float]:
    node = _reference_arrays()[0]
    prediction = np.empty(node.shape[0], dtype=float)
    synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for first in range(0, len(node), batch_size):
            stop = min(first + batch_size, len(node))
            points = as_tensor(node[first:stop])
            prediction[first:stop] = (
                value_function(points).detach().cpu().numpy()
            )
    rel_l2, rel_h1 = lshape_fem_errors_from_nodal(prediction)
    return rel_l2, rel_h1, elapsed(start)


def triangle_quadrature(order: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Barycentric nodes and area-normalized Dunavant weights.

    The three-point rule integrates degree two and the seven-point rule
    integrates degree five polynomials exactly. These are quadrature orders,
    not finite-element polynomial degrees.
    """
    if order == 2:
        return np.array([
            [2 / 3, 1 / 6, 1 / 6],
            [1 / 6, 2 / 3, 1 / 6],
            [1 / 6, 1 / 6, 2 / 3],
        ]), np.full(3, 1 / 3)
    if order != 5:
        raise ValueError("quadrature order must be 2 or 5")
    a, b = 0.059715871789770, 0.470142064105115
    c, d = 0.797426985353087, 0.101286507323456
    nodes = np.array([
        [1 / 3, 1 / 3, 1 / 3],
        [a, b, b], [b, a, b], [b, b, a],
        [c, d, d], [d, c, d], [d, d, c],
    ])
    weights = np.array([0.225] + [0.132394152788506] * 3 + [0.125939180544827] * 3)
    return nodes, weights / weights.sum()


def evaluate_direct_fem_errors(
    value_gradient_function,
    *,
    quadrature_order: int = 5,
    elem_batch: int = 4096,
    reference_arrays=None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> dict:
    """Compare the actual field/gradient with the P1 AFEM reference.

    Unlike :func:`evaluate_frozen_solution`, this function does NOT first
    interpolate the prediction onto the FEM mesh. The callback receives
    quadrature points and returns ``(u, ux, uy)`` of shape ``[points]`` or
    ``[points, fields]``. Its derivatives may be analytical or computed by
    autograd. Each element's reference value is P1 and its reference gradient
    is constant. ``relH1SemiDirect`` is the relative gradient seminorm while
    ``relH1FullDirect`` includes the L2 term. Neither is a continuum-reference
    error: discretization error in the supplied AFEM reference remains.

    Batched fields allow a common quadrature pass for clean/perturbed solves.
    Their squared solution norms are also returned for perturbation audits.
    ``reference_arrays`` optionally supplies the six-tuple from
    :func:`_reference_arrays`, enabling independent synthetic unit tests.
    """
    if elem_batch <= 0:
        raise ValueError("elem_batch must be positive")
    node, elem, reference, area, grad_reference, _ = (
        _reference_arrays() if reference_arrays is None else reference_arrays
    )
    node = np.asarray(node, dtype=float)
    elem = np.asarray(elem, dtype=np.int64)
    reference = np.asarray(reference, dtype=float).reshape(-1)
    area = np.asarray(area, dtype=float).reshape(-1)
    grad_reference = np.asarray(grad_reference, dtype=float)
    if elem.ndim != 2 or elem.shape[1] != 3 or len(elem) == 0:
        raise ValueError("reference must contain at least one triangular element")
    if len(area) != len(elem) or grad_reference.shape != (len(elem), 2):
        raise ValueError("reference areas/gradients do not match triangle connectivity")
    if np.any(area <= 0):
        raise ValueError("reference triangle areas must be positive")
    barycentric, weights = triangle_quadrature(quadrature_order)
    device = DEVICE if device is None else torch.device(device)
    dtype = REAL if dtype is None else dtype
    n_q = len(weights)
    totals = None
    den_l2 = den_semi = 0.0
    scalar_output = None

    def to_fields(value, n_points):
        if isinstance(value, torch.Tensor):
            value = value.detach().cpu().numpy()
        value = np.asarray(value, dtype=float)
        if value.ndim not in (1, 2) or value.shape[0] != n_points:
            raise ValueError("callback arrays must have shape [points] or [points, fields]")
        if not np.isfinite(value).all():
            raise ValueError("callback returned non-finite values or derivatives")
        return value[:, None] if value.ndim == 1 else value

    for first in range(0, len(elem), elem_batch):
        stop = min(first + elem_batch, len(elem))
        local_elem = elem[first:stop]
        n_local = stop - first
        xy = np.einsum("qi,eid->eqd", barycentric, node[local_elem]).reshape(-1, 2)
        points = torch.as_tensor(xy, device=device, dtype=dtype)
        output = value_gradient_function(points)
        if len(output) != 3:
            raise ValueError("callback must return (u, ux, uy)")
        if scalar_output is None:
            scalar_output = output[0].ndim == 1
        fields = [to_fields(value, len(xy)) for value in output]
        if any(value.shape != fields[0].shape for value in fields):
            raise ValueError("value and gradient callback arrays must share their shape")
        n_fields = fields[0].shape[1]
        if totals is None:
            totals = np.zeros((4, n_fields), dtype=np.float64)
        elif totals.shape[1] != n_fields:
            raise ValueError("callback changed its number of fields across batches")
        prediction, px, py = [value.reshape(n_local, n_q, n_fields) for value in fields]
        truth = np.einsum("qi,ei->eq", barycentric, reference[local_elem])[:, :, None]
        tx = grad_reference[first:stop, 0, None, None]
        ty = grad_reference[first:stop, 1, None, None]
        local_weight = area[first:stop, None, None] * weights[None, :, None]
        totals[0] += np.sum(local_weight * (prediction - truth) ** 2, axis=(0, 1))
        totals[1] += np.sum(local_weight * ((px - tx) ** 2 + (py - ty) ** 2), axis=(0, 1))
        totals[2] += np.sum(local_weight * prediction**2, axis=(0, 1))
        totals[3] += np.sum(local_weight * (px**2 + py**2), axis=(0, 1))
        den_l2 += float(np.sum(local_weight * truth**2))
        den_semi += float(np.sum(local_weight * (tx**2 + ty**2)))

    def ratio(numerator, denominator):
        # A zero reference norm has no relative-error interpretation. Avoid
        # replacing it by an arbitrary tiny denominator and reporting zero.
        if denominator == 0:
            return np.full_like(numerator, np.nan)
        return np.sqrt(numerator / denominator)

    def scalar_or_array(value):
        return float(value[0]) if scalar_output else value

    result = {
        "relL2Direct": scalar_or_array(ratio(totals[0], den_l2)),
        "relH1SemiDirect": scalar_or_array(ratio(totals[1], den_semi)),
        "relH1FullDirect": scalar_or_array(ratio(totals[0] + totals[1], den_l2 + den_semi)),
        "errorL2Squared": scalar_or_array(totals[0]),
        "errorH1SemiSquared": scalar_or_array(totals[1]),
        "solutionL2Squared": scalar_or_array(totals[2]),
        "solutionH1SemiSquared": scalar_or_array(totals[3]),
        "referenceL2Squared": den_l2,
        "referenceH1SemiSquared": den_semi,
        "quadrature_order": quadrature_order,
        "n_elements": len(elem),
    }
    return result


def evaluate_frozen_solution_direct(value_gradient_function, **kwargs) -> dict:
    """Compatibility name for the direct (nonprojected) AFEM quadrature audit."""
    return evaluate_direct_fem_errors(value_gradient_function, **kwargs)


def warmup(problem: LShapePoisson) -> None:
    points = as_tensor(problem.sample_interior(64, np.random.default_rng(991)))
    theta = as_tensor(_sample_pole_pool(4, problem.bbox, 992))
    matrix = rational_design(problem, points, theta)
    solve_scaled_lsq(matrix, problem.rhs(points))
    matrix_diagnostics(matrix)
    synchronize()
