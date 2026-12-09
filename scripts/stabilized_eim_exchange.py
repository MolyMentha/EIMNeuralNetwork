"""Point-exchange stabilization for empirical interpolation.

The routines in this module operate on an arbitrary evaluation matrix
``A[m, j] = phi_j(x_m)``.  They deliberately do not know how the trial basis
was constructed, which makes the fixed-space and stagewise experiments use
the same stabilization implementation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ExchangeStep:
    iteration: int
    column: int
    old_row: int
    new_row: int
    multiplier: float
    logdet_increment: float
    identity_error: float


@dataclass
class StabilizationResult:
    rows: np.ndarray
    cardinal: np.ndarray
    hmax: float
    lebesgue: float
    logabsdet: float
    exchanges: list[ExchangeStep]


def cardinal_matrix(A: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return ``A @ inv(A[rows, :])`` without forming an inverse."""
    A = np.asarray(A)
    rows = np.asarray(rows, dtype=np.int64)
    B = A[rows, :]
    if B.shape[0] != B.shape[1]:
        raise ValueError("The selected interpolation matrix must be square")
    return np.linalg.solve(B.T, A.T).T


def lebesgue_metrics(A: np.ndarray, rows: np.ndarray) -> tuple[float, float]:
    H = cardinal_matrix(A, rows)
    return float(np.max(np.abs(H))), float(np.max(np.sum(np.abs(H), axis=1)))


def _logabsdet(matrix: np.ndarray) -> float:
    sign, value = np.linalg.slogdet(matrix)
    if np.abs(sign) == 0:
        return -np.inf
    return float(value)


def stabilize_points(
    A: np.ndarray,
    initial_rows: np.ndarray,
    tau: float,
    *,
    relative_tolerance: float = 1e-12,
    max_exchanges: int | None = None,
    verify_identity: bool = True,
) -> StabilizationResult:
    """Apply determinant-increasing one-row exchanges on a finite grid.

    Parameters
    ----------
    A:
        Evaluation matrix with full column rank.
    initial_rows:
        One distinct row per column, defining a nonsingular square submatrix.
    tau:
        Stop when every cardinal entry is at most ``tau`` in modulus.
    """
    A = np.asarray(A)
    rows = np.asarray(initial_rows, dtype=np.int64).copy()
    m, n = A.shape
    if rows.shape != (n,):
        raise ValueError(f"Expected {n} selected rows, received {rows.shape}")
    if np.unique(rows).size != n or np.any(rows < 0) or np.any(rows >= m):
        raise ValueError("Interpolation rows must be distinct valid indices")
    if tau < 1:
        raise ValueError("tau must be at least one")
    if np.linalg.matrix_rank(A[rows, :]) < n:
        raise np.linalg.LinAlgError("Initial interpolation matrix is singular")
    if max_exchanges is None:
        # Finite termination is theoretical; this guard detects numerical loops.
        max_exchanges = max(1000, 20 * m)

    history: list[ExchangeStep] = []
    for iteration in range(max_exchanges + 1):
        B = A[rows, :]
        H = np.linalg.solve(B.T, A.T).T
        flat = int(np.argmax(np.abs(H)))
        new_row, column = np.unravel_index(flat, H.shape)
        multiplier = float(np.abs(H[new_row, column]))
        if multiplier <= tau * (1.0 + relative_tolerance):
            hmax = float(np.max(np.abs(H)))
            lebesgue = float(np.max(np.sum(np.abs(H), axis=1)))
            return StabilizationResult(
                rows=rows,
                cardinal=H,
                hmax=hmax,
                lebesgue=lebesgue,
                logabsdet=_logabsdet(B),
                exchanges=history,
            )

        old_row = int(rows[column])
        old_logdet = _logabsdet(B)
        rows[column] = new_row
        B_new = A[rows, :]
        new_logdet = _logabsdet(B_new)
        expected = float(np.log(multiplier))
        actual = float(new_logdet - old_logdet)
        identity_error = abs(actual - expected)
        if verify_identity and identity_error > 5e-8 * max(1.0, abs(expected)):
            raise AssertionError(
                "Determinant identity failed: "
                f"actual={actual:.6e}, expected={expected:.6e}"
            )
        history.append(
            ExchangeStep(
                iteration=iteration + 1,
                column=int(column),
                old_row=old_row,
                new_row=int(new_row),
                multiplier=multiplier,
                logdet_increment=actual,
                identity_error=identity_error,
            )
        )

    raise RuntimeError(
        f"Point exchange did not terminate after {max_exchanges} exchanges"
    )


def evaluate_cardinal_on_test(
    A_train: np.ndarray, A_test: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Evaluate cardinal functions on an independent point set."""
    B = np.asarray(A_train)[np.asarray(rows, dtype=np.int64), :]
    return np.linalg.solve(B.T, np.asarray(A_test).T).T

