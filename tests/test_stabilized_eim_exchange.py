from __future__ import annotations

import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from stabilized_eim_exchange import (  # noqa: E402
    cardinal_matrix,
    stabilize_points,
)


def bad_example_matrix(n: int) -> np.ndarray:
    A = np.zeros((n + 2, n), dtype=float)
    A[0, :] = 1.0
    for row in range(1, n + 1):
        A[row, : row - 1] = -1.0
        A[row, row - 1] = 1.0
    A[n + 1, :] = -1.0
    return A


def test_bad_example_is_repaired_by_one_exchange():
    for n in range(2, 15):
        A = bad_example_matrix(n)
        rows = np.arange(1, n + 1)
        H = cardinal_matrix(A, rows)
        assert np.isclose(np.max(np.sum(np.abs(H), axis=1)), 2**n - 1)
        result = stabilize_points(A, rows, tau=1.0)
        assert len(result.exchanges) == 1
        assert np.isclose(result.lebesgue, 1.0)
        assert result.exchanges[0].identity_error < 1e-10


def test_random_complex_matrix_satisfies_discrete_cap():
    rng = np.random.default_rng(4)
    A = rng.normal(size=(80, 8)) + 1j * rng.normal(size=(80, 8))
    rows = np.arange(8)
    result = stabilize_points(A, rows, tau=1.2)
    assert result.hmax <= 1.2 * (1 + 2e-12)
    assert result.lebesgue <= 1.2 * 8 * (1 + 2e-12)
    assert np.allclose(result.cardinal[result.rows, :], np.eye(8))
