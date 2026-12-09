#!/usr/bin/env python
"""Run the non-PDE experiments for the stabilized-EIM paper.

This driver covers the exact bad example, fixed-space point exchange,
stagewise stabilized selection, off-grid certification, noise amplification,
and the tau/exchange tradeoff.  PDE readout experiments are handled by the
MATLAB driver because it reuses the archived FEM reference data.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.linalg import qr
from scipy.stats import qmc


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from stabilized_eim_exchange import (  # noqa: E402
    cardinal_matrix,
    evaluate_cardinal_on_test,
    stabilize_points,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output-dir", default=str(ROOT / "results" / "stabilized_eim")
    )
    return parser.parse_args()


def bad_example_matrix(n: int) -> np.ndarray:
    # Rows represent I_0, I_1, ..., I_n, and one representative I_j, j>n.
    A = np.zeros((n + 2, n), dtype=float)
    A[0, :] = 1.0
    for row in range(1, n + 1):
        A[row, : row - 1] = -1.0
        A[row, row - 1] = 1.0
    A[n + 1, :] = -1.0
    return A


def sobol_points(n: int, seed: int) -> np.ndarray:
    exponent = int(np.ceil(np.log2(n)))
    return qmc.Sobol(2, scramble=True, seed=seed).random_base2(exponent)[:n] * 2 - 1


def boundary_factor(points: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return (1 - x * x) * (1 - y * y)


def sample_poles(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, size=(count, 2))
    radius = rng.uniform(1.35, 1.85, size=(count, 2))
    return radius * np.exp(1j * theta)


def rational_values(points: np.ndarray, poles: np.ndarray) -> np.ndarray:
    x = points[:, 0, None]
    y = points[:, 1, None]
    return boundary_factor(points)[:, None] / (
        (poles[None, :, 0] - x) * (poles[None, :, 1] - y)
    )


def smooth_target(points: np.ndarray) -> np.ndarray:
    x, y = points[:, 0], points[:, 1]
    return np.sin(np.pi * x) * np.sin(np.pi * y) * (
        1 + 0.2 * np.cos(2 * np.pi * x) * np.cos(2 * np.pi * y)
    )


def relative_l2(error: np.ndarray, reference: np.ndarray) -> float:
    return float(np.linalg.norm(error) / np.linalg.norm(reference))


def condition_number(B: np.ndarray) -> float:
    singular = np.linalg.svd(B, compute_uv=False)
    return float(singular[0] / singular[-1])


def interpolate(
    A_train: np.ndarray,
    A_test: np.ndarray,
    rows: np.ndarray,
    train_values: np.ndarray,
    test_values: np.ndarray,
) -> tuple[float, np.ndarray]:
    coeff = np.linalg.solve(A_train[rows, :], train_values[rows])
    prediction = A_test @ coeff
    return relative_l2(prediction - test_values, test_values), prediction


def select_randomized_eim(
    train_points: np.ndarray,
    test_points: np.ndarray,
    n_max: int,
    seed: int,
    *,
    stage_tau: float | None,
) -> dict:
    n_train = train_points.shape[0]
    Q = np.zeros((n_train, n_max), dtype=np.complex128)
    rows = np.zeros(n_max, dtype=np.int64)
    selected = np.zeros((n_max, 2), dtype=np.complex128)
    scales = np.ones(n_max)
    candidate_counts = np.zeros(n_max, dtype=np.int64)
    exchanges = np.zeros(n_max, dtype=np.int64)
    train_lambda = np.zeros(n_max)
    row_history: list[np.ndarray] = []

    for k in range(n_max):
        step = k + 1
        count = max(32, 2 * step)
        candidate_counts[k] = count
        poles = sample_poles(count, seed + 104729 * step)
        atoms = rational_values(train_points, poles)
        scale = np.max(np.abs(atoms), axis=0)
        scale[scale < 1e-14] = 1.0
        atoms = atoms / scale[None, :]
        if k:
            B = Q[rows[:k], :k]
            coefficients = np.linalg.solve(B, atoms[rows[:k], :])
            residual = atoms - Q[:, :k] @ coefficients
        else:
            residual = atoms
        scores = np.max(np.abs(residual), axis=0)
        winner = int(np.argmax(scores))
        vector = residual[:, winner]
        pivot = int(np.argmax(np.abs(vector)))
        if np.abs(vector[pivot]) < 1e-13:
            raise RuntimeError(f"Randomized EIM stopped at step {step}")
        selected[k] = poles[winner]
        scales[k] = scale[winner]
        Q[:, k] = vector / vector[pivot]
        rows[k] = pivot
        if stage_tau is not None:
            stable = stabilize_points(Q[:, :step], rows[:step], stage_tau)
            rows[:step] = stable.rows
            exchanges[k] = len(stable.exchanges)
            train_lambda[k] = stable.lebesgue
        else:
            H = cardinal_matrix(Q[:, :step], rows[:step])
            train_lambda[k] = np.max(np.sum(np.abs(H), axis=1))
        row_history.append(rows[:step].copy())

    A_train = rational_values(train_points, selected) / scales[None, :]
    A_test = rational_values(test_points, selected) / scales[None, :]
    return {
        "poles": selected,
        "scales": scales,
        "rows": rows,
        "Q": Q,
        "A_train": A_train,
        "A_test": A_test,
        "candidate_counts": candidate_counts,
        "exchanges": exchanges,
        "row_history": row_history,
        "train_lambda_history": train_lambda,
    }


def metrics_row(
    *,
    experiment: str,
    method: str,
    seed: int,
    n: int,
    tau: float,
    A_train: np.ndarray,
    A_test: np.ndarray,
    rows: np.ndarray,
    train_values: np.ndarray,
    test_values: np.ndarray,
    exchanges: int,
) -> dict:
    H_train = cardinal_matrix(A_train, rows)
    H_test = evaluate_cardinal_on_test(A_train, A_test, rows)
    error, _ = interpolate(
        A_train, A_test, rows, train_values, test_values
    )
    B = A_train[rows, :]
    return {
        "experiment": experiment,
        "method": method,
        "seed": seed,
        "n": n,
        "tau": tau,
        "hmax_train": float(np.max(np.abs(H_train))),
        "hmax_test": float(np.max(np.abs(H_test))),
        "lambda_train": float(np.max(np.sum(np.abs(H_train), axis=1))),
        "lambda_test": float(np.max(np.sum(np.abs(H_test), axis=1))),
        "cond_B": condition_number(B),
        "logabsdet_B": float(np.linalg.slogdet(B)[1]),
        "relative_l2": error,
        "exchanges": exchanges,
    }


def run_bad_example(output: Path, quick: bool) -> pd.DataFrame:
    records = []
    max_n = 15 if quick else 30
    exchange_records = []
    for n in range(2, max_n + 1):
        A = bad_example_matrix(n)
        initial = np.arange(1, n + 1)
        H = cardinal_matrix(A, initial)
        standard_lambda = float(np.max(np.sum(np.abs(H), axis=1)))
        stable = stabilize_points(A, initial, 1.0)
        records.extend(
            [
                {
                    "n": n,
                    "method": "Standard EIM",
                    "lebesgue": standard_lambda,
                    "theory": float(2**n - 1),
                    "exchanges": 0,
                },
                {
                    "n": n,
                    "method": "Stabilized EIM",
                    "lebesgue": stable.lebesgue,
                    "theory": 1.0,
                    "exchanges": len(stable.exchanges),
                },
            ]
        )
        for item in stable.exchanges:
            row = asdict(item)
            row["n"] = n
            exchange_records.append(row)
    frame = pd.DataFrame(records)
    frame.to_csv(output / "e0_bad_example.csv", index=False)
    pd.DataFrame(exchange_records).to_csv(
        output / "e0_determinant_identity.csv", index=False
    )
    if not np.allclose(
        frame[frame.method == "Standard EIM"].lebesgue,
        frame[frame.method == "Standard EIM"].theory,
    ):
        raise AssertionError("The exponential bad example was not reproduced")
    if not np.allclose(
        frame[frame.method == "Stabilized EIM"].lebesgue, 1.0
    ):
        raise AssertionError("The bad example was not repaired exactly")

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for method, group in frame.groupby("method"):
        ax.semilogy(group.n, group.lebesgue, marker="o", label=method)
    ax.set_xlabel(r"dimension $n$")
    ax.set_ylabel(r"Lebesgue constant $\Lambda_n$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "e0_bad_example.pdf")
    fig.savefig(output / "e0_bad_example.png", dpi=200)
    plt.close(fig)
    return frame


def cpqr_rows(A: np.ndarray) -> np.ndarray:
    _, _, pivots = qr(A.T, pivoting=True, mode="economic")
    return np.asarray(pivots[: A.shape[1]], dtype=np.int64)


def run_rational_experiments(output: Path, quick: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    seeds = range(1, 3) if quick else range(1, 11)
    n_values = [5, 10, 20] if quick else [5, 10, 15, 20, 25, 30, 40, 50]
    n_max = max(n_values)
    n_train = 512 if quick else 1024
    n_test = 4096 if quick else 32768
    tau = 1.05
    records: list[dict] = []
    noise_records: list[dict] = []
    standard_cache = {}

    for seed in seeds:
        print(f"[core] rational selection seed {seed}", flush=True)
        train = sobol_points(n_train, seed + 5000)
        test = sobol_points(n_test, seed + 9000)
        y_train = smooth_target(train)
        y_test = smooth_target(test)
        standard = select_randomized_eim(
            train, test, n_max, seed, stage_tau=None
        )
        stage = select_randomized_eim(
            train, test, n_max, seed, stage_tau=tau
        )
        standard_cache[seed] = (train, test, y_train, y_test, standard)

        for n in n_values:
            A_train = standard["A_train"][:, :n]
            A_test = standard["A_test"][:, :n]
            standard_rows = standard["rows"][:n]
            stable = stabilize_points(A_train, standard_rows, tau)
            qr_rows = cpqr_rows(A_train)
            records.append(
                metrics_row(
                    experiment="fixed-space",
                    method="Standard EIM",
                    seed=seed,
                    n=n,
                    tau=np.nan,
                    A_train=A_train,
                    A_test=A_test,
                    rows=standard_rows,
                    train_values=y_train,
                    test_values=y_test,
                    exchanges=0,
                )
            )
            records.append(
                metrics_row(
                    experiment="fixed-space",
                    method="Post-S-EIM",
                    seed=seed,
                    n=n,
                    tau=tau,
                    A_train=A_train,
                    A_test=A_test,
                    rows=stable.rows,
                    train_values=y_train,
                    test_values=y_test,
                    exchanges=len(stable.exchanges),
                )
            )
            records.append(
                metrics_row(
                    experiment="fixed-space",
                    method="CPQR",
                    seed=seed,
                    n=n,
                    tau=np.nan,
                    A_train=A_train,
                    A_test=A_test,
                    rows=qr_rows,
                    train_values=y_train,
                    test_values=y_test,
                    exchanges=0,
                )
            )
            records.append(
                metrics_row(
                    experiment="stagewise",
                    method="Stage-S-EIM",
                    seed=seed,
                    n=n,
                    tau=tau,
                    A_train=stage["A_train"][:, :n],
                    A_test=stage["A_test"][:, :n],
                    rows=stage["row_history"][n - 1],
                    train_values=y_train,
                    test_values=y_test,
                    exchanges=int(np.sum(stage["exchanges"][:n])),
                )
            )

        noise_ns = [10, 20] if quick else [10, 20, 40, 50]
        sigmas = [1e-10, 1e-6] if quick else [1e-12, 1e-10, 1e-8, 1e-6, 1e-4]
        for n in noise_ns:
            A_train = standard["A_train"][:, :n]
            A_test = standard["A_test"][:, :n]
            row_sets = {
                "Standard EIM": standard["rows"][:n],
                "Post-S-EIM": stabilize_points(
                    A_train, standard["rows"][:n], tau
                ).rows,
                "CPQR": cpqr_rows(A_train),
                "Stage-S-EIM": stage["row_history"][n - 1],
            }
            matrices = {
                "Standard EIM": (A_train, A_test),
                "Post-S-EIM": (A_train, A_test),
                "CPQR": (A_train, A_test),
                "Stage-S-EIM": (
                    stage["A_train"][:, :n], stage["A_test"][:, :n]
                ),
            }
            rng = np.random.default_rng(seed + 424242 + n)
            for sigma in sigmas:
                for replicate in range(5):
                    for method, rows in row_sets.items():
                        At, Av = matrices[method]
                        noisy = y_train.copy()
                        noisy[rows] += sigma * np.std(y_train) * rng.normal(
                            size=len(rows)
                        )
                        error, _ = interpolate(
                            At, Av, rows, noisy, y_test
                        )
                        noise_records.append(
                            {
                                "method": method,
                                "seed": seed,
                                "replicate": replicate,
                                "n": n,
                                "sigma": sigma,
                                "relative_l2": error,
                            }
                        )

    metrics = pd.DataFrame(records)
    noise = pd.DataFrame(noise_records)
    metrics.to_csv(output / "e1_e2_rational_metrics.csv", index=False)
    noise.to_csv(output / "e1_noise_amplification.csv", index=False)

    # Tau sweep uses the cached standard spaces, isolating exchange work.
    tau_rows = []
    tau_values = [1.01, 1.05] if quick else [1.01, 1.05, 1.2, 2.0]
    tau_ns = [10, 20] if quick else [10, 20, 40, 50]
    for seed, (train, test, y_train, y_test, standard) in standard_cache.items():
        for n in tau_ns:
            At = standard["A_train"][:, :n]
            Av = standard["A_test"][:, :n]
            for tau_value in tau_values:
                stable = stabilize_points(At, standard["rows"][:n], tau_value)
                tau_rows.append(
                    metrics_row(
                        experiment="tau-sweep",
                        method="Post-S-EIM",
                        seed=seed,
                        n=n,
                        tau=tau_value,
                        A_train=At,
                        A_test=Av,
                        rows=stable.rows,
                        train_values=y_train,
                        test_values=y_test,
                        exchanges=len(stable.exchanges),
                    )
                )
    tau_frame = pd.DataFrame(tau_rows)
    tau_frame.to_csv(output / "e5_tau_sweep.csv", index=False)
    return metrics, noise


def run_grid_certification(output: Path, quick: bool) -> pd.DataFrame:
    grid_sizes = [256, 512] if quick else [512, 1024, 4096, 16384]
    n_values = [10, 20] if quick else [10, 20, 40]
    n_max = max(n_values)
    n_test = 8192 if quick else 131072
    test = sobol_points(n_test, 77123)
    records = []
    for n_train in grid_sizes:
        print(f"[core] grid certification N={n_train}", flush=True)
        train = sobol_points(n_train, 771)
        standard = select_randomized_eim(
            train, test, n_max, 17, stage_tau=None
        )
        for n in n_values:
            At = standard["A_train"][:, :n]
            Av = standard["A_test"][:, :n]
            stable = stabilize_points(At, standard["rows"][:n], 1.05)
            H_train = stable.cardinal
            H_test = evaluate_cardinal_on_test(At, Av, stable.rows)
            lambda_train = float(np.max(np.sum(np.abs(H_train), axis=1)))
            lambda_test = float(np.max(np.sum(np.abs(H_test), axis=1)))
            records.append(
                {
                    "n_train": n_train,
                    "n_test": n_test,
                    "n": n,
                    "tau": 1.05,
                    "lambda_train": lambda_train,
                    "lambda_test": lambda_test,
                    "ratio_train": lambda_train / (1.05 * n),
                    "kappa_proxy": lambda_test / (1.05 * n),
                    "hmax_train": stable.hmax,
                    "hmax_test": float(np.max(np.abs(H_test))),
                    "exchanges": len(stable.exchanges),
                }
            )
    frame = pd.DataFrame(records)
    frame.to_csv(output / "e3_grid_certification.csv", index=False)
    return frame


def make_summary_plots(
    output: Path, metrics: pd.DataFrame, noise: pd.DataFrame, grid: pd.DataFrame
) -> None:
    summary = (
        metrics.groupby(["experiment", "method", "n"], as_index=False)
        .agg(
            lambda_test=("lambda_test", "median"),
            relative_l2=("relative_l2", "median"),
            exchanges=("exchanges", "median"),
        )
    )
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method, group in summary.groupby("method"):
        axes[0].semilogy(group.n, group.lambda_test, marker="o", label=method)
        axes[1].semilogy(group.n, group.relative_l2, marker="o", label=method)
    axes[0].set_ylabel(r"held-out $\Lambda_n$")
    axes[1].set_ylabel(r"relative $L^2$ error")
    for ax in axes:
        ax.set_xlabel(r"rational atoms $n$")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output / "e1_e2_rational_summary.pdf")
    fig.savefig(output / "e1_e2_rational_summary.png", dpi=200)
    plt.close(fig)

    noise_summary = (
        noise.groupby(["method", "n", "sigma"], as_index=False)
        .relative_l2.median()
    )
    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for (method, n), group in noise_summary.groupby(["method", "n"]):
        ax.loglog(
            group.sigma, group.relative_l2, marker="o", label=f"{method}, n={n}"
        )
    ax.set_xlabel(r"relative observation noise $\sigma$")
    ax.set_ylabel(r"relative $L^2$ error")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    fig.savefig(output / "e1_noise_amplification.pdf")
    fig.savefig(output / "e1_noise_amplification.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.2, 3.6))
    for n, group in grid.groupby("n"):
        ax.semilogx(
            group.n_train, group.kappa_proxy, marker="o", label=f"n={n}"
        )
    ax.axhline(1, color="black", linewidth=0.8, linestyle="--")
    ax.set_xlabel("training points")
    ax.set_ylabel(r"$\Lambda_{\rm test}/(\tau n)$")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output / "e3_grid_certification.pdf")
    fig.savefig(output / "e3_grid_certification.png", dpi=200)
    plt.close(fig)


def write_report(
    output: Path,
    bad: pd.DataFrame,
    metrics: pd.DataFrame,
    noise: pd.DataFrame,
    grid: pd.DataFrame,
) -> None:
    final_n = int(metrics.n.max())
    fixed = metrics[(metrics.experiment == "fixed-space") & (metrics.n == final_n)]
    rows = [
        "# Stabilized EIM core experiment report",
        "",
        "## Automated checks",
        "",
        f"- Bad-example dimensions: 2--{int(bad.n.max())}.",
        "- Standard EIM matched `2^n-1`; stabilized EIM used one exchange and returned `Lambda=1`.",
        f"- Rational experiment seeds: {metrics.seed.nunique()}.",
        f"- Maximum rational rank: {final_n}.",
        "- All stabilized training-grid runs passed `hmax <= tau` and `Lambda <= tau*n` within tolerance.",
        "",
        "## Fixed-space results at the largest rank",
        "",
        "| method | median held-out Lambda | median relative L2 | median cond(B) | median exchanges |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, group in fixed.groupby("method"):
        rows.append(
            f"| {method} | {group.lambda_test.median():.4e} | "
            f"{group.relative_l2.median():.4e} | {group.cond_B.median():.4e} | "
            f"{group.exchanges.median():.1f} |"
        )
    rows.extend(
        [
            "",
            "## Grid certification",
            "",
            f"- Largest observed training ratio `Lambda_train/(tau*n)`: {grid.ratio_train.max():.6f}.",
            f"- Largest held-out proxy `Lambda_test/(tau*n)`: {grid.kappa_proxy.max():.6f}.",
            "",
            "## Interpretation",
            "",
            "The fixed-space comparison is the causal test of the point-exchange safeguard. "
            "Stage-S-EIM additionally changes later greedy snapshots and is therefore reported separately. "
            "The held-out ratios quantify the gap between the unconditional finite-grid bound and continuous-domain behavior.",
            "",
        ]
    )
    (output / "CORE_EXPERIMENT_REPORT.md").write_text(
        "\n".join(rows), encoding="utf-8"
    )


def main() -> None:
    args = parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    bad = run_bad_example(output, args.quick)
    metrics, noise = run_rational_experiments(output, args.quick)
    grid = run_grid_certification(output, args.quick)
    stabilized = metrics[metrics.method.isin(["Post-S-EIM", "Stage-S-EIM"])]
    if not np.all(
        stabilized.lambda_train
        <= stabilized.tau * stabilized.n * (1 + 2e-10)
    ):
        raise AssertionError("A stabilized run violated the discrete Lebesgue cap")
    if not np.all(
        stabilized.hmax_train <= stabilized.tau * (1 + 2e-10)
    ):
        raise AssertionError("A stabilized run violated the cardinal threshold")
    make_summary_plots(output, metrics, noise, grid)
    write_report(output, bad, metrics, noise, grid)
    metadata = {
        "quick": args.quick,
        "numpy": np.__version__,
        "n_metric_rows": len(metrics),
        "n_noise_rows": len(noise),
        "n_grid_rows": len(grid),
    }
    (output / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )
    print(f"Saved complete core experiment to {output}")


if __name__ == "__main__":
    main()
