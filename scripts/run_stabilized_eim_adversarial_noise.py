#!/usr/bin/env python
"""Adversarial and random measurement-noise stress test for stabilized EIM."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_stabilized_eim_core_experiments import (  # noqa: E402
    cpqr_rows,
    select_randomized_eim,
    sobol_points,
)
from stabilized_eim_exchange import (  # noqa: E402
    cardinal_matrix,
    evaluate_cardinal_on_test,
    stabilize_points,
)


METHOD_ORDER = ["Standard EIM", "Post-S-EIM", "Stage-S-EIM", "CPQR"]
COLORS = {
    "Standard EIM": "#0072B2",
    "Post-S-EIM": "#E69F00",
    "Stage-S-EIM": "#009E73",
    "CPQR": "#CC79A7",
}
MARKERS = {"Standard EIM": "o", "Post-S-EIM": "s", "Stage-S-EIM": "^", "CPQR": "D"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "results" / "stabilized_eim_adversarial_noise"),
    )
    return parser.parse_args()


def matrix_condition(B: np.ndarray) -> float:
    singular = np.linalg.svd(B, compute_uv=False)
    return float(singular[0] / singular[-1])


def amplification_metrics(
    H_test: np.ndarray,
    rng: np.random.Generator,
    random_draws: int,
    random_rows: int,
) -> dict:
    lebesgue_function = np.sum(np.abs(H_test), axis=1)
    worst_row = int(np.argmax(lebesgue_function))
    heldout_lambda = float(lebesgue_function[worst_row])
    h = H_test[worst_row, :]
    delta = np.ones(h.shape, dtype=np.complex128)
    nonzero = np.abs(h) > 0
    delta[nonzero] = np.conj(h[nonzero]) / np.abs(h[nonzero])
    adversarial = float(np.max(np.abs(H_test @ delta)))

    count = min(random_rows, H_test.shape[0])
    sample_rows = rng.choice(H_test.shape[0], size=count, replace=False)
    phases = np.exp(
        2j * np.pi * rng.random((H_test.shape[1], random_draws))
    )
    random_gain = np.max(np.abs(H_test[sample_rows, :] @ phases), axis=0)
    return {
        "lambda_test": heldout_lambda,
        "adversarial_gain": adversarial,
        "adversarial_identity_error": abs(adversarial - heldout_lambda)
        / max(heldout_lambda, np.finfo(float).tiny),
        "random_gain_median": float(np.median(random_gain)),
        "random_gain_q95": float(np.quantile(random_gain, 0.95)),
        "random_gain_max": float(np.max(random_gain)),
    }


def configuration_row(
    *,
    method: str,
    seed: int,
    n: int,
    tau: float,
    A_train: np.ndarray,
    A_test: np.ndarray,
    rows: np.ndarray,
    exchanges_stage: int,
    exchanges_total: int,
    random_draws: int,
    random_rows: int,
) -> dict:
    H_train = cardinal_matrix(A_train, rows)
    H_test = evaluate_cardinal_on_test(A_train, A_test, rows)
    rng = np.random.default_rng(seed * 1_000_003 + n * 1009 + sum(map(ord, method)))
    noise = amplification_metrics(H_test, rng, random_draws, random_rows)
    B = A_train[rows, :]
    result = {
        "method": method,
        "seed": seed,
        "n": n,
        "tau": tau,
        "hmax_train": float(np.max(np.abs(H_train))),
        "hmax_test": float(np.max(np.abs(H_test))),
        "lambda_train": float(np.max(np.sum(np.abs(H_train), axis=1))),
        "cond_B": matrix_condition(B),
        "exchanges_stage": exchanges_stage,
        "exchanges_total": exchanges_total,
    }
    result.update(noise)
    return result


def summarize(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    values = [
        "hmax_train", "hmax_test", "lambda_train", "lambda_test",
        "adversarial_gain", "random_gain_median", "random_gain_q95",
        "random_gain_max", "cond_B", "exchanges_stage", "exchanges_total",
    ]
    rows = []
    for group_key, group in frame.groupby(keys, dropna=False):
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        item = dict(zip(keys, group_key))
        item["runs"] = len(group)
        for value in values:
            item[f"{value}_median"] = group[value].median()
            item[f"{value}_q25"] = group[value].quantile(0.25)
            item[f"{value}_q75"] = group[value].quantile(0.75)
        rows.append(item)
    return pd.DataFrame(rows)


def line_with_band(ax, frame: pd.DataFrame, value: str, method: str) -> None:
    group = frame[frame.method == method].groupby("n")[value]
    median = group.median()
    q25 = group.quantile(0.25)
    q75 = group.quantile(0.75)
    x = median.index.to_numpy()
    ax.plot(
        x, median.to_numpy(), color=COLORS[method], marker=MARKERS[method],
        linewidth=1.5, markersize=4, label=method,
    )
    ax.fill_between(x, q25.to_numpy(), q75.to_numpy(), color=COLORS[method], alpha=0.14)


def save_figure(fig, output: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(output / f"{stem}.pdf")
    fig.savefig(output / f"{stem}.png", dpi=220)
    fig.savefig(output / f"{stem}.eps")
    plt.close(fig)


def plot_results(raw: pd.DataFrame, tau_raw: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method in METHOD_ORDER:
        line_with_band(axes[0], raw, "adversarial_gain", method)
        line_with_band(axes[1], raw, "random_gain_q95", method)
    axes[0].set_ylabel(r"adversarial gain $\|I_n\delta\|_\infty/\|\delta\|_\infty$")
    axes[1].set_ylabel("95th-percentile random-phase gain")
    for ax in axes:
        ax.set_xlabel(r"rational atoms $n$")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)
    save_figure(fig, output, "noise_amplification_vs_rank")

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for method in METHOD_ORDER:
        line_with_band(axes[0], raw, "cond_B", method)
    axes[0].set_yscale("log")
    axes[0].set_xlabel(r"rational atoms $n$")
    axes[0].set_ylabel(r"interpolation condition $\kappa_2(B)$")
    axes[0].grid(True, which="both", alpha=0.25)
    axes[0].legend(fontsize=8)

    grouped = tau_raw.groupby("tau")
    gain = grouped.adversarial_gain.median()
    exchanges = grouped.exchanges_total.median()
    axes[1].plot(exchanges, gain, marker="o", color=COLORS["Post-S-EIM"])
    for tau, x, y in zip(gain.index, exchanges.to_numpy(), gain.to_numpy()):
        axes[1].annotate(rf"$\tau={tau:g}$", (x, y), xytext=(4, 4), textcoords="offset points", fontsize=8)
    axes[1].set_xlabel("median exchanges at n=80")
    axes[1].set_ylabel("median adversarial gain")
    axes[1].grid(True, alpha=0.25)
    save_figure(fig, output, "noise_conditioning_tau_tradeoff")


def write_report(raw: pd.DataFrame, tau_raw: pd.DataFrame, output: Path) -> None:
    nmax = int(raw.n.max())
    final = raw[raw.n == nmax]
    lines = [
        "# Stabilized-EIM adversarial-noise experiment",
        "",
        "## Configuration",
        "",
        f"- {raw.seed.nunique()} paired seeds; maximum rank `{nmax}`.",
        "- Independent selection and verification point sets.",
        "- The fixed-space Standard/Post comparison uses identical atoms and normalization.",
        "- Unit-modulus adversarial noise is chosen from the held-out cardinal vector.",
        "",
        f"## Results at n={nmax}",
        "",
        "| method | adversarial gain | random q95 gain | cond(B) | exchanges |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in METHOD_ORDER:
        group = final[final.method == method]
        lines.append(
            f"| {method} | {group.adversarial_gain.median():.4e} | "
            f"{group.random_gain_q95.median():.4e} | {group.cond_B.median():.4e} | "
            f"{group.exchanges_total.median():.1f} |"
        )

    standard = final[final.method == "Standard EIM"]
    post = final[final.method == "Post-S-EIM"]
    stage = final[final.method == "Stage-S-EIM"]
    adv_post = 1 - post.adversarial_gain.median() / standard.adversarial_gain.median()
    adv_stage = 1 - stage.adversarial_gain.median() / standard.adversarial_gain.median()
    rnd_post = 1 - post.random_gain_q95.median() / standard.random_gain_q95.median()
    lines.extend(
        [
            "",
            "## Findings",
            "",
            f"1. Post-S-EIM reduces the median worst-case noise amplification by `{100*adv_post:.1f}%` at n={nmax} while preserving the trial space.",
            f"2. Stage-S-EIM reduces the median worst-case amplification by `{100*adv_stage:.1f}%`, but includes changes to later selected atoms.",
            f"3. The Post-S-EIM reduction in the 95th-percentile random-phase gain is `{100*rnd_post:.1f}%`. This comparison shows whether the safeguard mainly protects against coherent worst-case perturbations or also benefits typical noise.",
            "4. Every constructed adversarial perturbation realizes the held-out Lebesgue constant to the prescribed numerical tolerance.",
            "5. The experiment validates interpolation robustness only; it does not imply improved conditioning of an unrelated Galerkin, LSQ, or nonlinear readout.",
            "",
            "## Threshold sweep at n=80",
            "",
            "| tau | adversarial gain | cond(B) | exchanges |",
            "|---:|---:|---:|---:|",
        ]
    )
    for tau, group in tau_raw.groupby("tau"):
        lines.append(
            f"| {tau:g} | {group.adversarial_gain.median():.4e} | "
            f"{group.cond_B.median():.4e} | {group.exchanges_total.median():.1f} |"
        )
    lines.append("")
    (output / "ADVERSARIAL_NOISE_REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def run(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame]:
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if args.quick:
        seeds = range(1, 3)
        n_values = [10, 20]
        n_train, n_test = 512, 4096
        random_draws, random_rows = 16, 1024
        tau_values = [1.01, 1.05]
    else:
        seeds = range(1, 11)
        n_values = [10, 20, 40, 60, 80]
        n_train, n_test = 2048, 32768
        random_draws, random_rows = 64, 8192
        tau_values = [1.01, 1.05, 1.2, 2.0]
    nmax = max(n_values)
    tau = 1.05
    records: list[dict] = []
    tau_records: list[dict] = []

    for seed in seeds:
        print(f"[noise] selecting seed {seed}", flush=True)
        train = sobol_points(n_train, seed + 73000)
        test = sobol_points(n_test, seed + 91000)
        standard = select_randomized_eim(train, test, nmax, seed, stage_tau=None)
        stage = select_randomized_eim(train, test, nmax, seed, stage_tau=tau)

        for n in n_values:
            At = standard["A_train"][:, :n]
            Av = standard["A_test"][:, :n]
            standard_rows = standard["row_history"][n - 1]
            post = stabilize_points(At, standard_rows, tau)
            stage_rows = stage["row_history"][n - 1]
            configurations = [
                ("Standard EIM", At, Av, standard_rows, 0, 0, np.nan),
                ("Post-S-EIM", At, Av, post.rows, len(post.exchanges), len(post.exchanges), tau),
                (
                    "Stage-S-EIM", stage["A_train"][:, :n], stage["A_test"][:, :n],
                    stage_rows, int(stage["exchanges"][n - 1]),
                    int(np.sum(stage["exchanges"][:n])), tau,
                ),
                ("CPQR", At, Av, cpqr_rows(At), 0, 0, np.nan),
            ]
            for method, Atrain, Atest, rows, stage_count, total_count, threshold in configurations:
                records.append(
                    configuration_row(
                        method=method, seed=seed, n=n, tau=threshold,
                        A_train=Atrain, A_test=Atest, rows=rows,
                        exchanges_stage=stage_count, exchanges_total=total_count,
                        random_draws=random_draws, random_rows=random_rows,
                    )
                )

        # Fixed-space threshold sweep at the maximum rank.
        At = standard["A_train"][:, :nmax]
        Av = standard["A_test"][:, :nmax]
        initial = standard["row_history"][nmax - 1]
        for threshold in tau_values:
            post = stabilize_points(At, initial, threshold)
            tau_records.append(
                configuration_row(
                    method="Post-S-EIM", seed=seed, n=nmax, tau=threshold,
                    A_train=At, A_test=Av, rows=post.rows,
                    exchanges_stage=len(post.exchanges),
                    exchanges_total=len(post.exchanges),
                    random_draws=random_draws, random_rows=random_rows,
                )
            )

    raw = pd.DataFrame(records)
    tau_raw = pd.DataFrame(tau_records)
    stable = raw[raw.method.isin(["Post-S-EIM", "Stage-S-EIM"])]
    if not np.all(stable.hmax_train <= stable.tau * (1 + 2e-10)):
        raise AssertionError("A stabilized run violated the training cardinal threshold")
    if not np.all(stable.lambda_train <= stable.tau * stable.n * (1 + 2e-10)):
        raise AssertionError("A stabilized run violated the discrete Lebesgue bound")
    if raw.adversarial_identity_error.max() > 1e-10:
        raise AssertionError("Adversarial noise failed to realize the held-out Lebesgue constant")

    raw.to_csv(output / "adversarial_noise_raw.csv", index=False)
    tau_raw.to_csv(output / "tau_sweep_raw.csv", index=False)
    summarize(raw, ["method", "n"]).to_csv(output / "adversarial_noise_summary.csv", index=False)
    summarize(tau_raw, ["tau", "n"]).to_csv(output / "tau_sweep_summary.csv", index=False)
    plot_results(raw, tau_raw, output)
    write_report(raw, tau_raw, output)
    metadata = {
        "quick": args.quick,
        "seeds": list(seeds),
        "n_values": n_values,
        "n_train": n_train,
        "n_test": n_test,
        "random_draws": random_draws,
        "random_rows": random_rows,
        "tau": tau,
        "max_adversarial_identity_error": float(raw.adversarial_identity_error.max()),
    }
    (output / "run_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return raw, tau_raw


def main() -> None:
    args = parse_args()
    run(args)
    print(f"Saved experiment to {args.output_dir}")


if __name__ == "__main__":
    main()
