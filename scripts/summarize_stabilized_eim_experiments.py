#!/usr/bin/env python
"""Validate, summarize, and plot the complete stabilized-EIM experiments."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "stabilized_eim_full"
PDE = RESULTS / "pde"
FIGURES = RESULTS / "figures"

METHODS = ["Standard EIM", "Post-S-EIM", "Stage-S-EIM"]
COLORS = {
    "Standard EIM": "#0072B2",
    "Post-S-EIM": "#E69F00",
    "Stage-S-EIM": "#009E73",
}
MARKERS = {"Standard EIM": "o", "Post-S-EIM": "s", "Stage-S-EIM": "^"}
PROBLEM_LABEL = {
    "smooth_cubic_poisson": "Smooth cubic Poisson",
    "lshape_poisson": "L-shaped Poisson",
    "nonlinear_diffusion": "Nonlinear diffusion",
}


def quantile_summary(frame: pd.DataFrame, keys: list[str], values: list[str]) -> pd.DataFrame:
    records = []
    for group_keys, group in frame.groupby(keys, dropna=False):
        if not isinstance(group_keys, tuple):
            group_keys = (group_keys,)
        row = dict(zip(keys, group_keys))
        row["runs"] = len(group)
        for value in values:
            row[f"{value}_median"] = group[value].median()
            row[f"{value}_q25"] = group[value].quantile(0.25)
            row[f"{value}_q75"] = group[value].quantile(0.75)
        records.append(row)
    return pd.DataFrame(records)


def validate(diagnostics: pd.DataFrame, errors: pd.DataFrame) -> dict:
    expected_diag = 3 * 10 * 6 * 3
    expected_errors = 10 * 6 * (3 * 2 + 3 * 1 + 3 * 3)
    assert len(diagnostics) == expected_diag, (len(diagnostics), expected_diag)
    assert len(errors) == expected_errors, (len(errors), expected_errors)
    stable = diagnostics[diagnostics.selector.isin(["Post-S-EIM", "Stage-S-EIM"])]
    assert np.all(stable.hmaxTrain <= stable.tau * (1 + 2e-9))
    assert np.all(stable.lambdaTrain <= stable.tau * stable.n * (1 + 2e-9))

    keys = ["problem", "readout", "seed", "n", "alpha"]
    standard = errors[errors.selector == "Standard EIM"].sort_values(keys)
    post = errors[errors.selector == "Post-S-EIM"].sort_values(keys)
    for value in ["relL2", "relH1", "residual", "readoutCondition"]:
        left = standard[value].to_numpy()
        right = post[value].to_numpy()
        assert np.allclose(left, right, equal_nan=True)
    return {
        "diagnostic_rows": len(diagnostics),
        "error_rows": len(errors),
        "max_stable_train_ratio": float(
            np.max(stable.lambdaTrain / (stable.tau * stable.n))
        ),
        "max_stable_hmax_ratio": float(np.max(stable.hmaxTrain / stable.tau)),
        "post_error_identity": True,
    }


def line_with_iqr(ax, frame: pd.DataFrame, value: str, method: str) -> None:
    group = frame[frame.selector == method].groupby("n")[value]
    median = group.median()
    q25 = group.quantile(0.25)
    q75 = group.quantile(0.75)
    x = median.index.to_numpy()
    ax.plot(
        x, median.to_numpy(), color=COLORS[method], marker=MARKERS[method],
        linewidth=1.5, markersize=4, label=method,
    )
    ax.fill_between(x, q25.to_numpy(), q75.to_numpy(), color=COLORS[method], alpha=0.14)


def save_figure(fig, stem: str) -> None:
    fig.tight_layout()
    for extension in ["pdf", "png", "eps"]:
        kwargs = {"dpi": 220} if extension == "png" else {}
        fig.savefig(FIGURES / f"{stem}.{extension}", **kwargs)
    plt.close(fig)


def plot_lebesgue(diagnostics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3), sharey=False)
    for ax, problem in zip(axes, PROBLEM_LABEL):
        data = diagnostics[diagnostics.problem == problem]
        for method in METHODS:
            line_with_iqr(ax, data, "lambdaTest", method)
        ax.set_title(PROBLEM_LABEL[problem])
        ax.set_xlabel(r"atoms $n$")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel(r"held-out Lebesgue constant $\Lambda_n$")
    axes[0].legend(fontsize=8)
    save_figure(fig, "pde_lebesgue_constants")


def representative_errors(errors: pd.DataFrame) -> pd.DataFrame:
    smooth = errors[(errors.problem == "smooth_cubic_poisson") & (errors.readout == "Galerkin")]
    lshape = errors[errors.problem == "lshape_poisson"]
    nonlinear = errors[(errors.problem == "nonlinear_diffusion") & (errors.alpha == 10)]
    return pd.concat([smooth, lshape, nonlinear], ignore_index=True)


def plot_errors(errors: pd.DataFrame) -> None:
    data = representative_errors(errors)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex="col")
    for column, problem in enumerate(PROBLEM_LABEL):
        subset = data[data.problem == problem]
        # Post-S-EIM has exactly the same PDE coefficients as Standard EIM.
        for method in ["Standard EIM", "Stage-S-EIM"]:
            line_with_iqr(axes[0, column], subset, "relL2", method)
            line_with_iqr(axes[1, column], subset, "relH1", method)
        axes[0, column].set_title(PROBLEM_LABEL[problem])
        for row in range(2):
            axes[row, column].set_yscale("log")
            axes[row, column].grid(True, which="both", alpha=0.25)
        axes[1, column].set_xlabel(r"atoms $n$")
    axes[0, 0].set_ylabel(r"relative $L^2$ error")
    axes[1, 0].set_ylabel(r"relative $H^1$ error")
    axes[0, 0].legend(fontsize=8)
    axes[0, 2].text(
        0.04, 0.06, r"nonlinear case: $\alpha=10$", transform=axes[0, 2].transAxes,
        fontsize=8,
    )
    save_figure(fig, "pde_error_curves")


def plot_conditioning(diagnostics: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.3))
    for ax, problem in zip(axes, PROBLEM_LABEL):
        data = diagnostics[diagnostics.problem == problem]
        for method in METHODS:
            line_with_iqr(ax, data, "condB", method)
        ax.set_title(PROBLEM_LABEL[problem])
        ax.set_xlabel(r"atoms $n$")
        ax.set_yscale("log")
        ax.grid(True, which="both", alpha=0.25)
    axes[0].set_ylabel(r"interpolation matrix $\kappa_2(B)$")
    axes[0].legend(fontsize=8)
    save_figure(fig, "pde_interpolation_conditioning")


def paired_ratio_summary(errors: pd.DataFrame) -> pd.DataFrame:
    keys = ["problem", "readout", "alpha", "seed", "n"]
    pivot = errors[errors.selector.isin(["Standard EIM", "Stage-S-EIM"])].pivot(
        index=keys, columns="selector", values=["relL2", "relH1"]
    )
    rows = []
    grouped_keys = ["problem", "readout", "alpha", "n"]
    for group_key, group in pivot.groupby(level=grouped_keys, dropna=False):
        row = dict(zip(grouped_keys, group_key))
        for norm in ["relL2", "relH1"]:
            ratio = group[(norm, "Stage-S-EIM")] / group[(norm, "Standard EIM")]
            row[f"{norm}_ratio_median"] = ratio.median()
            row[f"{norm}_ratio_q25"] = ratio.quantile(0.25)
            row[f"{norm}_ratio_q75"] = ratio.quantile(0.75)
        rows.append(row)
    return pd.DataFrame(rows)


def fmt(value: float) -> str:
    return "--" if pd.isna(value) else f"{value:.3e}"


def write_report(
    diagnostics: pd.DataFrame,
    errors: pd.DataFrame,
    checks: dict,
    core: pd.DataFrame,
) -> None:
    n = 50
    diag_n = diagnostics[diagnostics.n == n]
    error_n = errors[errors.n == n]
    rows = [
        "# Complete stabilized-EIM experiment report",
        "",
        "## Scope and validation",
        "",
        "- Exact bad example: dimensions 2--30; Standard EIM reproduced `2^n-1`, and one exchange returned `Lambda=1`.",
        "- Rational fixed-space/stagewise experiment: 10 paired seeds, maximum rank 50, independent 32,768-point test set.",
        "- Grid certification: up to 16,384 training points and 131,072 independent test points.",
        "- PDE experiment: three problems, 10 paired seeds, ranks 5, 10, 20, 30, 40, and 50.",
        f"- Maximum observed stabilized training ratio `Lambda/(tau*n)`: {checks['max_stable_train_ratio']:.6f}.",
        f"- Maximum observed stabilized cardinal ratio `hmax/tau`: {checks['max_stable_hmax_ratio']:.6f}.",
        "- Post-S-EIM PDE errors agree exactly with Standard EIM because the PDE coefficient readout does not use interpolation points.",
        "",
        "## Rational fixed-space interpolation at n=50",
        "",
        "| method | held-out Lambda (median) | relative L2 (median) | cond(B) (median) | exchanges (median) |",
        "|---|---:|---:|---:|---:|",
    ]
    fixed = core[(core.experiment == "fixed-space") & (core.n == n)]
    for method in ["Standard EIM", "Post-S-EIM", "CPQR"]:
        group = fixed[fixed.method == method]
        rows.append(
            f"| {method} | {fmt(group.lambda_test.median())} | "
            f"{fmt(group.relative_l2.median())} | {fmt(group.cond_B.median())} | "
            f"{group.exchanges.median():.1f} |"
        )

    rows.extend([
        "",
        "## PDE stability diagnostics at n=50",
        "",
        "| problem | selector | held-out Lambda | hmax test | cond(B) | cumulative exchanges |",
        "|---|---|---:|---:|---:|---:|",
    ])
    for problem in PROBLEM_LABEL:
        for method in METHODS:
            group = diag_n[(diag_n.problem == problem) & (diag_n.selector == method)]
            rows.append(
                f"| {PROBLEM_LABEL[problem]} | {method} | "
                f"{fmt(group.lambdaTest.median())} | {fmt(group.hmaxTest.median())} | "
                f"{fmt(group.condB.median())} | {group.exchangesTotal.median():.1f} |"
            )

    rows.extend([
        "",
        "## PDE errors at n=50",
        "",
        "The table uses Galerkin for both Poisson problems and Picard--LSQ with `alpha=10` for nonlinear diffusion.",
        "",
        "| problem | selector | relative L2 | relative H1 | residual |",
        "|---|---|---:|---:|---:|",
    ])
    filters = {
        "smooth_cubic_poisson": (error_n.readout == "Galerkin"),
        "lshape_poisson": (error_n.problem == "lshape_poisson"),
        "nonlinear_diffusion": (
            (error_n.problem == "nonlinear_diffusion") & (error_n.alpha == 10)
        ),
    }
    for problem in PROBLEM_LABEL:
        base = error_n[error_n.problem == problem]
        if problem == "smooth_cubic_poisson":
            base = base[base.readout == "Galerkin"]
        elif problem == "nonlinear_diffusion":
            base = base[base.alpha == 10]
        for method in ["Standard EIM", "Stage-S-EIM"]:
            group = base[base.selector == method]
            rows.append(
                f"| {PROBLEM_LABEL[problem]} | {method} | "
                f"{fmt(group.relL2.median())} | {fmt(group.relH1.median())} | "
                f"{fmt(group.residual.median())} |"
            )

    rows.extend([
        "",
        "## Main findings",
        "",
        "1. The determinant-exchange safeguard passed every finite-grid theorem check. The held-out cardinal maxima were also close to the training maxima, so no serious off-grid spike was observed at the tested resolutions.",
        "2. On the fixed rational spaces, Post-S-EIM reduced the median held-out Lebesgue constant and interpolation-matrix condition number. It also reduced the median interpolation error in this target test, although this error reduction is empirical rather than guaranteed by the theorem.",
        "3. In all three PDEs, point-only stabilization leaves the current trial space and PDE coefficients unchanged. Its PDE error is therefore exactly unchanged, despite a clear reduction in interpolation amplification.",
        "4. Stage-S-EIM changes later greedy snapshots. For the two Poisson problems its rank-50 median errors are essentially the same as Standard EIM, while its Lebesgue constants are substantially smaller. This demonstrates stability without sacrificing approximation accuracy.",
        "5. For nonlinear diffusion, Stage-S-EIM improves several intermediate-rank cases but is slightly less accurate at rank 50. All rank-50 Picard runs end at `stalled` or `maxIter`; the exchange theorem does not control this nonlinear solver behavior.",
        "6. Lebesgue stabilization also tends to reduce `cond(B)`, but it does not make the Galerkin/LSQ readout condition number uniformly bounded. These are distinct conditioning questions and should remain separate in the paper.",
        "",
        "## Defensible paper claim",
        "",
        "> The exchange safeguard converts the exponential worst-case interpolation amplification into a certified linear finite-grid bound while preserving the current trial space. Across rational dictionaries and three PDE benchmarks, it substantially reduces held-out Lebesgue constants and interpolation-matrix conditioning without degrading the Poisson approximation plateau. Downstream PDE accuracy changes only when stagewise stabilization alters future greedy spaces, and nonlinear-solver convergence remains a separate issue.",
        "",
    ])
    (RESULTS / "FULL_EXPERIMENT_REPORT.md").write_text("\n".join(rows), encoding="utf-8")


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    diagnostics = pd.read_csv(PDE / "pde_diagnostics.csv")
    errors = pd.read_csv(PDE / "pde_errors.csv")
    core = pd.read_csv(RESULTS / "e1_e2_rational_metrics.csv")
    checks = validate(diagnostics, errors)
    diagnostics_summary = quantile_summary(
        diagnostics,
        ["problem", "selector", "n"],
        ["hmaxTrain", "hmaxTest", "lambdaTrain", "lambdaTest", "condB", "exchangesTotal"],
    )
    errors_summary = quantile_summary(
        errors,
        ["problem", "readout", "alpha", "selector", "n"],
        ["relL2", "relH1", "residual", "readoutCondition", "iterations"],
    )
    ratios = paired_ratio_summary(errors)
    diagnostics_summary.to_csv(RESULTS / "pde_diagnostics_summary.csv", index=False)
    errors_summary.to_csv(RESULTS / "pde_errors_summary.csv", index=False)
    ratios.to_csv(RESULTS / "pde_stage_vs_standard_ratios.csv", index=False)
    plot_lebesgue(diagnostics)
    plot_errors(errors)
    plot_conditioning(diagnostics)
    write_report(diagnostics, errors, checks, core)
    print(RESULTS / "FULL_EXPERIMENT_REPORT.md")


if __name__ == "__main__":
    main()
