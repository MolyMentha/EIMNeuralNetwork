"""Generate publication-quality 3-panel figure for the P0 L-shape multiscale Galerkin study."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def load_summary():
    with (HERE / "summary.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    proto = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    return rows, proto


def get_series(rows, regime, method, metric):
    sub = sorted(
        [r for r in rows if r["regime"] == regime and r["method"] == method],
        key=lambda x: int(x["rank"]),
    )
    ranks = [int(r["rank"]) for r in sub]
    med = [float(r[f"{metric}_med"]) for r in sub]
    q25 = [float(r[f"{metric}_q25"]) for r in sub]
    q75 = [float(r[f"{metric}_q75"]) for r in sub]
    return ranks, med, q25, q75


def main():
    rows, proto = load_summary()
    ranks = proto["ranks"]

    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.2,
        "axes.labelsize": 9.2,
        "axes.titlesize": 9.8,
        "legend.fontsize": 7.1,
        "xtick.labelsize": 8.3,
        "ytick.labelsize": 8.3,
        "axes.linewidth": 0.8,
    })

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.75), constrained_layout=True)

    # ------------------------------------------------------------------
    # Panel (a): Relative |H^1| error vs pure P2 AFEM (Fixed-sep vs L1)
    # ------------------------------------------------------------------
    ax = axes[0]
    r_f, m_f, q25_f, q75_f = get_series(rows, "fixed_sep", "standard", "relH1_svd")
    ax.semilogy(r_f, m_f, color="#7f7f7f", marker="x", ls=":", lw=1.4, ms=5.0,
                label="Fixed-sep EIM (no $S_1$)")
    ax.fill_between(r_f, q25_f, q75_f, color="#7f7f7f", alpha=0.10)

    styles_err = [
        ("rfm",           "L1 RFM (SVD only)",   "#9467bd", "D", ":"),
        ("standard",      "L1 Standard / Post",  "#444444", "o", "--"),
        ("stage",         "L1 Stage-S-EIM",      "#d62728", "^", "-"),
    ]
    for meth, lab, col, mk, ls in styles_err:
        rs, med, q25, q75 = get_series(rows, "multiscale_s1", meth, "relH1_svd")
        ax.semilogy(rs, med, color=col, marker=mk, ls=ls, lw=1.5, ms=4.6, label=lab)
        ax.fill_between(rs, q25, q75, color=col, alpha=0.11)

    ax.set_xticks(ranks)
    ax.set_xlabel("Real trial dimension $n$")
    ax.set_ylabel(r"Relative $|H^1|$ error (vs. $P_2$ AFEM)")
    ax.set_title("(a) L-shape Ritz\u2013Galerkin accuracy")
    ax.grid(True, which="both", alpha=0.25, ls="--")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92)

    # ------------------------------------------------------------------
    # Panel (b): Galerkin stiffness-matrix condition number kappa_2(K)
    # ------------------------------------------------------------------
    ax = axes[1]
    # Raw atom basis K_raw
    for meth, lab, col, mk, ls in [
        ("rfm",      r"RFM $\kappa_2(K_{\mathrm{raw}})$",          "#9467bd", "D", ":"),
        ("standard", r"Std EIM $\kappa_2(K_{\mathrm{raw}})$",      "#8c564b", "x", "--"),
        ("stage",    r"Stage-S-EIM $\kappa_2(K_{\mathrm{raw}})$",  "#e377c2", "+", "-."),
    ]:
        rs, med, q25, q75 = get_series(rows, "multiscale_s1", meth, "cond_Kraw")
        ax.semilogy(rs, med, color=col, marker=mk, ls=ls, lw=1.3, ms=4.5, label=lab)

    # EIM cardinal (nodal) basis K_card
    for meth, lab, col, mk, ls in [
        ("standard",      r"Std EIM $\kappa_2(K_{\mathrm{card}})$",    "#444444", "o", "--"),
        ("post",          r"Post-S-EIM $\kappa_2(K_{\mathrm{card}})$", "#1f77b4", "s", "-"),
        ("stage",         r"Stage-S-EIM $\kappa_2(K_{\mathrm{card}})$","#d62728", "^", "-"),
        ("qdeim_guarded", r"Q-DEIM+exch $\kappa_2(K_{\mathrm{card}})$","#2ca02c", "v", "-."),
    ]:
        rs, med, q25, q75 = get_series(rows, "multiscale_s1", meth, "cond_Kcard")
        ax.semilogy(rs, med, color=col, marker=mk, ls=ls, lw=1.55, ms=4.5, label=lab)
        ax.fill_between(rs, q25, q75, color=col, alpha=0.10)

    ax.axhline(1e16, color="#888888", ls=":", lw=0.9)
    ax.text(102, 3.0e16, "FP64 Cholesky limit", fontsize=6.7, color="#555555")
    ax.set_ylim(8.0, 2.0e26)
    ax.set_xticks(ranks)
    ax.set_xlabel("Real trial dimension $n$")
    ax.set_ylabel(r"Stiffness condition number $\kappa_2(K)$")
    ax.set_title(r"(b) Raw vs. nodal Galerkin $\kappa_2(K)$")
    ax.grid(True, which="both", alpha=0.25, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92, ncol=1, fontsize=6.3, handlelength=2.1)

    # ------------------------------------------------------------------
    # Panel (c): Disjoint-probe Lebesgue constant Lambda_n(Z)
    # ------------------------------------------------------------------
    ax = axes[2]
    styles_lam = [
        ("standard",      "Standard EIM",      "#444444", "o", "--"),
        ("post",          "Post-S-EIM",        "#1f77b4", "s", "-"),
        ("stage",         "Stage-S-EIM",       "#d62728", "^", "-"),
        ("qdeim",         "Q-DEIM",            "#ff7f0e", "D", ":"),
        ("qdeim_guarded", "Q-DEIM + exchange", "#2ca02c", "v", "-."),
    ]
    for meth, lab, col, mk, ls in styles_lam:
        rs, med, q25, q75 = get_series(rows, "multiscale_s1", meth, "lambda_probe")
        ax.plot(rs, med, color=col, marker=mk, ls=ls, lw=1.5, ms=4.5, label=lab)
        ax.fill_between(rs, q25, q75, color=col, alpha=0.11)

    ax.set_xticks(ranks)
    ax.set_xlabel("Real trial dimension $n$")
    ax.set_ylabel(r"Independent-probe $\widetilde\Lambda_n(Z)$")
    ax.set_title("(c) L-shape interpolation stability (L1)")
    ax.grid(True, alpha=0.28, ls="--")
    ax.legend(loc="upper left", frameon=True, framealpha=0.92)

    out_pdf = HERE / "lshape_multiscale_galerkin.pdf"
    out_png = HERE / "lshape_multiscale_galerkin.png"
    cmame_pdf = HERE.parent.parent / "versions" / "cmame" / "lshape_multiscale_galerkin.pdf"
    fig.savefig(out_pdf, dpi=300)
    fig.savefig(out_png, dpi=220)
    fig.savefig(cmame_pdf, dpi=300)
    print(f"Saved {out_pdf} and {cmame_pdf}")


if __name__ == "__main__":
    main()
