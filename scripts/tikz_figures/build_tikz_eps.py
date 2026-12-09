"""Generate all six manuscript figures via standalone TikZ/pgfplots and convert to EPS.

All plotted curves, quantiles, and fields are loaded directly from the audited project
datasets with zero hard-coded approximations. Shaded IQR bands use solid light tints
drawn on the background layer (no alpha transparency) so the resulting EPS files are
100% vector PostScript for all curve plots and compatible with both pdflatex+epstopdf
and latex+dvips+ps2pdf.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

REPO = Path(r"c:\Users\Amir092\OneDrive\桌面\EIM_PDE")
OUT_DIR = REPO / "scripts" / "tikz_figures" / "build"
TEX_DIR = REPO / "scripts" / "tikz_figures" / "tex"
EPS_DIR = REPO / "versions" / "cmame"
PREVIEW_DIR = Path(
    r"C:\Users\Amir092\.gemini\antigravity\brain\13fb4223-8cc5-4512-92fd-1db94659400d\scratch\tikz_eps_preview"
)

# Exact MATLAB parula 16-stop RGB table (0..1) for exact colormap match
PARULA_STOPS = np.array([
    [0.2422, 0.1504, 0.6603],
    [0.2738, 0.2356, 0.8588],
    [0.2810, 0.3228, 0.9579],
    [0.2330, 0.4366, 0.9990],
    [0.1786, 0.5289, 0.9682],
    [0.1419, 0.6194, 0.9039],
    [0.0954, 0.6956, 0.8555],
    [0.0365, 0.7471, 0.7681],
    [0.1656, 0.7850, 0.6186],
    [0.3774, 0.8027, 0.4658],
    [0.6134, 0.7932, 0.3401],
    [0.8224, 0.7524, 0.2512],
    [0.9765, 0.7289, 0.2392],
    [0.9922, 0.8087, 0.1795],
    [0.9628, 0.9035, 0.1476],
    [0.9769, 0.9839, 0.0805],
], dtype=float)


def clean_env() -> dict[str, str]:
    env = os.environ.copy()
    parts = [p for p in env.get("PATH", "").split(";") if p and not p.rstrip("\\").lower().endswith(".exe")]
    miktex = os.path.join(env.get("LOCALAPPDATA", ""), "Programs", "MiKTeX", "miktex", "bin", "x64")
    env["PATH"] = miktex + ";" + ";".join(parts)
    return env


def coords_str(xs, ys) -> str:
    return " ".join(f"({float(x):g},{float(y):.8g})" for x, y in zip(xs, ys))


def band_poly_str(xs, q25, q75) -> str:
    fwd = [f"({float(x):g},{float(y):.8g})" for x, y in zip(xs, q25)]
    bwd = [f"({float(x):g},{float(y):.8g})" for x, y in zip(reversed(list(xs)), reversed(list(q75)))]
    return " ".join(fwd + bwd)


def hex_to_rgb_def(name: str, hex_str: str) -> str:
    h = hex_str.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return rf"\definecolor{{{name}}}{{RGB}}{{{r},{g},{b}}}"


COMMON_PREAMBLE = r"""\documentclass[tikz,border=2pt]{standalone}
\usepackage{amsmath,amssymb}
\usepackage{pgfplots}
\pgfplotsset{compat=1.18}
\usetikzlibrary{calc}
\usepgfplotslibrary{groupplots}
\pgfplotsset{
  every axis/.append style={
    font=\footnotesize,
    label style={font=\footnotesize},
    tick label style={font=\scriptsize},
    title style={font=\footnotesize, yshift=-2pt},
    legend style={font=\scriptsize, draw=none, fill=none, cells={anchor=west}},
    axis line style={line width=0.6pt, black!80},
    tick style={line width=0.5pt, black!75},
    major grid style={line width=0.35pt, black!12},
    minor grid style={line width=0.25pt, black!6},
    grid=major,
    axis x line*=bottom,
    axis y line*=left,
    axis on top,
  }
}
"""


def build_fig1_rational() -> str:
    here = REPO / "results"
    base = pd.read_csv(here / "stabilized_eim_full" / "e1_e2_rational_metrics.csv")
    new = pd.read_csv(here / "cmame_qdeim_guard" / "paired_metrics.csv")
    methods = ["Standard EIM", "Stage-S-EIM", "Q-DEIM", "Q-DEIM+guard"]
    df = pd.concat([base, new[(new.experiment == "rational") & new.method.isin(methods[-2:])]], ignore_index=True)

    styles = [
        ("Standard EIM", "Standard EIM", "cStd", "#595959", "solid", "o"),
        ("Stage-S-EIM", r"Stage-S-EIM", "cStage", "#0068A8", "solid", "triangle*"),
        ("Q-DEIM", "Q-DEIM", "cQdeim", "#CC6600", "dashed", "diamond*"),
        ("Q-DEIM+guard", "Q-DEIM + safeguard", "cGuard", "#822C63", "dashdotted", "pentagon*"),
    ]
    cdefs = "\n".join(hex_to_rgb_def(cname, hx) for _, _, cname, hx, _, _ in styles)

    def plots_for(col: str, add_legend: bool) -> str:
        lines = []
        for m, lbl, cname, _, ls, mk in styles:
            gp = df[df.method == m].groupby("n")[col].median().sort_index()
            assert len(gp) > 0
            lines.append(
                f"\\addplot[color={cname}, line width=1.1pt, {ls}, mark={mk}, mark size=1.8pt, mark options={{solid, fill=white}}] coordinates {{{coords_str(gp.index, gp.values)}}};"
            )
            if add_legend:
                lines.append(f"\\addlegendentry{{{lbl}}}")
        return "\n".join(lines)

    return COMMON_PREAMBLE + cdefs + r"""
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.6cm},
  width=6.6cm, height=4.8cm,
  ymode=log,
  yminorticks=true,
  yminorgrids=true,
  xlabel={$n$},
  xtick={5,10,15,20,25,30,35,40,45,50},
  xmin=3, xmax=52,
]
\nextgroupplot[
  ylabel={$\widetilde{\Lambda}_n$},
  ytick={1,10},
  ymin=1, ymax=25,
  legend to name=ratleg,
  legend columns=4,
  legend style={column sep=6pt, /tikz/every even column/.append style={column sep=8pt}},
]
""" + plots_for("lambda_test", True) + r"""
\nextgroupplot[
  ylabel={$\|f-\Pi_n f\|_{L^2}/\|f\|_{L^2}$},
  ytick={0.1,1},
  ymin=0.06, ymax=1.2,
]
""" + plots_for("relative_l2", False) + r"""
\end{groupplot}
\node[anchor=south, yshift=6pt] at ($(group c1r1.north)!0.5!(group c2r1.north)$) {\ref{ratleg}};
\end{tikzpicture}
\end{document}
"""


def build_fig2_rate_transfer() -> str:
    hm = pd.read_csv(r"D:\Matlab Files\EINN\RandomizedPDEEIMFramework\HmBestNTerm\results\hm_dictionary_rate_full_seed20260828.csv")
    tr = pd.read_csv(r"D:\Matlab Files\EINN\RandomizedPDEEIMFramework\HmBestNTerm\results\poisson_hm_transfer_full_seed20260828.csv")
    h2 = hm[(hm["p"] == 2) & (hm["sobolevOrder"] == 2)]

    cdefs = "\n".join([
        hex_to_rgb_def("cGray", "#666666"),
        hex_to_rgb_def("cOrange", "#FF800E"),
        hex_to_rgb_def("cBlue", "#006BA4"),
        hex_to_rgb_def("cPurple", "#5F4690"),
    ])

    hm_styles = [
        ("Cheb-RTS", "Chebyshev", "cGray", "o", 2),
        ("Full-EIM-RTS", "full EIM", "cOrange", "square*", 1),
        ("Rand-EIM-RTS", "randomized EIM", "cBlue", "diamond*", 1),
        ("Random-RTS", "iid random", "cPurple", "triangle*", 2),
    ]
    p1 = []
    for key, lbl, cname, mk, me in hm_styles:
        part = h2[h2["method"] == key].sort_values("rank")
        p1.append(
            f"\\addplot[color={cname}, line width=1.1pt, mark={mk}, mark repeat={me}, mark size=1.8pt, mark options={{solid, fill=white}}] "
            f"coordinates {{{coords_str(part['rank'], part['error'])}}};"
        )
        p1.append(f"\\addlegendentry{{{lbl}}}")

    tr_styles = [
        ("H2-best", r"best fit in $H^2$", "cGray", "o"),
        ("strong-LSQ", "strong LSQ", "cBlue", "diamond*"),
        ("Galerkin", "Galerkin", "cOrange", "square*"),
    ]
    p2 = []
    for key, lbl, cname, mk in tr_styles:
        part = tr[tr["method"] == key].sort_values("rank")
        p2.append(
            f"\\addplot[color={cname}, line width=1.1pt, mark={mk}, mark size=1.9pt, mark options={{solid, fill=white}}] "
            f"coordinates {{{coords_str(part['rank'], part['H2'])}}};"
        )
        p2.append(f"\\addlegendentry{{{lbl}}}")

    return COMMON_PREAMBLE + cdefs + r"""
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.65cm},
  width=6.6cm, height=4.6cm,
  ymode=log,
  xlabel={Number of atoms $n$},
  ylabel={Relative $H^2$ error},
  yminorticks=false,
]
\nextgroupplot[
  title={(a) Dictionary approximation, $p=2$},
  xtick={0,50,100,150,200},
  ytick={1e-13,1e-10,1e-7,1e-4,1e-1},
  ymin=1e-15, ymax=2e-1,
  xmin=-5, xmax=235,
  legend columns=1,
  legend pos=north east,
  legend style={font=\scriptsize, row sep=-1pt, /pgfplots/legend image post style={scale=0.65}},
]
""" + "\n".join(p1) + r"""
\nextgroupplot[
  title={(b) Transfer to the Poisson solver},
  xtick={4,9,16,25},
  ytick={1e-12,1e-10,1e-8,1e-6,1e-4},
  ymin=1e-12, ymax=5e-4,
  xmin=3, xmax=26,
  legend pos=south west,
  legend style={font=\scriptsize, row sep=-1pt, /pgfplots/legend image post style={scale=0.65}},
]
""" + "\n".join(p2) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def build_fig3_lshape() -> str:
    df = pd.read_csv(REPO / "results" / "p0_lshape_multiscale_galerkin" / "summary.csv")
    df_c = pd.read_csv(REPO / "results" / "cauchynn_benchmarks" / "lshape_cauchynn_summary.csv")
    cdefs = "\n".join([
        hex_to_rgb_def("cPinn", "#8c564b"),
        hex_to_rgb_def("cAdam", "#b565d9"),
        hex_to_rgb_def("cLbfgs", "#6a1b9a"),
        hex_to_rgb_def("cStd", "#2c3e50"),
        hex_to_rgb_def("cPost", "#1f77b4"),
        hex_to_rgb_def("cStage", "#d62728"),
        hex_to_rgb_def("cQdeim", "#ff7f0e"),
        hex_to_rgb_def("cGuard", "#2ca02c"),
        hex_to_rgb_def("cRaw", "#a9326b"),
        hex_to_rgb_def("cFix", "#7f8c8d"),
    ])

    def sub(regime: str, method: str) -> pd.DataFrame:
        return df[(df.regime == regime) & (df.method == method)].sort_values("rank")

    def sub_c(regime: str, method: str) -> pd.DataFrame:
        return df_c[(df_c.regime == regime) & (df_c.method == method)].sort_values("rank")

    # Panel (a): bands first (solid light tints -> 100% pure vector EPS!), then lines
    pa = []
    for reg, meth, cname in [
        ("multiscale_s1", "cauchynn_ritz_lbfgs", "cLbfgs"),
    ]:
        s = sub_c(reg, meth)
        pa.append(
            f"\\addplot[draw=none, fill={cname}!15!white, forget plot] coordinates {{{band_poly_str(s['rank'], s['relH1_q25'], s['relH1_q75'])}}} -- cycle;"
        )
    for reg, meth, cname in [
        ("multiscale_s1", "standard", "cStd"),
        ("multiscale_s1", "stage", "cStage"),
    ]:
        s = sub(reg, meth)
        pa.append(
            f"\\addplot[draw=none, fill={cname}!16!white, forget plot] coordinates {{{band_poly_str(s['rank'], s['relH1_svd_q25'], s['relH1_svd_q75'])}}} -- cycle;"
        )
    pa_c_lines = [
        ("fixed_sep", "cauchynn_pinn_lbfgs", "CauchyNN-PINN (L-BFGS)", "cPinn", "densely dashed", "o"),
        ("multiscale_s1", "cauchynn_ritz_adam", "L1 CauchyNN-Ritz (Adam)", "cAdam", "densely dotted", "square"),
        ("multiscale_s1", "cauchynn_ritz_lbfgs", "L1 CauchyNN-Ritz (L-BFGS)", "cLbfgs", "dashdotted", "diamond*"),
    ]
    for reg, meth, lbl, cname, ls, mk in pa_c_lines:
        s = sub_c(reg, meth)
        pa.append(
            f"\\addplot[color={cname}, line width=1.0pt, {ls}, mark={mk}, mark size=1.55pt, mark options={{solid}}] "
            f"coordinates {{{coords_str(s['rank'], s['relH1_med'])}}};"
        )
        pa.append(f"\\addlegendentry{{{lbl}}}")

    pa_lines = [
        ("fixed_sep", "standard", "Fixed-sep EIM (no $S_1$)", "cFix", "dotted", "x"),
        ("multiscale_s1", "standard", "L1 Standard / Post-S-EIM", "cStd", "solid", "*"),
        ("multiscale_s1", "stage", "L1 Stage-S-EIM", "cStage", "solid", "triangle*"),
    ]
    for reg, meth, lbl, cname, ls, mk in pa_lines:
        s = sub(reg, meth)
        pa.append(
            f"\\addplot[color={cname}, line width=1.05pt, {ls}, mark={mk}, mark size=1.6pt, mark options={{solid}}] "
            f"coordinates {{{coords_str(s['rank'], s['relH1_svd_med'])}}};"
        )
        pa.append(f"\\addlegendentry{{{lbl}}}")

    # Panel (b): conditioning
    pb = []
    sc_cond = sub_c("multiscale_s1", "cauchynn_ritz_lbfgs")
    pb.append(
        f"\\addplot[color=cLbfgs, line width=0.95pt, dashdotted, mark=diamond*, mark size=1.45pt, mark options={{solid}}] "
        f"coordinates {{{coords_str(sc_cond['rank'], sc_cond['cond_Kraw_med'])}}};"
    )
    pb.append(r"\addlegendentry{CauchyNN $\kappa_2(K_{\mathrm{raw}})$}")

    pb_lines = [
        ("standard", "cond_Kraw", r"Std $\kappa_2(K_{\mathrm{raw}})$", "cRaw", "dashed", "x"),
        ("stage", "cond_Kraw", r"Stage $\kappa_2(K_{\mathrm{raw}})$", "cRaw!70!white", "dashdotted", "+"),
        ("standard", "cond_Kcard", r"Std $\kappa_2(K_{\mathrm{card}})$", "cStd", "solid", "*"),
        ("post", "cond_Kcard", r"Post $\kappa_2(K_{\mathrm{card}})$", "cPost", "solid", "square*"),
        ("stage", "cond_Kcard", r"Stage $\kappa_2(K_{\mathrm{card}})$", "cStage", "solid", "triangle*"),
        ("qdeim_guarded", "cond_Kcard", r"Q-DEIM+ex $\kappa_2(K_{\mathrm{card}})$", "cGuard", "dashed", "triangle*"),
    ]
    for meth, col, lbl, cname, ls, mk in pb_lines:
        s = sub("multiscale_s1", meth)
        rot = ", rotate=180" if meth == "qdeim_guarded" else ""
        pb.append(
            f"\\addplot[color={cname}, line width=0.95pt, {ls}, mark={mk}, mark size=1.45pt, mark options={{solid{rot}}}] "
            f"coordinates {{{coords_str(s['rank'], s[col + '_med'])}}};"
        )
        pb.append(f"\\addlegendentry{{{lbl}}}")
    pb.append(r"\addplot[black!55, dashed, line width=0.7pt, forget plot] coordinates {(15,1e16) (165,1e16)};")
    pb.append(r"\node[anchor=north east, font=\tiny, text=black!65, fill=white, inner sep=1pt] at (axis cs:163,4.5e15) {FP64 Cholesky limit};")

    # Panel (c): probe Lebesgue constant
    pc = []
    pc_spec = [
        ("standard", "Standard EIM", "cStd", "dashed", "*"),
        ("post", "Post-S-EIM", "cPost", "solid", "square*"),
        ("stage", "Stage-S-EIM", "cStage", "solid", "triangle*"),
        ("qdeim", "Q-DEIM", "cQdeim", "dotted", "diamond*"),
        ("qdeim_guarded", "Q-DEIM + exch.", "cGuard", "dashdotted", "triangle*"),
    ]
    for meth, _, cname, _, _ in pc_spec:
        s = sub("multiscale_s1", meth)
        pc.append(
            f"\\addplot[draw=none, fill={cname}!15!white, forget plot] coordinates {{{band_poly_str(s['rank'], s['lambda_probe_q25'], s['lambda_probe_q75'])}}} -- cycle;"
        )
    for meth, lbl, cname, ls, mk in pc_spec:
        s = sub("multiscale_s1", meth)
        rot = ", rotate=180" if meth == "qdeim_guarded" else ""
        pc.append(
            f"\\addplot[color={cname}, line width=1.0pt, {ls}, mark={mk}, mark size=1.5pt, mark options={{solid{rot}}}] "
            f"coordinates {{{coords_str(s['rank'], s['lambda_probe_med'])}}};"
        )
        pc.append(f"\\addlegendentry{{{lbl}}}")

    return COMMON_PREAMBLE + cdefs + r"""
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=3 by 1, horizontal sep=1.90cm},
  width=5.4cm, height=4.8cm,
  xlabel={Real trial dimension $n$},
  xtick={20,40,80,120,160},
  xmin=15, xmax=166,
  grid=major,
  yminorticks=false,
]
\nextgroupplot[
  title={(a) Accuracy vs.\ $P_2$ AFEM},
  ylabel={Relative $|H^1|$ error (vs.\ $P_2$ AFEM)},
  ymode=log,
  ymin=2e-3, ymax=4.5e-1,
  ytick={2e-3,5e-3,1e-2,2e-2,5e-2,1e-1,3e-1},
  yticklabels={$2\!\times\!10^{-3}$,$5\!\times\!10^{-3}$,$10^{-2}$,$2\!\times\!10^{-2}$,$5\!\times\!10^{-2}$,$10^{-1}$,$3\!\times\!10^{-1}$},
  legend style={
    at={(0.5,-0.27)}, anchor=north, legend columns=1,
    font=\tiny, row sep=-1pt, /pgfplots/legend image post style={scale=0.58}
  },
]
""" + "\n".join(pa) + r"""
\nextgroupplot[
  title={(b) Raw vs.\ nodal $\kappa_2(K)$},
  ylabel={Stiffness condition number $\kappa_2(K)$},
  ymode=log,
  ymin=4e1, ymax=4e27,
  ytick={1e3,1e6,1e9,1e12,1e15,1e18,1e21,1e24,1e27},
  legend style={
    at={(0.5,-0.27)}, anchor=north, legend columns=2,
    font=\tiny, column sep=2.5pt, row sep=-1pt, /pgfplots/legend image post style={scale=0.50}
  },
]
""" + "\n".join(pb) + r"""
\nextgroupplot[
  title={(c) Interpolation stability (L1)},
  ylabel={Independent-probe $\widetilde\Lambda_n(Z)$},
  ymin=0, ymax=68,
  ytick={0,10,20,30,40,50,60},
  legend style={
    at={(0.54,-0.27)}, anchor=north, legend columns=2,
    font=\scriptsize, column sep=3pt, row sep=-1pt, /pgfplots/legend image post style={scale=0.58}
  },
]
""" + "\n".join(pc) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def build_fig4_intrinsic() -> str:
    df = pd.read_csv(REPO / "_archive_unrelated" / "results" / "intrinsic_scaling_raw_summary.csv")
    sel = df[df.method == "randomized EIM"].copy()
    p_data = sel[sel.sweep == "p-sweep"]
    d_data = sel[sel.sweep == "d-sweep"]

    # 6 viridis-like colors matching np.linspace(0.08, 0.92, 6)
    vcolors = ["#471365", "#3b528b", "#21918c", "#35b779", "#90d743", "#dfe318"]
    # Darker yellow-olive for p=20 so readable on white background
    vcolors[-1] = "#c9b814"
    dcolors = ["#006BA4", "#3EBCD2", "#FF800E", "#C85200"]
    cdefs = "\n".join(
        [hex_to_rgb_def(f"cP{i}", hx) for i, hx in enumerate(vcolors)]
        + [hex_to_rgb_def(f"cD{i}", hx) for i, hx in enumerate(dcolors)]
    )

    p1 = []
    for i, (p, rows) in enumerate(p_data.groupby("intrinsicDimension")):
        rows = rows.sort_values("width")
        p1.append(
            f"\\addplot[color=cP{i}, line width=1.1pt, mark=o, mark size=1.8pt, mark options={{solid, fill=white}}] "
            f"coordinates {{{coords_str(rows['width'], rows['relH1TargetMedian_median'])}}};"
        )
        p1.append(f"\\addlegendentry{{$p={int(p)}$}}")

    p2 = []
    dmarks = ["o", "square*", "diamond*", "triangle*"]
    for i, (w, mk) in enumerate(zip(sorted(d_data.width.unique()), dmarks)):
        rows = d_data[d_data.width == w].sort_values("dimension")
        p2.append(
            f"\\addplot[color=cD{i}, line width=1.1pt, mark={mk}, mark size=1.8pt, mark options={{solid, fill=white}}] "
            f"coordinates {{{coords_str(rows['dimension'], rows['relH1TargetMedian_median'])}}};"
        )
        p2.append(f"\\addlegendentry{{$n={int(w)}$}}")

    return COMMON_PREAMBLE + cdefs + r"""
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.60cm},
  width=6.6cm, height=4.6cm,
  ymode=log,
  yminorticks=false,
  ylabel={Median relative $|H^1|$ error},
]
\nextgroupplot[
  title={(a) Intrinsic dimension at $d=20$},
  xlabel={Selected complex atoms $n$},
  xtick={10,20,40,80},
  xmin=6, xmax=84,
  ytick={1e-9,1e-7,1e-5,1e-3,1e-1},
  ymin=1e-11, ymax=1.2,
  legend columns=2,
  legend pos=south east,
  legend style={font=\scriptsize, column sep=4pt, /pgfplots/legend image post style={scale=0.65}},
]
""" + "\n".join(p1) + r"""
\nextgroupplot[
  title={(b) Ambient dimension at $p=2$},
  xlabel={Ambient dimension $d$},
  xtick={2,5,10,20,40},
  xmin=0.5, xmax=42,
  ytick={1e-9,1e-7,1e-5,1e-3,1e-1},
  ymin=1e-10, ymax=2.5e-1,
  legend columns=2,
  legend pos=south east,
  legend style={font=\scriptsize, column sep=4pt, /pgfplots/legend image post style={scale=0.65}},
]
""" + "\n".join(p2) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def build_fig5_poisson3d() -> str:
    eim_all = pd.read_csv(REPO / "_archive_unrelated" / "results" / "poisson_3d_factorial_20260917" / "summary.csv")
    eim = eim_all[(eim_all.selector == "value EIM") & (eim_all.readout == "Ritz")].sort_values("width")
    cauchy = pd.read_csv(REPO / "_archive_unrelated" / "results" / "poisson_3d_eim_cauchynn_matched_20260917" / "summary.csv").sort_values("width")

    cdefs = "\n".join([
        hex_to_rgb_def("cEim", "#0072B2"),
        hex_to_rgb_def("cCnn", "#009E73"),
    ])

    def panel(prefix: str, add_legend: bool) -> str:
        lines = []
        for part, cname in [(eim, "cEim"), (cauchy, "cCnn")]:
            lines.append(
                f"\\addplot[draw=none, fill={cname}!16!white, forget plot] "
                f"coordinates {{{band_poly_str(part['width'], part[prefix + 'Q25'], part[prefix + 'Q75'])}}} -- cycle;"
            )
        for part, lbl, cname, mk in [
            (eim, "EIM--Ritz", "cEim", "diamond*"),
            (cauchy, "CauchyNN--Deep Ritz", "cCnn", "*"),
        ]:
            lines.append(
                f"\\addplot[color={cname}, line width=1.15pt, mark={mk}, mark size=1.8pt, mark options={{solid}}] "
                f"coordinates {{{coords_str(part['width'], part[prefix + 'Median'])}}};"
            )
            if add_legend:
                lines.append(f"\\addlegendentry{{{lbl}}}")
        return "\n".join(lines)

    return COMMON_PREAMBLE + cdefs + r"""
\begin{document}
\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 1, horizontal sep=1.75cm},
  width=6.6cm, height=4.6cm,
  ymode=log,
  yminorticks=false,
  xlabel={Complex atoms / neurons $n$},
  xtick={10,20,40,60,80},
  xmin=7, xmax=83,
  grid=major,
]
\nextgroupplot[
  title={(a) Relative $L^2$ error},
  ylabel={Relative $L^2$ error},
  ymin=2.5e-3, ymax=7e-2,
  ytick={0.003,0.005,0.01,0.02,0.05},
  yticklabels={0.003,0.005,0.01,0.02,0.05},
  legend pos=north east,
  legend style={font=\scriptsize, /pgfplots/legend image post style={scale=0.70}},
]
""" + panel("relL2", True) + r"""
\nextgroupplot[
  title={(b) Relative $|H^1|$ seminorm},
  ylabel={Relative $|H^1|$ error},
  ymin=1.1e-2, ymax=1.6e-1,
  ytick={0.015,0.02,0.03,0.05,0.1},
  yticklabels={0.015,0.02,0.03,0.05,0.1},
]
""" + panel("relH1", False) + r"""
\end{groupplot}
\end{tikzpicture}
\end{document}
"""


def parula_rgb(vals_norm: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Map normalized [0,1] values to uint8 RGB with pure white where ~valid."""
    t = np.clip(vals_norm, 0.0, 1.0) * (len(PARULA_STOPS) - 1)
    idx0 = np.floor(t).astype(int)
    idx1 = np.minimum(idx0 + 1, len(PARULA_STOPS) - 1)
    frac = (t - idx0)[..., None]
    rgb = (1.0 - frac) * PARULA_STOPS[idx0] + frac * PARULA_STOPS[idx1]
    rgb[~valid] = 1.0
    return np.clip(np.round(rgb * 255.0), 0, 255).astype(np.uint8)


def build_fig6_plate(build_dir: Path) -> str:
    mat_path = REPO / "results" / "stabilized_eim_plate_hole_full_boundary_enriched" / "display_fields.mat"
    with h5py.File(mat_path, "r") as f:
        X = f["x"][:].T
        Y = f["y"][:].T
        keep = f["keep"][:].T.astype(bool)
        ref = f["r"]["vonMises"][:].ravel()
        stg = f["v"]["vonMises"][:].ravel()

    assert np.all(np.diff(X[0, :]) > 0) and np.all(np.diff(Y[:, 0]) > 0)
    err_floor = 1e-5
    log_err = np.log10(np.maximum(np.abs(ref - stg), err_floor))
    vmin_s = float(min(ref.min(), stg.min()))
    vmax_s = float(max(ref.max(), stg.max()))
    vmin_e = float(np.log10(err_floor))
    vmax_e = float(log_err.max())

    panels = [
        ("plate_panel_a.png", ref, vmin_s, vmax_s),
        ("plate_panel_b.png", stg, vmin_s, vmax_s),
        ("plate_panel_c.png", log_err, vmin_e, vmax_e),
    ]
    for fname, vec, lo, hi in panels:
        V = np.full(X.shape, np.nan)
        V.T[keep.T] = vec  # Exact MATLAB column-major linear indexing
        V_img = V[::-1, :]  # YDir=normal -> flip vertically for image row 0 = top (+1)
        valid = np.isfinite(V_img)
        norm = np.where(valid, (V_img - lo) / (hi - lo), 0.0)
        img = Image.fromarray(parula_rgb(norm, valid), mode="RGB")
        # Save clean high-res PNG for TikZ/pgfplots \addplot graphics
        img.save(build_dir / fname)
        img.save(TEX_DIR / fname)

    cmap_entries = "\n".join(
        f"    rgb=({r:.4f},{g:.4f},{b:.4f})" for r, g, b in PARULA_STOPS
    )

    return COMMON_PREAMBLE + rf"""
\pgfplotsset{{
  colormap={{parula}}{{
{cmap_entries}
  }}
}}
\begin{{document}}
\begin{{tikzpicture}}
\begin{{groupplot}}[
  group style={{group size=3 by 1, horizontal sep=1.35cm}},
  width=4.35cm, height=4.35cm,
  scale only axis,
  xmin=-1, xmax=1, ymin=-1, ymax=1,
  xtick={{-1,0,1}}, ytick={{-1,0,1}},
  xlabel={{$x$}}, ylabel={{$y$}},
  xlabel style={{yshift=2pt}}, ylabel style={{yshift=-4pt}},
  grid=none,
  axis x line=box, axis y line=box,
  colormap name=parula,
]
\nextgroupplot[
  title={{(a) Cubic AFEM}},
  enlargelimits=false,
]
\addplot graphics[xmin=-1,xmax=1,ymin=-1,ymax=1]{{plate_panel_a.png}};

\nextgroupplot[
  title={{(b) Stage-S-EIM}},
  ylabel={{}},
  enlargelimits=false,
  point meta min={vmin_s:.6f}, point meta max={vmax_s:.6f},
  colorbar right,
  colorbar style={{
    width=0.22cm,
    xshift=-0.22cm,
    ytick={{0.5,1,1.5,2,2.5,3,3.5}},
    tick label style={{font=\scriptsize}},
    axis line style={{line width=0.5pt}},
  }},
]
\addplot graphics[xmin=-1,xmax=1,ymin=-1,ymax=1]{{plate_panel_b.png}};

\nextgroupplot[
  title={{(c) Absolute error (log scale)}},
  ylabel={{}},
  xshift=0.35cm,
  enlargelimits=false,
  point meta min={vmin_e:.6f}, point meta max={vmax_e:.6f},
  colorbar right,
  colorbar style={{
    width=0.22cm,
    xshift=-0.22cm,
    ytick={{-5,-4,-3,-2,-1,0}},
    yticklabels={{$10^{{-5}}$,$10^{{-4}}$,$10^{{-3}}$,$10^{{-2}}$,$10^{{-1}}$,$10^{{0}}$}},
    tick label style={{font=\scriptsize}},
    axis line style={{line width=0.5pt}},
  }},
]
\addplot graphics[xmin=-1,xmax=1,ymin=-1,ymax=1]{{plate_panel_c.png}};
\end{{groupplot}}
\end{{tikzpicture}}
\end{{document}}
"""


def compile_tikz_to_eps(stem: str, tex_content: str, env: dict[str, str]) -> None:
    miktex = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "MiKTeX" / "miktex" / "bin" / "x64"
    pdflatex_exe = str(miktex / "pdflatex.exe")
    pdftops_exe = str(miktex / "pdftops.exe")
    mgs_exe = str(miktex / "mgs.exe")

    tex_src = TEX_DIR / f"{stem}.tex"
    tex_src.write_text(tex_content, encoding="utf-8")
    build_tex = OUT_DIR / f"{stem}.tex"
    build_tex.write_text(tex_content, encoding="utf-8")

    # 1. Compile standalone TikZ -> tightly cropped vector PDF (2 passes for \ref{ratleg} etc.)
    for _ in range(2):
        res = subprocess.run(
            [pdflatex_exe, "--disable-installer", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
            cwd=OUT_DIR,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=60,
        )
        if res.returncode != 0:
            print(res.stdout[-2500:])
            print(res.stderr[-1000:])
            raise RuntimeError(f"pdflatex failed on {stem}.tex")

    pdf_file = OUT_DIR / f"{stem}.pdf"
    eps_file = OUT_DIR / f"{stem}.eps"

    # 2. Convert cropped vector PDF -> Level-2/3 EPS via pdftops -eps
    res2 = subprocess.run(
        [pdftops_exe, "-eps", str(pdf_file), str(eps_file)],
        cwd=OUT_DIR,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res2.returncode != 0:
        raise RuntimeError(f"pdftops -eps failed on {stem}: {res2.stderr}")

    # Copy final EPS into versions/cmame/
    shutil.copy2(eps_file, EPS_DIR / f"{stem}.eps")

    # 3. Render the ACTUAL .eps file via Ghostscript (mgs) to PNG for visual audit!
    png_file = PREVIEW_DIR / f"{stem}_eps.png"
    res3 = subprocess.run(
        [
            mgs_exe,
            "-dSAFER",
            "-dBATCH",
            "-dNOPAUSE",
            "-dEPSCrop",
            "-sDEVICE=png16m",
            "-r220",
            f"-sOutputFile={png_file}",
            str(eps_file),
        ],
        cwd=OUT_DIR,
        env=env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=60,
    )
    if res3.returncode != 0:
        raise RuntimeError(f"mgs PNG render failed on {stem}.eps: {res3.stderr}")

    # Verify EPS header & bounding box
    head = eps_file.read_text(encoding="latin-1", errors="ignore")[:800]
    bbox = [l for l in head.splitlines() if l.startswith("%%BoundingBox:") or l.startswith("%%HiResBoundingBox:")]
    print(f"[OK] {stem}.eps ({eps_file.stat().st_size/1024:.1f} KB) | {' ; '.join(bbox)}")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_DIR.mkdir(parents=True, exist_ok=True)
    PREVIEW_DIR.mkdir(parents=True, exist_ok=True)
    env = clean_env()

    figs = [
        ("rational_all_selectors", build_fig1_rational()),
        ("main_rate_transfer", build_fig2_rate_transfer()),
        ("lshape_multiscale_galerkin", build_fig3_lshape()),
        ("iclr_intrinsic_accuracy", build_fig4_intrinsic()),
        ("poisson_3d_eim_cauchynn", build_fig5_poisson3d()),
        ("plate_von_mises", build_fig6_plate(OUT_DIR)),
    ]
    for stem, content in figs:
        compile_tikz_to_eps(stem, content, env)
    print("All 6 TikZ->EPS figures generated and rendered to PNG successfully.")


if __name__ == "__main__":
    main()
