# EIMNeuralNetwork
Randomized EIM framework for PDE solving with neural and rational-function dictionaries, featuring greedy trial-space construction, Galerkin/LSQ solvers, and adaptive basis selection.

[Download the complete project ZIP](https://github.com/MolyMentha/EIMNeuralNetwork/releases/latest/download/EIMNeuralNetwork_full.zip)

## Stabilized EIM research snapshot

Research code and recorded numerical experiments for **Stabilized EIM (S-EIM)**.
The implementation includes fixed-space **Post-S-EIM** and greedy
**Stage-S-EIM**, using determinant-increasing, single-point exchanges.

[中文说明](README_ZH.md) · [Reproduction guide](docs/REPRODUCIBILITY.md) ·
[Manuscript source](paper/main.tex) · [Experiment index](docs/EXPERIMENTS.md)

## Method

For a full-column-rank evaluation matrix $A$ and selected rows $I$, let
$H=A(A_I)^{-1}$. If a cardinal entry satisfies
$|H_{mj}|>\tau$, replace row index $I_j$ by $m$.
The determinant modulus increases by $|H_{mj}|$. On termination,
$\max_{m,j}|H_{mj}|\leq\tau$, and the **discrete**
Lebesgue constant satisfies $\Lambda_n\leq\tau n$.
The implementation uses solves, not explicit matrix inversion.

- Post-S-EIM repairs the observation points of an already selected space.
- Stage-S-EIM repairs the observation points after each greedy enrichment.
- Randomized selection draws fresh parameter batches at each stage.

A finite-grid certificate is not automatically a continuous-domain certificate.
Changing points in a fixed trial space does not change its exact-arithmetic
Galerkin solution. Improvements in coordinate conditioning and interpolation
noise amplification should not be confused with a universal PDE accuracy gain.

## Quick start

Python 3.11+ is recommended for the full audit utilities. From the repository root:

```bash
python -m pip install -r requirements-core.txt
python -m pytest
python scripts/run_stabilized_eim_core_experiments.py --quick --output-dir results/github_smoke
```

Use a new output directory for exploratory runs. The committed `results/`
directories contain historical experiment records and should not be used as
scratch directories.

## Repository layout

| Directory | Contents |
|---|---|
| `scripts/` | Python/MATLAB exchange algorithms, experiment drivers and reporting tools |
| `tests/` | Algorithm tests and MATLAB result checks |
| `results/` | Recorded CSV data, protocols, checkpoints, audits, plots and experiment-local drivers |
| `supplementary/limited_eim_comparison/` | Experimental limiter alternative, including its negative results |
| `paper/` | Current manuscript, bibliography and its EPS figure dependencies |
| `tools/` | Paper build and release validation helpers |
| `docs/` | Reproduction requirements and experiment map |

## Reproduction status

The core interpolation experiments are self-contained. The ten-dimensional
Poisson selection driver requires CUDA-enabled PyTorch; its stored paths and
CSV statistics can be inspected without rerunning GPU selection. Several
historical L-shaped Poisson and elasticity drivers still require the authors'
external AFEM/MATLAB framework and reference data. These dependencies and
legacy paths are documented explicitly, not presented as a one-command,
fully portable PDE reproduction.

The rational-mixture and sine targets of the ten-dimensional test are both
retained, including the less favorable sine results. Recorded solver cores
and historical audit files are not silently rewritten to make hash checks pass.

## Build the manuscript

Install a local TeX distribution providing pdfLaTeX, BibTeX, epstopdf and
`elsarticle`, then run:

```bash
python tools/build_paper.py
```

This converts the included EPS figures explicitly and compiles
`paper/main.pdf`, without enabling shell escape or installing TeX packages.

## Provenance and licensing

The pre-existing `EIM_PDE.zip` is retained unchanged as a historical upload.
No editor conversations, credentials, local virtual environments or unrelated
projects are included in the source release. See `docs/release_manifest.json`
for the SHA-256 inventory.

No new license is asserted by this reorganization. Consult the authors before
redistributing or reusing material beyond applicable permissions. A definitive
software/data license can be added by the rights holders.
