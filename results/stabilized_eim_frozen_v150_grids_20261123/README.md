# Fixed-space rank-150 grid comparison

This experiment compares three candidate-point grids while keeping the
input space, coefficient representation, initialization rule, threshold,
online measurement count, target functions and evaluation points fixed.
It is not a rerun of EIM atom selection or PDE coefficient recovery.

- Two real-pole tensor-product rational dictionaries: one fixed pool and
  one fresh pool per enrichment, both of size 1024 in the source runs.
- Five paired seeds per dictionary. Each saved ordinary EIM space has 150
  distinct atoms. Checkpoint SHA-256 hashes were matched against the source
  run manifest before extraction.
- Candidate grids: uniform 65 x 65, Chebyshev--Lobatto 65 x 65 and uniform
  129 x 129. The interpolation starts with CPQR of the transpose of the
  orthonormalized basis-value matrix on each grid. Identical initialization
  rule does not mean identical starting nodes. Post exchange uses tau=1.05.
- Independent probes: union of a 256 x 256 uniform midpoint grid and a
  256 x 256 Chebyshev-root grid, disjoint from all candidates. Relative
  empirical L2 errors use the uniform midpoint grid, whereas absolute
  maximum errors and Lebesgue constants use the complete union.
- The targets are (1-x^2)(1-y^2)exp(x+y) and sin(pi*x)sin(pi*y).
  Target nodal data are used only after node selection.

## Results and checks

| Dictionary | Uniform 65^2 | Chebyshev 65^2 | Uniform 129^2 |
|---|---:|---:|---:|
| Fixed, median independent-probe Lebesgue constant | 86.12 | 17.55 | 18.07 |
| Randomized, median independent-probe Lebesgue constant | 95.14 | 15.00 | 18.25 |

All 30 post-exchange configurations satisfy the candidate-grid cardinal
threshold. No continuum certificate is claimed. Both grid and independent
values, their per-operator ratio, peak locations, errors and exchange counts
are in diagnostics.csv. The same table keeps the 30 CPQR-only controls.

The first two preflights stopped before measuring any operators: MATLAB
inferred incompatible CSV header names for the original manifest, then
rejected appending to a fieldless struct. The runner was corrected to
parse manifest entries explicitly and initialize struct arrays on first
assignment. No numerical results or budgets were changed.

## Reproduction

Use the archived frozen spaces, not a new greedy trajectory. The output
argument must be a new directory.

    run_frozen_v150_grid_comparison(fullfile(root,'results','stabilized_eim_frozen_v150_grids_20261123','frozen_spaces.mat'), newOutput)

Here root denotes the project root and its scripts directory must be on
the MATLAB path. The entry point uses the project copy of stabilize_eim_points.m.
operators.mat retains both initial and final rows, exchange histories and
common probe grids. audit.json records the verified source hashes and
consistency checks. The plotted lines pair the same spaces across grids.
