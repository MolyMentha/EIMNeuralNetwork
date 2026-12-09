# Plate with a hole: AFEM-referenced completed experiment

Completed on 2026-10-12. All entries below are actual computed results.
Five paired seeds (2028--2032), eight ranks (0, 5, 10, 20, 40, 60, 80,
100), two analytic backbones and three selectors were evaluated for each
interpolation-grid protocol. Post-S-EIM shares the standard EIM trial space
and coefficient readout, so its PDE rows are explicitly identical.

## Reference and problem

The reference is the original project's existing `p3Ref` in
`D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM\PlateHole_KM_StrictStandardRandomizedEIM_P3AFEM100k_N100_DictN2_Crand1_nu03_p3afem100k_results.mat`.
It has 99,396 displacement DOFs, 10,928 triangles and 76,496 quadrature
points. No reference values enter pole selection or coefficient fitting.

The plane-strain problem is

\[
-\nabla\cdot\sigma(u)=0,\qquad
\sigma(u)=2\mu\varepsilon(u)+\lambda\operatorname{tr}(\varepsilon(u))I,
\]

on `(-1,1)^2` with the disk of radius 0.2 removed. `E=1`, `nu=0.3`,
`mu=E/[2(1+nu)]`, `lambda=E*nu/[(1+nu)(1-2nu)]`.
The two vertical sides have displacement `(+-1,0)` and the other
boundaries have zero traction.

## Algorithm

For each EIM step n, a pool of n^2 poles is sampled with the original
hole/exterior/corner probabilities 0.6/0.3/0.1. Scalar generating functions
are `q_p(z)=1/(z-p)`. Standard EIM selects the function with largest
interpolation residual and normalizes that residual at its maximum.
The paired stagewise algorithm sees the same candidate pools and applies
the point-exchange safeguard with tau=1.05 after each enrichment.

Both KM potentials use this selected scalar span and independent complex
coefficients. KM formulas produce displacement and stress fields satisfying
interior equilibrium. Weighted boundary LSQ in common raw-atom coordinates
with the original ridge parameter 1e-12 enforces the mixed boundary data.
Fixed polynomial/Laurent modes are common to all selectors. They are not
counted as EIM iterations.

At seed 2028, the new batched selector reproduces the original 700 training
points and all 100 previously selected standard-EIM poles.

## Rank-100 results

The following are five-seed medians against P3-AFEM. H1 is the full
displacement norm, with analytic KM gradients evaluated directly against
the AFEM gradients. Stress uses the tensor Frobenius norm, including
twice the shear contribution.

| Candidate interpolation grid | Analytic backbone | Selector | Displacement L2 | Displacement H1 | Stress L2 | Energy |
|---|---|---|---:|---:|---:|---:|
| Original interior | 6 fixed modes | Standard / Post | 4.17172e-2 | 1.86363e-1 | 1.58061e-1 | 1.82874e-1 |
| Original interior | 6 fixed modes | Stage | 3.81903e-2 | 1.88307e-1 | 1.59206e-1 | 1.85067e-1 |
| Original interior | P71/L6, 78 fixed modes | Standard / Post | 3.86192e-4 | 1.15635e-2 | 1.07511e-2 | 1.19050e-2 |
| Original interior | P71/L6, 78 fixed modes | Stage | 3.8415e-4 | 1.1572e-2 | 1.0790e-2 | 1.1974e-2 |
| Boundary enriched | 6 fixed modes | Standard / Post | 4.00894e-2 | 1.78978e-1 | 1.59019e-1 | 1.86376e-1 |
| Boundary enriched | P71/L6, 78 fixed modes | Standard / Post | 3.61419e-4 | 9.99277e-3 | 9.24544e-3 | 1.00097e-2 |

In the boundary-enriched experiment, stagewise rank-100 medians equal the
standard medians to the reported precision. Exact per-seed differences are
retained in the raw tables.

The six-mode and enriched configurations have 106 and 178 total scalar
modes at n=100, or 424 and 712 real coefficient entries. The enriched
configuration is the polynomial/Laurent order already selected by the
original project's boundary-validation study. It is not a fixed-dimension
comparison with the six-mode configuration.

The reproduced original seed-2028 result, rounded, is displacement L2
2.60524e-2, full H1 1.76935e-1 and stress L2 1.58090e-1. Its enriched-space
displacement L2 and stress L2 errors are 3.92282e-4 and 1.11583e-2.
The difference between this single-seed displacement result and the
five-seed median above is sampling variability, not a revised reference.

## Interpolation-grid diagnosis

The original training set has 700 interior points and excludes boundary
layers of width 0.02. The enriched set has 2,464 points, adding 320 midpoint
samples per outer side, 480 on the hole, and four corners. The interpolation
test grid is an independent 121x121 interior grid reaching close to the
boundary.

| Grid | Selector | Training Lebesgue constant | Held-out Lebesgue constant | Normalized EIM matrix condition | Exchanges |
|---|---|---:|---:|---:|---:|
| Original | Standard | 14.164 | 1494.5 | 17.932 | 0 |
| Original | Post | 13.928 | 1240.6 | 18.419 | 2 |
| Original | Stage | 13.470 | 1075.6 | 19.484 | 7 cumulative |
| Boundary enriched | Standard | 4.0570 | 3.9367 | 5.2928 | 0 |
| Boundary enriched | Post | 4.0570 | 3.9367 | 5.2928 | 0 |
| Boundary enriched | Stage | 4.0570 | 3.9367 | 5.2928 | 0 cumulative |

These are medians. For example, seed 2028 of the boundary-enriched case
does accept an exchange. Zero median exchanges does not imply no exchanges
in any seed. All stabilized training-grid cardinal bounds pass the tau=1.05
test, but a training-grid bound alone does not certify the continuous
domain. Holomorphic cardinal functions can achieve their largest modulus
at the boundary. Avoiding the boundary can therefore produce a poorly
norming training set despite a small training Lebesgue constant.

The dominant improvement in held-out interpolation stability here comes
from boundary coverage. It cannot be attributed solely to point exchange.
The normalized matrix condition is coordinate dependent and is not the
condition of the independent KM boundary-LSQ matrix.

## Independent boundary validation and limitations

Boundary validation uses 640 midpoint samples per outer side and 960 on
the hole, disjoint from both the fitting grid and the enriched selection
grid. The rank-100 enriched-backbone validation residual is 2.02900e-3
for original-grid standard EIM and 1.24870e-2 for boundary-enriched standard
EIM. The latter has a smaller AFEM field error but a worse boundary
validation residual. Thus it should not be presented as a uniform
end-to-end improvement.

High-order KM fitting matrices produce numerical rank warnings in the
original LSQ solver. These results deliberately reproduce its readout.
The fitted and held-out residuals are both available for judging this
separate coefficient-recovery issue.

The recorded reference self-difference is stress L2 3.5143e-3 and hoop
stress 2.4906e-5, between 99,360 and 99,396 DOFs. This is a very small
mesh change and is not a full reference-convergence certificate. All
reported errors are relative to the specified AFEM reference rather than
to an exact continuum solution.

## Deliverables

- `plate_hole_errors.csv`: all 240 rows, including direct H1 and energy errors.
- `plate_hole_error_medians.csv`: the aggregate error table.
- `plate_hole_diagnostics.csv`: all 105 interpolation-diagnostic rows.
- `plate_hole_diagnostic_medians.csv`: aggregate interpolation diagnostics.
- `seed_*.mat`: selected poles, normalized EIM bases, transforms, exchange
  records, final KM coefficients, protocol and reference provenance.
- `plate_hole_convergence.*`: displacement L2, H1 and stress error vs n.
- `plate_hole_interpolation_stability.*`: amplification and exchanges vs n.
- `plate_hole_displacement_*.{png,pdf,eps}`: AFEM, KM fields and error maps.
- `plate_hole_stress_*.{png,pdf,eps}`: sxx, syy, sxy, plane-strain von Mises
  fields, and absolute errors with shared field colour scales.
- `plate_hole_hoop_stress.*`: hoop-stress traces compared with AFEM.

The second protocol's files are in the sibling directory
`../stabilized_eim_plate_hole_full_boundary_enriched`.

Reproduction commands and implementation details are in
`../../scripts/plate_hole/README.md`. The existing MATLAB project also has
the new entry point `run_stabilized_plate_hole_afem`.

Output validation checks completeness, original-run reproduction,
reference dimensions, discrete stabilization certificates, exact
standard/Post PDE identity and disjoint boundary validation grids.
