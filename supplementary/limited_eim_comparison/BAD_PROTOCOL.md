# E0: exponential-growth control

Run `python supplementary/limited_eim_comparison/bad.py` from the project root.
Results are in `results/limited_eim_comparison/bad/`. No PDE is solved.

## What is inherited and what is new

The original code `scripts/run_stabilized_eim_core_experiments.py::bad_example_matrix`
tabulates the atoms on interval classes. We use its full 32-by-30 matrix and
measure all prefixes 1–30. For any prefix of the first k columns, the remaining
tail classes that are identical can be collapsed, recovering the archived
(k+2)-by-k construction. The standard path must reproduce exactly every archived
Lebesgue value (2–30) and the formula 2^k−1. This is a deliberately tied,
worst-case dictionary; the path is admissible, not representative of generic data.
All methods use the identical full pool with ascending-index ties. The greedy
point pivot prioritizes classes 1 through 30, then 0, then 31. Earlier raw
atoms remain eligible because the limited projector need not reproduce them.
Stage maxvol scans use row-major ties. Double-precision comparisons coalesce
ties within 16 machine epsilons relatively. For the limited method all 30
atom and point selections and cardinal matrices are also audited by a separate
exact rational implementation without tie tolerances.

The original E0 calculation has **no independent interpolation target**. To
provide a reproducible L² diagnostic, embed the 32 row classes in 32 disjoint
equal-size cells of [0,1] and extend each raw atom constantly per cell. EIM
samples may use only the midpoints. The new target is
`u(x)=1+0.5*sin(2*pi*x)`. Draw one uniform point in each of 1024 equal
substrata per class (32768 held-out points, seed 351984), and evaluate u at the
actual test locations. All three methods use exactly these same samples. The
test relative L² norm uses uniform weight. The reported sup norm of cardinals
and raw-atom reproduction are exact on this finite-class extension, not a
certificate for an untested smooth continuum. A separate constant-target
diagnostic in the CSV is exact with the same class weights. Changing the
embedding or target can change the relative L² results, not the original
discrete stability example.

## Updates and checks

- Standard: take the raw residual, normalize at its maximal pivot, and append
  by the cardinal EIM update.
- Stage: do the same, then repeatedly exchange the row of the maximal cardinal
  entry with its current node while the entry exceeds 1.05. Update all cardinal
  functions exactly by the rank-one change of interpolation coordinates.
  At every rank the result is cross-checked against the direct interpolation
  matrix solve on the selected raw atoms.
- Limited: let L be the old row one-norm and T the provisional EIM row
  one-norm. Use a=1 when T≤k and a=(k−L)/(T−L) otherwise, and replace the
  normalized residual q by a*q pointwise. No node is exchanged. The exact
  independent verifier blends the entire old/provisional cardinal rows using
  fraction arithmetic. The new raw atom's reproduction defect must equal
  (1−a) times its residual before the update. The bound being checked is k,
  not 1.05k.

`repro_max_abs` is the maximum over **all raw atom occurrences chosen through
the current rank** and all test classes. `repro_new_abs` restricts it to the
most recently chosen raw atom. `dictionary_repro_max_abs` includes the
unchosen atoms too. All raw atoms have sup norm one. The modified basis still
interpolates nodal data; raw-atom reproduction and exact nodal interpolation
are distinct tests. All three schemes are also audited for cardinality and
attainment of their reported Lebesgue norm by signed nodal perturbations.

## Costs and interpretation

`cost_repeats.csv` contains 21 single-BLAS-thread warm repetitions for each
method in rotated order. Each cumulative time adds the instrumented per-rank
search and update intervals. Every method scores all 30 atoms at every rank;
the timer includes the actual stabilization but not snapshot copying, error
evaluation, input creation, audits or plotting. Very small absolute times are
environment-sensitive. The curves include quartiles as well as cumulative
exchange, full maxvol scan, and clipped row-rank counts. A clipped row is
**not** an exchanged interpolation point.

At rank 30 the historical standard amplification is 1,073,741,823. Stage
needs only one exchange over the whole run and has Λ=1 at the endpoint.
The limited scheme also ends at Λ=1, with no exchanges and 114 row-rank
clippings; ranks 2–5 have nonzero raw-atom reproduction defects (as large
as one), and rank 6 reselects an old atom. Thus the 30-dimensional limited
space contains the 29 distinct selected atoms, **not the original full 30-atom
space**: the omitted atom's sup-norm reproduction defect is 2. Its smaller
error on the single manufactured target than Stage is not evidence that it is
a more accurate interpolant for the original dictionary. See `curves.csv`
and `diagnostics.json` for unrounded measurements and full node/atom paths.
