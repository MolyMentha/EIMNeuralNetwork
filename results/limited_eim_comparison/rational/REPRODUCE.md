# Complex-pole 2D rational interpolation: paired comparison

Run from the project root (Python, NumPy, SciPy, pandas, matplotlib):

```powershell
python supplementary/limited_eim_comparison/rational.py --workers 3
python supplementary/limited_eim_comparison/rational.py --audit-only
```

The first command regenerates all 30 independently built method/seed paths; use
`--out <new-directory>` on both commands to avoid replacing existing outputs.
The benchmark follows the cited manuscript's two-dimensional complex-pole
experiment in `scripts/run_stabilized_eim_core_experiments.py`, including both
Sobol scrambles (1,024 selection and 32,768 disjoint-design probes), ten
paired seeds, smooth target, normalization of each atom by its grid sup norm, and a
fresh pool of max(32,2n) candidates at each step. It records **all** ranks
1 through 50, not just the eight reported ranks. This experiment tests a fresh
pool with *the same draws at a given seed and rank for all three algorithms*.
It is not a persistent fixed dictionary. In the historical paper's other
comparison called "fixed-space," the raw selected span was frozen for a
node-only postprocessing comparison. Neither that comparison nor a separate
fixed-pool extension should be confused with this three-path experiment.

`rational_metrics.csv` contains one row per rank from each method/seed:

- `lambda_grid` and `lambda_test` are maxima of the absolute cardinal row sum
  over the respective point sets, not certified continuum maxima.
- `test_rel_l2` is the unweighted relative empirical L2 error on the smooth
  target, with no fitting, noise, or held-out parameter tuning.
- `repro_max_abs` is the maximum absolute value of the complex difference
  between each normalized *raw* selected atom and its interpolant, across
  every selected atom through the current rank and every held-out probe.
  `repro_new_abs` isolates the newest atom. `repro_max_rel` divides each
  per-atom maximum discrepancy by that atom's held-out supremum before taking
  the maximum across atoms.
- Times are cumulative elapsed seconds per offline worker (single BLAS thread)
  and independent diagnostic work is reported separately. Worker concurrency
  means these figures are descriptive, not isolated speed benchmarks.
- `candidate_count_cum` counts screened functions; `score_entries_cum`
  counts scalar point/candidate residual entries. The projection work column
  counts complex multiply-accumulate terms of the grid-by-candidate
  reconstruction GEMM, *excluding* the small reduced solves. Exchange scans
  and rank-one updates count matrix entries, not flops. Chord scans count
  trial cardinal entries examined. None counts all memory traffic or the
  additional work for applying a modified interpolant at a new point.

Each seed/method has a per-rank CSV and a NumPy path archive with paired poles,
normalizations, winning candidate indices, pivots before exchange, and full
node histories, raw grid columns, and the previous cardinal row at the pivot.
Indices in these archives are zero-based; unused history entries are -1.

The limiter is computed at **each evaluation point**, not interpolated from
its value on the selection grid. In the ten runs there were no selection-grid
clips; the limited and standard paths agree there. Off grid, all ten runs
clip at rank one on at least one probe. The cap applies to the sum of the
cardinal magnitudes at the current point, not to the future difference
between limited and standard trajectories. A bounded (at most n) row sum
therefore need not be smaller than the corresponding *actual* standard
EIM row sum. Max-norm reproduction defects at the ten rank-50 endpoints
range from 9.4e-5 to 3.3e-3 for the limited method despite a very small
change in the relative L2 target errors.

`rational_audit.json` records the original artifact hash, probe and grid
agreement with Standard/Stage-S-EIM at all 160 published method/seed/rank
checkpoints, checks of each stored raw column against direct evaluation, and
the counts of point/rank limiter activations. No fixed-pool or rank-150
extension was performed in this run.
