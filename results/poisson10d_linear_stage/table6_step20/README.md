# Table 6: ranks 20:20:240

This supplement evaluates saved atom-prefix spaces at the missing ranks
20, 140, 180 and 220. It does not rerun EIM selection or tune any parameters.
All 32 paths are retained: two deterministic tensor dictionaries and three
randomized sampling budgets with ten seeds each.

The original 8,192 fitting points (Sobol seed 30101), 32,768 testing points
(seed 40101), exact targets, analytic derivatives and column-scaled
strong-form least-squares solver are unchanged. The imported original
training/evaluation source files are verified against their protocol hashes.
Ranks 40 and 240 are recomputed as overlap controls for every method and seed.

Run from the project root:

```powershell
python scripts/extend_poisson10d_table6_ranks.py --workers 2
```

- Per-path `*_raw.csv`: four new ranks and two overlap controls, both targets.
- Per-path `*.npz`: parameters and newly fitted coefficients.
- Per-path `*.done.json`: source/model hashes and overlap validation.
- `comparison_raw.csv`: all 12 requested ranks, including reused original values.
- `summary.csv`: medians, interquartile ranges, means and sample deviations.
- `table_rows.tex`: the rational-mixture median values used in Table 6.
- `audit.json`: completion, coverage, overlap checks and file hashes.

These are additional evaluations of previously selected spaces, not new
independent training runs. Existing primary outputs remain unchanged.
