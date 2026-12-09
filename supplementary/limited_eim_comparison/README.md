# Three EIM interpolants: exponential example and 2-D rational dictionary

This experiment uses the manuscript benchmark configurations (no changes to the paper).
Run these commands from the project root using Python with NumPy, SciPy, pandas,
matplotlib and threadpoolctl:

```powershell
python supplementary/limited_eim_comparison/bad.py
python supplementary/limited_eim_comparison/rational.py
python supplementary/limited_eim_comparison/rational.py --audit-only
python supplementary/limited_eim_comparison/replay.py
python supplementary/limited_eim_comparison/bench_cost.py
python supplementary/limited_eim_comparison/report.py
```

The default results directory is `results/limited_eim_comparison`. Archive the
existing results before rerunning in the same location: wall times will change.
The isolated benchmark should be run after the other solver jobs have exited.
See `BAD_PROTOCOL.md` for the finite example, and the generated
`rational/REPRODUCE.md`, `rational/protocol.json` and `RESULTS_ZH.md` for
the complete rational configuration, archive comparisons and interpretation.

At rank k the limited method first applies standard residual-greedy selection
using its own previous interpolant. With old cardinal row H(x), pivot y and
normalized residual q(x), set V(x)=(H(x)-q(x)H(y), q(x)). Use V wherever its
one-norm is at most k. Otherwise take the convex combination of (H,0) and V
with weight (k-||H||_1)/(||V||_1-||H||_1) on V. Convexity gives a row
one-norm at most k. At the interpolation nodes the ordinary cardinal update
has norm one and is left unchanged. The weight depends on the original
dictionary and the location, not the interpolated target. The resulting
operator is still linear in nodal target data, but need not reproduce the
*raw* selected atoms. Crucially, repeat the location-dependent rule when
evaluating new points; a final linear combination of the unmodified rational
atoms is not in general an evaluation of this new interpolant.
