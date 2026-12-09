# Nonlinear diffusion: width-dependent comparison

Requested widths: 40, 80, 120, 160, 200 real linear trial directions.
Nonlinearity parameters: alpha = 1, 10, 50.

The EIM path is the existing MATLAB seed-4 run, copied verbatim into
eim_source.csv and checked by SHA-256. No EIM trajectory is regenerated or
selected after observing the comparison. Its pre-existing alpha-dependent
initial damping values are 1, 0.5 and 0.2. Original solver statuses and residual
diagnostics remain in that CSV, including stalled/max-iteration cases.
A tabulated approximation error is not a convergence certificate.

CauchyNN uses the original run_nonlinear_cauchynn_matched.py implementation:
ten seeds, 3000 Adam epochs, then up to 300 guarded L-BFGS steps. The existing
n=200 records are reused without modification. The four smaller widths add
120 trained models, each producing both an Adam and an Adam+L-BFGS endpoint.
Initialization, loss, optimizer parameters, boundary factor, 55x55 training
grid and 65x65 evaluation grid are unchanged.

The H1 quantity is the **relative gradient seminorm**, not the full H1 norm.
EIM uses radial rational features, whereas CauchyNN uses complex product-Cauchy
features. Matching n is not an identical-dictionary ablation. EIM entries are
single-path values, not ten-seed medians. CauchyNN entries are ten-seed medians.

The primary sequential process completes the full sweep. Disjoint workers may
evaluate larger widths in advance. They stop before the primary can reach
their jobs: the n=160 worker stops at entry to n=120, and the n=120 worker
stops before the primary passes the first alpha at n=80, leaving at least
twenty primary model jobs as a guard. They use the identical model-level training
core, publish completed CSVs with hash seals, and do not reduce any budget or
remove any seed. No run-time comparison is reported.

After all tasks finish, completion.json, raw.csv and summary.csv provide
coverage and statistics. nonlinear_width_table.py independently checks the
120 model seals and emits a patch for the manuscript table.
