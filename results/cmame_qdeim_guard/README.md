# Orthogonal Q-DEIM, with and without a cardinal exchange safeguard

This addendum addresses P0-2 in the CMAME revision plan. It changes no archived results. It tests point selection, not a neural-network optimizer or a PDE coefficient solve.

## Paired rational and measurement-noise experiments

Ordinary randomized EIM is replayed using the original driver's unchanged atom, normalization, candidate-batch and pivot rules. The batch at step k contains max(32,2k) fresh complex pole pairs. For any given experiment, seed and rank, all four methods in `paired_metrics.csv` use the same selected, normalized columns. Raw CPQR pivots the transpose of this generally nonorthogonal matrix A. Q-DEIM pivots the adjoint of a thin orthonormal basis for range(A). The hybrid starts at those exact Q-DEIM nodes and applies the original one-row exchange at tau=1.05, stopping only after inspecting the final maximum cardinal entry. The same held-out targets are never used in selection.

| Design | Selection / independent Sobol probes | Rank sweep | Other settings |
|---|---|---|---|
| Rational target interpolation | **1,024** / 32,768; scramble offsets 5,000 / 9,000 | 5,10,15,20,25,30,40,50 | 10 seeds; exact same target as the original |
| Measurement noise | **2,048** / 32,768; offsets 73,000 / 91,000 | 10,20,40,60,80 | 10 seeds; 64 phase draws, 8,192-row random-gain subsample |

The original two tables are **different experiments**. In the noise table each newly added QR-based method uses the original raw-CPQR random stream, giving Q and Q+guard the same probe subsample and phase arrays in sensor-index order (not a common physical noise field). Original Standard/Post/Stage methods use method-specific random streams. The adversarial gain uses all 32,768 held-out probes. Condition numbers in the table are of the **raw selected normalized-atom matrix**, not singular values of the orthonormal basis; the latter are separately archived.

| n=50 rational, median of 10 seeds | probe Lebesgue | relative L2 | cond(B) | exchanges |
|---|---:|---:|---:|---:|
| Raw CPQR | 18.94379 | 0.110396 | 159739 | 0 |
| Orthogonal Q-DEIM | 13.14481 | 0.090550 | 122144 | 0 |
| Q-DEIM + safeguard | 12.21254 | 0.087657 | 103545 | 4 |

| n=80 noise, median of 10 seeds | adversarial gain | random-phase q95 | cond(B) | exchanges |
|---|---:|---:|---:|---:|
| Raw CPQR | 29.89550 | 7.57096 | 3.76731e6 | 0 |
| Orthogonal Q-DEIM | 18.92272 | 4.75114 | 2.70449e6 | 0 |
| Q-DEIM + safeguard | 15.23719 | 4.11683 | 2.10982e6 | 5.5 |

All 10 Q initializations needed exchange at each final rank; across all 130 seed/rank configurations, 59 accepted no swap (40/80 rational and 19/50 noise), but even those require a verification scan. These held-out outcomes do not imply monotonic improvements per exchange, a bound between grid sites, or a conditioning bound on a separate mechanics solve.

## Constructed adverse orthonormal frame

This is not the original signed-triangular *ordinary EIM* counterexample. We apply actual Q-DEIM to a matrix with orthonormal columns. Indices below start at zero. Take s=24/25, c=7/25, w_j=1-j/(100n). Let T=diag(s^i) N diag(w_j), where N has unit diagonal, -c strictly above the diagonal, and zero below it. Set b=0.9 s^(n-1) w_(n-1) e_(n-1), X=[T,b], and t=1.1||X||_2^2. Complete X to an exactly tight frame in exact arithmetic: FFᵀ=tI−XXᵀ, k=ceil(t/(0.86 s^(n-1)w_(n-1))²); append k copies of F/sqrt(k), then divide all columns by sqrt(t). The resulting matrix is the adjoint of a valid orthonormal basis. The experiment takes an additional thin QR before Q-DEIM and independently checks the Gram defect.

At step i, if the first i columns have been selected they span the first i coordinate axes. Every remaining column j of T has residual norm **s^i w_j**, because s²+c²=1. The largest is j=i since weights strictly decrease. The witness b and all completion columns have norm strictly less than the smallest target pivot. Q-DEIM therefore picks precisely the first n rows; no tie-breaking hypothesis is required. At the row b the cardinal row sum is ||T^{-1}b||_1 ≥ 0.9(w_last/w_first)(1+c)^(n−1): the entries of the last column of N^{-1} are nonnegative and sum to (1+c)^(n−1). This proves geometric growth along this family, **with the number of candidate rows M increasing with n**, not exponential growth at a fixed aspect ratio. Repeated completion columns are intentional and not physical FEM data.

| n | M | plain Q-DEIM | Q-DEIM + safeguard | exchanges |
|---:|---:|---:|---:|---:|
| 8 | 57 | 5.04077 | 4.49856 | 1 |
| 16 | 417 | 36.24518 | 3.70783 | 1 |
| 24 | 2,305 | 260.93689 | 3.59578 | 1 |
| 32 | 9,473 | 1,879.35691 | 3.57898 | 1 |

The full eight-rank sweep includes n=4 where no exchange was needed. At n=32 the initial maximum cardinal entry is 410.65; after one exchange it is 1 to numerical precision. This one-swap outcome is not a general upper bound on the number of exchanges or a claim about frequency in practical datasets.

## Reproduce and check

Run `py -B plot.py` for the complete [rational width curves](rational_all_selectors.pdf) and [noise width curves](noise_all_selectors.pdf), also archived as PNG/EPS. Each curve is a ten-seed median, with 25th–75th seed quantiles shaded for noise. Curves for the four old methods are read from their original files and both orthogonal QR methods from this addendum.

From this directory run `py -B rational.py`, `py -B kahan.py`, then `py -B audit.py`. Python 3.14, NumPy 2.4.4, SciPy 1.17.1; rational replay additionally uses pandas/matplotlib (dependencies of original drivers). Old scripts stay unchanged. The published seed/width summary is in [median.csv](median.csv); all [520 measurements](paired_metrics.csv), [realized designs and pivots](paired_designs.json), [1,400 archival comparisons](replay_checks.csv), [Kahan matrices' results](kahan.csv), and [Kahan pivot sets](kahan_pivots.json) are available. The maximum relative discrepancy against the original Standard/CPQR entries over all widths was 1.96e-11 or less. The [independent audit](independent_audit.json) reconstructs all 20 endpoint Q-DEIM pivot lists via **SVD** instead of QR, checks 40 endpoint norms with separate code and all 8 Kahan witness values via rational arithmetic. [Protocol and input hashes](paired_audit.json).
