# Complete stabilized-EIM experiment report

## Scope and validation

- Exact bad example: dimensions 2--30; Standard EIM reproduced `2^n-1`, and one exchange returned `Lambda=1`.
- Rational fixed-space/stagewise experiment: 10 paired seeds, maximum rank 50, independent 32,768-point test set.
- Grid certification: up to 16,384 training points and 131,072 independent test points.
- PDE experiment: three problems, 10 paired seeds, ranks 5, 10, 20, 30, 40, and 50.
- Maximum observed stabilized training ratio `Lambda/(tau*n)`: 0.469212.
- Maximum observed stabilized cardinal ratio `hmax/tau`: 0.999994.
- Post-S-EIM PDE errors agree exactly with Standard EIM because the PDE coefficient readout does not use interpolation points.

## Rational fixed-space interpolation at n=50

| method | held-out Lambda (median) | relative L2 (median) | cond(B) (median) | exchanges (median) |
|---|---:|---:|---:|---:|
| Standard EIM | 1.740e+01 | 1.125e-01 | 1.534e+05 | 0.0 |
| Post-S-EIM | 1.075e+01 | 8.514e-02 | 9.441e+04 | 23.5 |
| CPQR | 1.894e+01 | 1.104e-01 | 1.597e+05 | 0.0 |

## PDE stability diagnostics at n=50

| problem | selector | held-out Lambda | hmax test | cond(B) | cumulative exchanges |
|---|---|---:|---:|---:|---:|
| Smooth cubic Poisson | Standard EIM | 1.343e+01 | 1.474e+00 | 1.805e+07 | 0.0 |
| Smooth cubic Poisson | Post-S-EIM | 7.595e+00 | 1.058e+00 | 1.242e+07 | 28.5 |
| Smooth cubic Poisson | Stage-S-EIM | 7.152e+00 | 1.046e+00 | 1.245e+07 | 146.5 |
| L-shaped Poisson | Standard EIM | 1.323e+01 | 1.341e+00 | 1.449e+05 | 0.0 |
| L-shaped Poisson | Post-S-EIM | 1.007e+01 | 1.051e+00 | 1.170e+05 | 23.5 |
| L-shaped Poisson | Stage-S-EIM | 7.378e+00 | 1.046e+00 | 9.831e+04 | 131.0 |
| Nonlinear diffusion | Standard EIM | 5.970e+00 | 1.516e+00 | 2.421e+03 | 0.0 |
| Nonlinear diffusion | Post-S-EIM | 4.799e+00 | 1.061e+00 | 1.913e+03 | 23.0 |
| Nonlinear diffusion | Stage-S-EIM | 4.455e+00 | 1.053e+00 | 1.613e+03 | 66.0 |

## PDE errors at n=50

The table uses Galerkin for both Poisson problems and Picard--LSQ with `alpha=10` for nonlinear diffusion.

| problem | selector | relative L2 | relative H1 | residual |
|---|---|---:|---:|---:|
| Smooth cubic Poisson | Standard EIM | 8.938e-05 | 4.987e-04 | 9.421e-15 |
| Smooth cubic Poisson | Stage-S-EIM | 9.041e-05 | 4.952e-04 | 1.358e-14 |
| L-shaped Poisson | Standard EIM | 6.061e-03 | 4.867e-02 | -- |
| L-shaped Poisson | Stage-S-EIM | 6.080e-03 | 4.883e-02 | -- |
| Nonlinear diffusion | Standard EIM | 2.335e-02 | 5.611e-02 | 1.220e-01 |
| Nonlinear diffusion | Stage-S-EIM | 3.162e-02 | 6.628e-02 | 1.435e-01 |

## Main findings

1. The determinant-exchange safeguard passed every finite-grid theorem check. The held-out cardinal maxima were also close to the training maxima, so no serious off-grid spike was observed at the tested resolutions.
2. On the fixed rational spaces, Post-S-EIM reduced the median held-out Lebesgue constant and interpolation-matrix condition number. It also reduced the median interpolation error in this target test, although this error reduction is empirical rather than guaranteed by the theorem.
3. In all three PDEs, point-only stabilization leaves the current trial space and PDE coefficients unchanged. Its PDE error is therefore exactly unchanged, despite a clear reduction in interpolation amplification.
4. Stage-S-EIM changes later greedy snapshots. For the two Poisson problems its rank-50 median errors are essentially the same as Standard EIM, while its Lebesgue constants are substantially smaller. This demonstrates stability without sacrificing approximation accuracy.
5. For nonlinear diffusion, Stage-S-EIM improves several intermediate-rank cases but is slightly less accurate at rank 50. All rank-50 Picard runs end at `stalled` or `maxIter`; the exchange theorem does not control this nonlinear solver behavior.
6. Lebesgue stabilization also tends to reduce `cond(B)`, but it does not make the Galerkin/LSQ readout condition number uniformly bounded. These are distinct conditioning questions and should remain separate in the paper.

## Defensible paper claim

> The exchange safeguard converts the exponential worst-case interpolation amplification into a certified linear finite-grid bound while preserving the current trial space. Across rational dictionaries and three PDE benchmarks, it substantially reduces held-out Lebesgue constants and interpolation-matrix conditioning without degrading the Poisson approximation plateau. Downstream PDE accuracy changes only when stagewise stabilization alters future greedy spaces, and nonlinear-solver convergence remains a separate issue.
