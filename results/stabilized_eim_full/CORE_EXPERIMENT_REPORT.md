# Stabilized EIM core experiment report

## Automated checks

- Bad-example dimensions: 2--30.
- Standard EIM matched `2^n-1`; stabilized EIM used one exchange and returned `Lambda=1`.
- Rational experiment seeds: 10.
- Maximum rational rank: 50.
- All stabilized training-grid runs passed `hmax <= tau` and `Lambda <= tau*n` within tolerance.

## Fixed-space results at the largest rank

| method | median held-out Lambda | median relative L2 | median cond(B) | median exchanges |
|---|---:|---:|---:|---:|
| CPQR | 1.8944e+01 | 1.1040e-01 | 1.5974e+05 | 0.0 |
| Post-S-EIM | 1.0753e+01 | 8.5143e-02 | 9.4411e+04 | 23.5 |
| Standard EIM | 1.7400e+01 | 1.1247e-01 | 1.5340e+05 | 0.0 |

## Grid certification

- Largest observed training ratio `Lambda_train/(tau*n)`: 0.343777.
- Largest held-out proxy `Lambda_test/(tau*n)`: 0.343960.

## Interpretation

The fixed-space comparison is the causal test of the point-exchange safeguard. Stage-S-EIM additionally changes later greedy snapshots and is therefore reported separately. The held-out ratios quantify the gap between the unconditional finite-grid bound and continuous-domain behavior.
