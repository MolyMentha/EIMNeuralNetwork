# Stabilized-EIM adversarial-noise experiment

## Configuration

- 10 paired seeds; maximum rank `80`.
- Independent selection and verification point sets.
- The fixed-space Standard/Post comparison uses identical atoms and normalization.
- Unit-modulus adversarial noise is chosen from the held-out cardinal vector.

## Results at n=80

| method | adversarial gain | random q95 gain | cond(B) | exchanges |
|---|---:|---:|---:|---:|
| Standard EIM | 2.9583e+01 | 7.1890e+00 | 3.0789e+06 | 0.0 |
| Post-S-EIM | 1.5795e+01 | 4.1487e+00 | 1.9077e+06 | 42.5 |
| Stage-S-EIM | 1.5746e+01 | 3.8588e+00 | 1.7604e+06 | 280.5 |
| CPQR | 2.9896e+01 | 7.5710e+00 | 3.7673e+06 | 0.0 |

## Findings

1. Post-S-EIM reduces the median worst-case noise amplification by `46.6%` at n=80 while preserving the trial space.
2. Stage-S-EIM reduces the median worst-case amplification by `46.8%`, but includes changes to later selected atoms.
3. The Post-S-EIM reduction in the 95th-percentile random-phase gain is `42.3%`. This comparison shows whether the safeguard mainly protects against coherent worst-case perturbations or also benefits typical noise.
4. Every constructed adversarial perturbation realizes the held-out Lebesgue constant to the prescribed numerical tolerance.
5. The experiment validates interpolation robustness only; it does not imply improved conditioning of an unrelated Galerkin, LSQ, or nonlinear readout.

## Threshold sweep at n=80

| tau | adversarial gain | cond(B) | exchanges |
|---:|---:|---:|---:|
| 1.01 | 1.4349e+01 | 1.8344e+06 | 77.5 |
| 1.05 | 1.5795e+01 | 1.9077e+06 | 42.5 |
| 1.2 | 2.3389e+01 | 2.3640e+06 | 10.0 |
| 2 | 2.9583e+01 | 3.0789e+06 | 0.0 |
