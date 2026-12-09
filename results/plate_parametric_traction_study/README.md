# Parametric boundary-traction experiment

Start with [RESULTS_ZH.md](RESULTS_ZH.md), [protocol](protocol.json), and [verified output fingerprints](completion.json).
This directory contains a stand-alone experiment, not a manuscript revision.

## Reproduce

Python 3.14 on Windows; NumPy, SciPy, pandas, Matplotlib, h5py and mpmath.
For a full recomputation, use an independent copy of this study directory
under the same parent project results folder. Keep the released copy intact.
The historic KM certificates read the two archived sibling results directories;
the FE builder reads the existing archived MATLAB P3 mesh/field identified by
path and SHA-256 in fem/summary.json and fem/build_response.py. No fresh FE
solutions are obtained from the new sampled state or from an interpolated
reference. The case table is CSV, and the stress sensor dual weights are
published so that new bounded or random sensor perturbations can be evaluated
without another elasticity solve.

PowerShell from the study copy:

    py selectors/test_selectors.py
    py run_traction.py prepare
    py fem/build_response.py --out fem
    py fem/check_patch.py
    py run_traction.py physics
    py fem/check_full_response.py
    py selectors/load_certificate.py
    py selectors/test_load_certificate.py
    Push-Location certificate
    py certify_boundary.py --output data_final
    py verify_certificate.py
    Pop-Location
    py report.py

When reusing the published FEM maps and only rerunning design/physics, both
steps accept `--data-dir PATH`. The validation and report consume the released
`data/` layout by default. The archived lower-accuracy KM preflight (certificate/data)
is **not** used by the report: it uses certificate/data_final only.

## Reading the datasets

- data/design.npz and operators.json: all training, unseen parameters, random
  noise fields, selected columns, node indices and pivot history. The formal
  load dataset uses zero-based indices; original KM control rows are separately
  labelled as MATLAB one-based indices.
- data/case_errors.csv: same-mesh complete traction FE reference and prediction,
  signed and absolute error, cross-mesh diagnostic and worst-case total error.
  data/noise.csv: random 95th percentile/RMS total error pooled over held-out
  cases and common noise draws *per operator*, plus noise-only gain. The 128
  noise draws and 231 cases are not independent training replications.
- data/by_operator.csv, summary_medians.csv, paired_vs_standard.csv: do not
  mix medians across training seeds with within-seed RMS across profiles.
- selectors/load_certificate.csv: tight continuum bounds for each of the 175
  new one-dimensional traction operators; see selectors/LOAD_CERTIFICATE.md.
- certificate/data_final/continuous_bounds.csv: full boundary enclosures for
  50 existing-space two-dimensional scalar Cauchy operators; see certificate/README.md.
- fem/full_response_checks.json: independent complete direct mechanical solves
  checking the implementation of the discrete stress observable. The finite
  element convergence check is not a guaranteed continuum stress error bound.
