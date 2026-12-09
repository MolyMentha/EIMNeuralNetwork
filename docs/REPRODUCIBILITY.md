# Reproduction guide

## Self-contained Python interpolation tests

Install `requirements-core.txt` and run `python -m pytest`.
The executable core driver accepts `--quick` and `--output-dir`.
Omit `--quick` for the full historical configuration; always use a new output
directory to avoid replacing committed records.

The original full results are in `results/stabilized_eim_full/`.
Q-DEIM/guard experiments are in `results/cmame_qdeim_guard/`; consult its
README before running experiment-local drivers, which write to their own
directory. Its plots also read the original core and noise CSV files.

## Ten-dimensional Poisson

The PDE is -Delta u=f on (0,1)^10 with zero Dirichlet data.
`scripts/run_poisson10d_linear_stage.py` uses independent fresh
`ceil(A*k)` batches, three A values and ten paired seeds. CUDA-enabled PyTorch
is required for its frozen complex128 selection backend:

```bash
python -m pip install -r requirements-pde.txt
python scripts/run_poisson10d_linear_stage.py --output results/new_poisson10d
```

The saved results use 1,024 selection, 8,192 LSQ fitting and 32,768 error points.
Both targets are preserved: a 64-term rational mixture and a sine product.
The mixture matches the dictionary construction; it is not evidence of
uniform superiority for general Poisson solutions.

To inspect the historical audit using its included fixed-baseline archive:

```bash
python scripts/audit_poisson10d_linear_stage.py --archive results/poisson10d_linear_stage/fixed
```

The figure in the manuscript uses the supplementary evaluation at
`results/poisson10d_linear_stage/table6_step20/`, with 20:20:240 ranks.
To redraw it from its stored statistics:

```bash
python scripts/plot_poisson10d_step20.py --destination paper
```

## External dependencies of historical PDE drivers

The following drivers are archived with their original paths. They have not
been rewritten and are **not** claimed to run on a fresh machine without setup:

| Driver | External requirement |
|---|---|
| `scripts/run_stabilized_eim_pde_suite.m` | MATLAB and `RandomizedPDEEIMFramework` |
| `scripts/run_stabilized_eim_plate_hole.m` and `scripts/plate_hole/` | `PlateHole_KM_RandomizedEIM`, AFEM reference and original checkpoints |
| `results/p0_lshape_multiscale_galerkin/run.py` | Archived `iclr_unified_lshape_common`/`iclr_weak_lshape`, external `cauchynn_pde` package and `P2AFEMReference.mat` |
| Frozen V150 MATLAB grid comparison | Original framework/function paths specified in its driver |

The historical reference paths include `D:\Matlab Files\EINN\...` and
`D:\Python Files\EIM_CauchyNN_Comparison`. Update a working copy or provide
the external project before regenerating these experiments. Do not edit the
sealed historical records merely to satisfy a checksum.
The helper Python modules are included in `scripts/`, but the historical
L-shape driver still points to its original archive layout.

Experiment-local mechanics scripts may have additional requirements; read
their README and imports. Availability of a result table does not mean every
external reference solver is bundled.

## Audits and provenance

Historical audit JSON files describe the original runs, not a claim that
every long experiment was rerun during repository preparation. The separate
`docs/VALIDATION.md` records checks actually run for this release.
Absolute paths in old audit metadata describe original provenance and are not
portable path configuration.

The experimental limiter alternative in `supplementary/limited_eim_comparison/`
is not the main S-EIM algorithm. It can sacrifice reproduction of raw selected
atoms. Its comparison and negative outcomes are intentionally retained.
