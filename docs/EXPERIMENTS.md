# Experiment index

| Question | Driver / evidence |
|---|---|
| Exponential EIM growth, Post/Stage exchanges, rational interpolation | `scripts/run_stabilized_eim_core_experiments.py`, `results/stabilized_eim_full/` |
| Noise amplification and tolerance sensitivity | `scripts/run_stabilized_eim_adversarial_noise.py`, `results/stabilized_eim_adversarial_noise/` |
| Raw CPQR vs orthogonal Q-DEIM and exchange safeguard | `results/cmame_qdeim_guard/` |
| Finite grid vs independent probes | `results/stabilized_eim_frozen_v150_grids_20261123/` |
| Weak-selection theorem diagnostics | `results/thm36_weak_selection/` (historical theorem numbering) |
| L-shaped Poisson, multiscale poles and Galerkin conditioning | `results/p0_lshape_multiscale_galerkin/` |
| Nonlinear diffusion / CauchyNN comparisons | `scripts/cauchynn_benchmarks/`, `results/cauchynn_benchmarks/`, historical PDE suite |
| Plate with a hole and continuous boundary certification | `results/stabilized_eim_plate_hole_full*/`, `scripts/plate_hole/` |
| Parameterized boundary tractions and hoop-stress noise | `results/plate_parametric_traction_study/`, `results/cmame_plate_local_qoi/` |
| EIM vs unscreened random poles on a common KM readout | `results/plate_km_randomized_eim_vs_rfm/` |
| Nonlinear hyperreduction diagnostics | `results/cmame_newton_hyperreduction/`, `results/cmame_2d_neohookean_hyperreduction/` |
| Ten-dimensional fixed vs fresh dictionaries | `scripts/run_poisson10d_linear_stage.py`, `results/poisson10d_linear_stage/` |
| Limiter alternative: stability vs atom reproduction | `supplementary/limited_eim_comparison/`, `results/limited_eim_comparison/` |

Tables and figures can use different checkpoints, ranks, spaces or reference
solutions. Consult the per-experiment protocol before comparing numbers.
