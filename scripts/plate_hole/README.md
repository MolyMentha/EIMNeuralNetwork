# Plate with a hole: standard and stabilized EIM

Run from the paper workspace in PowerShell:

```powershell
matlab -batch "addpath('C:\Users\Amir092\OneDrive\文档\EIM_PDE 2\scripts'); run_stabilized_eim_plate_hole('full');"
matlab -batch "addpath('C:\Users\Amir092\OneDrive\文档\EIM_PDE 2\scripts'); run_stabilized_eim_plate_hole('full',struct('pointMode','boundary_enriched'));"
```

The original project is `D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM`.
The runner reads its existing `p3Ref`, with 99,396 displacement degrees of
freedom, 10,928 triangular elements and 76,496 quadrature points. The source
MAT files are not modified. The AFEM solution is used only for error
evaluation and field plots.

The domain is `(-1,1)^2 \ B(0,0.2)`. The material is plane strain with
`E=1`, `nu=0.3`. Displacement is `(1,0)` at `x=1` and `(-1,0)` at `x=-1`.
The top, bottom and circular-hole boundaries are traction free.

Each EIM step draws the same `n^2` Cauchy poles for standard and stagewise
selection. The holomorphic generating functions are `q(z)=1/(z-p)`.
Kolosov--Muskhelishvili formulas map the selected scalar functions into
displacement/stress basis blocks. Both complex potentials use the same
selected scalar span and have independent coefficients. There are four
real coefficients per scalar atom. Weighted boundary LSQ recovers these
coefficients using the original ridge parameter `1e-12`.

Post-S-EIM exchanges only interpolation points in a fixed scalar space with
`tau=1.05`. Its KM boundary-LSQ solution therefore equals standard EIM's
solution. Stage-S-EIM uses stabilized point sets at subsequent enrichment
steps and can select different poles.

The full experiment uses seeds `2028:2032` and ranks
`[0,5,10,20,40,60,80,100]`. At seed 2028, the original training points and all
100 originally selected poles are reproduced. Two separate analytic
backbones are evaluated: four polynomial plus two Laurent modes, and
polynomials of order `0:71` plus Laurent orders `1:6`. The latter is the
configuration previously chosen in the original project's boundary
validation study. The scalar dimension at `n=100` is respectively 106 and
178, giving 424 and 712 real coefficients. The enriched-space accuracy
must not be attributed entirely to EIM selection or stabilization.

The original candidate interpolation set has 700 interior points separated
from the boundary. The boundary-enriched set adds 1,760 boundary midpoint
points and four corners, for 2,464 candidate interpolation points. A 121x121
independent interior grid tests interpolation amplification. The coefficient
validation boundary uses 640 midpoints per side and 960 on the hole. These
points are disjoint from the fitting and boundary-enriched selection grids.

Displacement L2, full H1, H1 seminorm, stress Frobenius L2, elastic-energy,
plane-strain von Mises and hoop-stress errors are reported. Analytic KM
gradients are compared directly with P3-AFEM gradients at quadrature points.
The neural/meshfree solution is not interpolated into a lower-order FEM
space before its derivative error is evaluated. The additional evaluator
is checked against the original project's field evaluator and finite
differences.

The recorded AFEM self-difference comes from 99,360 and 99,396 DOFs. It is
retained as provenance, not interpreted as a comprehensive mesh-convergence
certificate.

Outputs include paired-seed raw CSV/MAT files, median tables, displacement
and stress maps, hoop-stress traces, interpolation diagnostics, and
convergence figures in PNG, PDF and EPS. Error-map colour caps affect display
only. All integral errors include the full quadrature domain.

High-order KM boundary matrices can trigger the original solver's numerical
rank warnings. The original readout is retained to reproduce its recorded
solution. Lowering the scalar interpolation Lebesgue constant does not
certify the stability of this separate boundary-LSQ matrix.
