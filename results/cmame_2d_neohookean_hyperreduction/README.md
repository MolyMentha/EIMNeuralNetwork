# 2D Finite-Strain Compressible Neo-Hookean Perforated-Plate Hyper-Reduction

**Question.** On a two-dimensional finite-strain solid mechanics problem whose online hyper-reduced Newton solver evaluates the nonlinear constitutive law and consistent tangent solely on the active element patches touching $n$ sampled DOFs, how often does orthonormal-basis Q-DEIM violate the cardinal threshold, and how does point-exchange stabilization affect collateral Lebesgue constants, clean accuracy, perturbation sensitivity, and Newton convergence?

## Problem and finite-element discretization

- **Domain**: Perforated square plate $\Omega = (-1,1)^2 \setminus \overline{B_{0.2}(0)}$ (identical geometry to the linear-elasticity benchmarks).
- **Constitutive model**: Plane-strain compressible Neo-Hookean hyperelasticity,
  $$\Psi(F) = \frac{\mu}{2}\bigl(\operatorname{tr}(F^\top F) - 2\bigr) - \mu\ln J + \frac{\lambda}{2}(\ln J)^2, \qquad E=10,\ \nu=0.3.$$
- **Boundary conditions**: Clamped bottom edge $y=-1$ ($\bm u=\bm 0$); traction-free sides $x=\pm 1$ and hole $|z|=0.2$; parametric localized oblique top-edge traction
  $$\bm t(x; c, w, A, S) = (1-x^2)^2 \frac{w^2}{(x-c)^2+w^2}\begin{pmatrix} S \\ -A \end{pmatrix},$$
  with $c\in[-0.65,0.65]$, $w\in[0.12,0.45]$, $A\in[0.5,1.8]$, $S\in[-1.5,1.5]$.
- **Discretization & mesh check**: Conforming 4-block O-grid $Q_1$ mesh with $14\times 14$ radial/sector subdivisions ($784$ elements, $840$ nodes, $1{,}650$ free DOFs) and $2\times 2$ Gauss quadrature. Over all $40$ held-out loads, peak displacement reaches $0.737$ (median $0.252$) and relative $L^2$ departure from small-strain linear elasticity reaches $19.7\%$ (median $9.1\%$). Prolongating the $784$-element solutions onto a nested $28\times 28$ mesh ($3{,}136$ elements, $6{,}438$ free DOFs) gives RMS mesh differences of $7.320\times 10^{-3}$ in relative $L^2$ and $5.561\times 10^{-2}$ in relative $H^1$ seminorm. All ROM errors are measured against the same $784$-element discrete FOM.

## Offline/online hyper-reduction protocol

- Five independent 4D Latin-hypercube training designs (`seeds = 301..305`), each with $96$ converged FOM solves, and $40$ disjoint held-out parameter vectors (`test_seed = 999`).
- State POD basis $V$ of rank $r=16$ from displacement snapshots; collateral spaces $U$ of ranks $n\in\{16, 24, 32, 48\}$ built from nonlinear internal-force snapshots $\bm g_{\mathrm{nl}}(\bm u) = \bm f_{\mathrm{int}}(\bm u) - K_0 \bm u$.
- Five selectors with $\tau=1.05$: Standard EIM, Post-S-EIM, Stage-S-EIM, orthonormal-basis Q-DEIM, and guarded Q-DEIM, plus full-assembly rank-$16$ POD-Galerkin control.
- **Strictly local online kernel**: Each Newton step evaluates displacements, Neo-Hookean 1st Piola–Kirchhoff stresses, and exact consistent tangents **only** on the active element patch $\mathcal{E}(S)$ touching the $n$ sampled DOFs ($\approx 50\text{--}56$ of $784$ elements at $n=48$, i.e. $6.4\text{--}7.1\%$ of the mesh), using compact local indexing with zero full-mesh allocations.
- Four-step load continuation with Armijo residual backtracking, relative tolerance $10^{-10}$, and up to $25$ updates per step. Perturbation arm adds a frozen, spatially paired smooth vector field bounded by $5\times 10^{-3}\max|B_{\mathrm{train}}|$ (zero derivative in tangent) at the sampled DOFs.

## Key audited results ($n=48$, 5-seed medians over 40 held-out RMS)

| Method ($n=48$) | $\widetilde\Lambda_{48}(\Xi)$ | Active elems | Total swaps (5 seeds) | Clean $L^2$ RMS | Clean $H^1$ RMS | Worst $L^2$ | Noise $L^2$ shift |
|---|---:|---:|---:|---:|---:|---:|---:|
| Standard EIM | 15.07 | 53 / 784 | 0 | $8.542\times 10^{-3}$ | $1.980\times 10^{-2}$ | $2.638\times 10^{-2}$ | $5.009\times 10^{-2}$ |
| Post-S-EIM | 12.06 | 56 / 784 | 32 | $7.944\times 10^{-3}$ | $2.017\times 10^{-2}$ | $1.949\times 10^{-2}$ | $3.415\times 10^{-2}$ |
| Stage-S-EIM | 10.65 | 50 / 784 | 123 (cum.) | $7.522\times 10^{-3}$ | $1.943\times 10^{-2}$ | $2.224\times 10^{-2}$ | $3.474\times 10^{-2}$ |
| Q-DEIM | 13.80 | 53 / 784 | 0 | $7.707\times 10^{-3}$ | $2.007\times 10^{-2}$ | $2.062\times 10^{-2}$ | $4.880\times 10^{-2}$ |
| Q-DEIM + guard | 12.85 | 53 / 784 | 7 | $7.492\times 10^{-3}$ | $2.007\times 10^{-2}$ | $1.798\times 10^{-2}$ | $3.484\times 10^{-2}$ |
| Full-assembly POD | --- | 784 / 784 | 0 | $3.769\times 10^{-3}$ | $1.863\times 10^{-2}$ | $1.507\times 10^{-2}$ | --- |

- All $8{,}000$ HROM solves (clean + perturbed) and $200$ full-assembly POD solves converged cleanly ($12\text{--}17$ total Newton updates across 4 load steps, median $13$).
- Across all $20$ seed--rank combinations, orthonormal-basis Q-DEIM triggered the cardinal exchange guard on $13/20$ instances (including $3/5$ seeds at $n=48$).

## Reproduce and audit

```bash
python -B run.py
python -B audit.py
python -B plot.py
```

Independent audit (`audit.py`, zero imports from `run.py`, see `audit.json`) checked all $8{,}000$ raw rows, $100$ operators, $40$ FOM equilibria (max residual $5.24\times 10^{-12}$), centered directional FD consistent tangents on FOM ($4.23\times 10^{-9}$) and local-patch HROM ($3.92\times 10^{-9}$), QR orthogonality ($3.25\times 10^{-15}$), interpolation identities ($1.78\times 10^{-13}$), zero guard violations, and $400$ stratified perturbed-start HROM re-solves (max $L^2$/$H^1$ discrepancy $1.13\times 10^{-13}$ / $1.21\times 10^{-13}$).
