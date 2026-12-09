# A nonlinear sensor-driven thermal-fin ROM (CMAME revision P0-1)

**Question.** When the interpolation is actually used inside a nonlinear reduced solve, does a smaller Lebesgue constant produce a more accurate solution or rescue Newton convergence? This benchmark distinguishes those questions. It is a nondimensional, steady, one-dimensional engineering heat-transfer model, not a large-deformation mechanics validation.

## Problem and references

On a fin of unit length, the temperature departure from ambient satisfies

    −0.035 T″ + b(x;c,w) T³ = A (1+0.35 cos(2πx)),   T(0)=T(1)=0,
    b(x;c,w) = 4 + 36/[1+((x−c)/w)²].

The positive cubic models spatially localized nonlinear heat loss; this is a specified model law, not the physical Stefan–Boltzmann law. Vary loss center c∈[0.15,0.85], width w∈[0.025,0.12] and source amplitude A∈[1,3]. A 256-element P1 finite element reference uses the exact diffusion stiffness and nodally lumped quadrature for load and reaction (255 interior evaluations). A 512-element check of all 40 held-out parameters compares the coarse P1 temperature prolongated to the fine grid with the fine temperature. Their held-out RMS differences are 6.666e−5 in relative L2 and 1.205e−2 in relative energy seminorm. Main errors are relative to the **same 256-element FOM**, not a continuum-exact solution. L2 uses the consistent P1 mass integral; the energy seminorm is sqrt(k) times the L2 derivative norm.

## Offline/online separation

Each of five independent Latin-hypercube designs gives 96 converged FOM snapshots. The common 40 held-out parameters are disjoint from all designs. The state basis V is rank 10 POD in the lumped mass metric (identical subspace to Euclidean POD on this uniform mesh). From the unnormalized nonlinear snapshots b(x;c,w)T(x)^3, empirical interpolation picks a collateral space U of dimension n=8,16,32:

- Standard EIM selects the snapshot and point with the largest absolute interpolation residual. Post-S-EIM retains these selected snapshots and exchanges nodes. Stage-S-EIM tests/exchanges after every enrichment and therefore may change subsequent snapshots.
- Q-DEIM applies column-pivoted QR to the transpose of an **orthonormal** basis of the Standard space. Its guarded version checks the same space for single-entry violations at τ=1.05, without forcing a pivot if none is needed. Ordinary EIM, Post, Q and guarded Q share the identical collateral space at each seed/rank.
- The independent probe set contains all 256 element midpoints plus the two endpoints (the candidate set consists only of the 255 interior nodes). The continuous snapshot extension is the analytic coefficient b times the cube of the continuous P1 temperature; the Lebesgue row-sum maximum on these probes is a diagnostic, not a continuous certificate.

With H=U(U[S,:])⁻¹, h=1/256, W=V[S,:], D=h VᵀH, reduced stiffness Kᵣ and reduced load Fᵣ, Newton uses

    R(a)=Kᵣa + D[b(S)⊙(Wa)³ + e(S)] − Fᵣ,
    J(a)=Kᵣ + D diag(3 b(S)⊙(Wa)²) W.

The online kernel takes only n coordinates, n state rows and an r×n matrix; it never evaluates a 255-entry nonlinear field or assembles a full tangent. The load is affine and preprojected. Full state reconstruction and residual snapshot comparisons are offline diagnostics. The state rank and coefficient solver are common across methods. The exact (non-hyper-reduced) rank-10 POD–Galerkin control evaluates all 255 entries and converges on all 200 seed/held-out pairs.

Every solve starts at zero and uses damped Newton with residual-norm backtracking, 1e−10 relative tolerance and at most 35 updates. In the perturbation arm a frozen, smooth spatial field e=ηs[sin(26πx+φ)+cos(58πx+ψ)]/2 is added to sampled reaction data, where s is the training-only maximum reaction value and the two phases depend only on the held-out index. This perturbation has derivative zero and acts on the residual but not the tangent law. Its sup norm is bounded by ηs; it is **not** an adversarial stability constant. Pairing is by spatial location, not sensor index. Both perturbed and clean errors use the noise-free FOM reference.

## Results

For each seed take RMS over all 40 held-out inputs, then the median over five seeds; reported Lebesgue values are medians of seed-specific maxima rather than an aggregate maximum. At η=10⁻³, “shift” is the relative L2 difference between the perturbed and clean ROM (denominator: clean FOM L2).

| n=32 selector | candidate Λ | independent-probe Λ | clean L2 | clean energy | noise-induced shift | exchanges, five seeds |
|---|---:|---:|---:|---:|---:|---:|
| Standard | 3.4521 | 3.4769 | 3.109e−3 | 2.254e−2 | 1.590e−4 | 0 |
| Post | 2.3697 | 2.3672 | 3.022e−3 | 2.244e−2 | 1.458e−4 | 41 |
| Stage | 2.3732 | 2.3662 | 3.023e−3 | 2.229e−2 | 1.506e−4 | 82 (cumulative) |
| Q-DEIM | 2.3285 | 2.3268 | 3.055e−3 | 2.242e−2 | 1.289e−4 | 0 |
| Q-DEIM + guard | 2.3285 | 2.3268 | 3.055e−3 | 2.242e−2 | 1.289e−4 | 0 |

All 6,000 method/parameter/seed/rank/noise runs converged in 5–7 updates (median 6). The exact nonlinear POD control gives 3.048e−3 and 2.228e−2 respectively, also at median 6 updates. It is not a best-approximation lower bound for the state errors. Increasing rank matters more than point selection: Standard clean L2 goes 3.722e−2 → 9.878e−3 → 3.109e−3 at ranks 8/16/32. At rank 32, exchanges reduce worst measured interpolation amplification and mildly alter state errors, but **did not rescue or speed up Newton convergence** in this problem. Q-DEIM passed the exchange threshold on every one of the 15 seed/rank configurations, which does not eliminate the cost of scanning for violations. Point sampling reduces scalar reaction evaluations; no wall-clock or universal speed advantage is asserted.

## Reproduce and audit

Run in this directory with Python, NumPy, SciPy:

    py -B run.py
    py -B audit.py

- The pre-run [protocol](protocol.json) records meshes, ranks, held-out design, noise, and tolerances. [Full results](raw.csv) have all 6,000 paired solves; [summary](summary.csv), [operator metrics](operators.csv), [all selected snapshots and nodes](nodes.json), [Galerkin control](pod.csv), and [mesh checks](fom.csv) are separate. The five NPZ files preserve reference temperatures, reduced bases and data for replay. No training was performed on held-out solutions.
- Independent [audit](audit.py) does not import the runner. It re-evaluates matrices, exact FOM residuals, orthogonal QR rows, exchange and interpolation identities, probe norms and directional finite-difference Jacobians. On 450 held-out cases it independently re-solves the reduced equations from a different initialization; the worst absolute discrepancy in relative L2 or energy error is 1.20e−11. The worst relative Jacobian directional discrepancy is 1.66e−11. The complete [audit record](audit.json) contains coverage, hash and mesh checks. No FE nonlinear-access count should be read as hardware wall time.
