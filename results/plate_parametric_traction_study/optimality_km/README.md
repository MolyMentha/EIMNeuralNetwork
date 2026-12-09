# Can the best interpolation points on a plate beat the archived designs?

**Object and scope.** Keep the complex scalar KM Cauchy trial space fixed:
`V = span{1/(z-p_i), i=1,...,100}`, on the **closed material** (square
[-1,1]² minus the open disk of exact radius R=1/5). The infimum Λ* ranges
over any 100 distinct, unisolvent points of that entire two-dimensional
material. It does not restrict sensors to the boundary or to any candidate
grid. This is not a certificate for the mechanical stress, the full KM
displacement fit, or the separate 1D traction family.

**Results.** All 20 archive records (2 training grids × 5 seeds ×
Standard/Stage pole sequences; only 14 distinct ordered pole arrays) give a
strict improvement on the universal lower bound 1. Certified lower endpoints
range from 1.00007842 to 1.02080201. The intervals below enclose separate
five-seed medians; the factor interval is computed from **paired** bounds
on each operator/space, not by dividing medians. Endpoints rounded outward.

| Archived selection | Median best possible Λ* | Median actual factor Λ(selection)/Λ* |
|---|---:|---:|
| Interior Post-S-EIM | [1.00748, 6.03691] | [213.00, 1257.56] |
| Interior Stage-S-EIM | [1.00552, 6.03691] | [206.87, 1106.96] |
| Boundary-enriched Post-S-EIM | [1.01262, 4.06121] | [1, 4.01059] |
| Boundary-enriched Stage-S-EIM | [1.01262, 4.06121] | [1, 4.01059] |

The packing bounds alone are weak and do not prove the near equality of
the enriched design and the optimum. Conversely, explicit feasible
comparison nodes on the **same interior-trained space** prove the poor
interior designs really are suboptimal: every archived interior Stage
operator is at least 140 times worse than its continuous-domain optimum.
These operators were stabilized on the interior training grid, not by
maximizing over the entire plate. The comparison is therefore not a failure
of the theorem for continuous-domain exchange.

**Whole-material lower certificate.** For each pole p_i let y_i be a nearest
material point and d_i=|p_i−y_i|. For an exterior pole set y_i equal to its
square projection, c_i=1. For a pole in the hole set y_i=R p_i/|p_i|,
c_i=|p_i|/R (all archived hole poles are nonzero). Throughout the material,

    |z−p_i|² ≥ d_i² + c_i |z−y_i|².

For exterior poles this follows from the nearest-point projection inequality
on the convex square. For inner poles the difference of the two sides is
(1−c_i)(|z|²−R²) ≥ 0. The strict 1/L-superlevel of the unit-norm witness
d_i/(z−p_i) is therefore inside the ball of center y_i and radius
d_i sqrt((L²−1)/c_i). All 4,950 pairs of balls are separated.

Add **one extra witness** f(z)=P₀/[(z−p_a)(z−p_b)], with distinct poles and
P₀=|z₀−p_a||z₀−p_b| for a dyadic outer-boundary anchor z₀. Partial fractions
put f in V, and |f(z₀)|=1; equality with the global norm is unnecessary.
On each ball use |z−p_j| ≥ max(d_j,|y_i−p_j|−radius_i), j=a,b. The product
of the two lower bounds is strictly larger than L P₀ on all 100 balls, so f
cannot be high in any of them. Thus all 101 strict superlevel sets are
pairwise disjoint on the **full** domain. Every 100-node set misses one.
That witness has global norm ≥1 and all measurements ≤1/L, hence Λ*≥L.
No assumption that boundary disjointness implies interior disjointness is used.

**Arithmetic.** Floating arithmetic only proposes L, the pole pair and the
dyadic anchor. The final verification uses exact binary64 coordinates
converted to rationals, rational R and L, and integer square roots rounded
outwards on a 2⁻⁷⁰ grid. Each nonrational hole projection is enclosed in
a rational box. The proof uses its nearest dyadic center and enlarges the
ball by a certified centre error. The smallest positive ball separation over
all records exceeded 3.5×10⁻⁸; the minimum squared product inequality ratio
exceeded one by 9.2×10⁻⁷. The witness family is deliberately restricted;
the search does not optimize the true Λ*.

**Upper certificate and admissibility.** For each archived space, evaluate
its 100 columns on 2,048 independent feasible nodes along all outer sides
and just outside the exact hole circle. Freeze QR pivots and refine by the
one-row exchange threshold 1.01. Every proposed binary64 candidate is
checked for feasibility by exact rational arithmetic. Regardless of the
quality of this search, the actual selected 100 nodes give an upper bound
on Λ*. Bracket their full-domain amplification with the old product/branch
certificate at 0.2% relative width. Take the smaller of this upper bound
and the archived admissible same-space upper bounds (no comparison across
different pole spaces). Combined with a certified lower bound for the
archived operator this gives a **lower** bound on its instance ratio.
Upper enclosures share the explicitly documented IEEE roundoff assumptions
of ../certificate/README.md; the optimum lower bounds above use exact
rational inequalities independently.

Some archived binary64 circle nodes lie infinitesimally inside the exact
hole. When necessary, interpret their admissible counterpart as the radial
projection to |z|=R; the archived source files are untouched. To transfer
the frozen cardinal upper/lower enclosures to the corrected nodes, let
T_ij=h_j(corrected x_i) and let δ bound all displacements by exact square
roots. In the full complex disks |z−x_i|≤r=2⁻¹⁸ (no poles there), bound
the sum of cardinal moduli by M<4 using the archived interval product
code; the observed upper was <1.003. For each bounded phase vector apply
the Cauchy integral formula to its cardinal combination before taking the
supremum. This gives ||T−I||∞ ≤ ε=4δ/(r−δ)<1.6×10⁻¹¹ for every operator.
Thus corrected cardinal amplification lies between the archived lower
divided by 1+ε and the archived upper divided by 1−ε. This both certifies
unisolvency and avoids treating an observation outside the closed material
as admissible.

**Reproduce.** In this directory, with Python, NumPy, SciPy and h5py:

    py -B run.py
    py -B run.py --verify-only
    py -B feasible_comparator.py

- `witnesses.json`, `space_bounds.csv`: exact rational thresholds, anchor
  parameters and pole pairs, lower endpoints and proof margins.
- `operator_bounds.csv`, `audit.json`: all 50 archived methods/runs paired
  to the correct lower bound, projection checks and input/script hashes.
- `feasible_nodes.json`, `feasible_comparison.csv`, `feasible_audit.json`:
  same-space independently admissible trial point sets in exact binary64
  hex, upper enclosure on the optimum and both bounds on each operator ratio.
