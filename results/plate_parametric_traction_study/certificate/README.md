# Continuous-domain certificate: archived KM scalar pole spans

**Quantity.** On the closed material domain (the square [-1,1]^2 excluding
the OPEN disk of radius 1/5), certify the maximum of the sum of absolute
scalar cardinal values. Each operator has 100 distinct poles and 100 distinct
nodes. The fixed polynomial/Laurent backbone in the separate KM boundary
fit is not part of this norm. This is NOT a statement about stress error or
the 1D norm of the parameterized traction interpolant.

**Coverage.** Two historic candidate sets (700 interior points versus
the same sample enriched with edge/hole points), seeds 2028–2032, five rules,
50 operators. Standard and Stage load actual final pivots from the MAT.
Post replays the stored normalized basis exchange (including MATLAB's tie
break) and verifies the archived number of exchanges. The training maxima
for all 30 old operators are reproduced and the archived held-out maxima
checked against the continuous upper bounds. New Q-DEIM and strong RRQR
controls (20 total) use the STANDARD span. Q-DEIM pivots columns of the
adjoint of the thin orthonormal grid basis. For this exactly rank-100
transposed matrix, the strong-RRQR exchange score reduces to the absolute
selected/unselected interpolation coefficient; refine QR pivots until the
largest coefficient is at most 1.05 (plus production decision tolerance).
This control is not a new mathematical exchange rule.

**Bounds without an inverse.** Write the poles as \(p_j\), nodes as \(x_j\).
The Cauchy span consists of all rational functions with numerator degree at
most 99 and denominator \(D(z)=\prod_j(z-p_j)\). Thus

\[
 |h_i(z)|=
 \frac{\prod_j |x_i-p_j|}{\prod_{j\ne i}|x_i-x_j|}
 \frac{\prod_{j\ne i}|z-x_j|}{\prod_j|z-p_j|}.
\]

Every pole is strictly outside the closed material, checked with a margin.
For any fixed vector with \(|a_i|\le1\), \(\sum_i a_i h_i(z)\) is
holomorphic on the material and continuous on its closure. Its modulus
is bounded by its maximum on the **entire boundary**, including the
hole. Taking a supremum over phases yields the same result for the
Lebesgue function; we do not treat that function itself as holomorphic.

The boundary is partitioned into four line segments and four rationally
parameterized quarter circles. With \(0\le t\le1\), the latter are rotations
of \((1-t^2+2it)/(5(1+t^2))\), of speed at most 2/5. Each square side has
speed 2. On a dyadic parameter cell of width \(\Delta t\), the image is
within radius \(\rho=\Delta t\) of the center image on the edges, or
\(\rho=\Delta t/4\) on the arcs. Numerator and denominator distance factors
are bounded by their center distances plus/minus this radius. Positive
product/division using upper numerator and lower denominator bounds is
valid throughout the cell. If a denominator lower bound is not positive,
bisect. Lower witnesses use cell centers and initial endpoints. Stop a cell
only if its upper is within 0.1% of the current best lower. No unsampled
cell is discarded without a bound. Each certificate evaluated 2,994–22,918 cells.

**Floating-point enclosure convention.** Poles/nodes are exact frozen
binary64 coordinates (no projection of rounded archive nodes to the circle).
The maximization is over the analytic radius 1/5 circle, not a polygonal
FE mesh. Floating protection uses IEEE binary64 round-to-nearest elementary
arithmetic and correctly rounded square root, not high precision alone.

- Expand every distance bound by \(2^{-40}\) absolutely. Stored coordinates
  have modulus below 8, all parameter midpoints are dyadic, the circular
  numerator is bounded by 2 and its denominator lies in [1,2]. The
  componentwise center evaluation error is below \(2^{-46}\) (including
  conversion of 1/5 to double); coordinate subtraction costs at most
  \(2^{-49}\) absolutely. On distances below 16 the two squares, sum and
  square root add less than \(2^{-45}\) absolute error; forming the interval
  endpoints costs less than another \(2^{-48}\). Together these are
  well below the adopted padding. Circle speeds are bounded using a
  deliberately larger dyadic cell radius.
- Each product and each nonnegative sum has at most 100 factors or terms.
  Before products the code checks that positive subproducts remain between
  \(10^{-220}\) and \(10^{100}\) by multiplying clipped small and large
  factors separately. Pole/node separation is checked. The relative
  safety margin \(2^{-36}\) on the constants and final sums exceeds
  \(\gamma_{700}=700u/(1-700u)\) for \(u=2^{-53}\), which covers positive
  product, deleted-index operations, division and summation. The deleted
  products avoid division by zero. An unbounded upper only triggers further
  subdivision. These are explicit floating-error margins, not formal
  verification of hardware or library implementations.

**Independent checks.** Direct complex collocation solves in the original
pole coordinates reproduce all 50 peak witnesses; six independent 70-digit
complex cardinal evaluations agree with those solves to \(1.43\,10^{-14}\)
relative. Single-pole tests, one pole in the hole and one outside the
square, bracket their known exact continuous maxima. These numerical
checks do not replace the covering argument.

**Five-seed medians.** Medians of the five lower and five upper endpoints
enclose the median of the actual continuous maxima. Values rounded outward:

| Scalar selector | Interior | Boundary-enriched |
|---|---:|---:|
| Standard EIM | [1497.90,1499.41] | [4.0571,4.0613] |
| Post-S-EIM | [1266.08,1267.35] | [4.0571,4.0613] |
| Stage-S-EIM | [1128.86,1129.99] | [4.0571,4.0613] |
| Q-DEIM (new control) | [1266.08,1267.35] | [4.8928,4.8978] |
| Strong RRQR (new control) | [1266.08,1267.35] | [4.5186,4.5232] |

Coincident medians do not imply all individual operators are identical.
With boundary enrichment the old probe median 3.9367 for the first three
selectors underestimated the continuous median; it was not a certificate.
The grid change alters candidate count, locations, and potentially the
selected poles, so it is not a fixed-budget causal comparison.

**Reproduce.** Run 'py certify_boundary.py --output data_final' then
'py verify_certificate.py' in this directory. Dependencies: Python, NumPy,
SciPy, h5py and mpmath. Inputs: sibling project results
stabilized_eim_plate_hole_full and stabilized_eim_plate_hole_full_boundary_enriched.
The formal files are data_final/continuous_bounds.csv, data_final/summary.csv,
data_final/audit.json, MATLAB one-based selected rows and verification.json.
The separate data/ is a preliminary 1%-width run for the 30 archived operators.
