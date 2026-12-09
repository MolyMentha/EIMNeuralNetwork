# Continuous upper/lower bounds for the NEW traction readouts

This is a certificate on the full physical top edge, parametrized by x∈[−1,1],
for the traction interpolant. It is not the old two-dimensional complex-pole
certificate and does not certify a continuum elasticity stress. The exact
inputs here are the binary64 centers, widths and node coordinates archived in
`../data/design.npz`. No chemistry/PDE discretization parameters enter.

For a row of snapshots b(x) define B from its values at the selected nodes,
X an arbitrary computed binary64 approximate inverse, R=I−BX, and h=bB⁻¹.
If a certified induced row-sum bound ρ∞ for R is <1, B is nonsingular.
Because bX=h(I−R), the true norm ||h(x)||₁ lies between ||bX||₁/(1+ρ∞)
and ||bX||₁/(1−ρ∞). For the largest absolute cardinal entry replace the
row-sum norm of R by its column-sum norm ρ₁ and use the vector max-norm.
This certification does not assume that the inverse algorithm is accurate.

**Between evaluated positions.** The bubble a=(1−x²)² has |a|≤1, |a′|≤4,
|a″|≤8. The Cauchy factor l=w²/((x−c)²+w²) has |l|≤1 and
|l⁽ᵏ⁾|≤k!/wᵏ, by the sum of its two simple pole fractions. Hence each
snapshot has sup |b″ⱼ|≤Mⱼ=8+8/wⱼ+2/wⱼ². For the j-th component of bX
use the sum of the M values times the corresponding absolute column of X.
The difference between a twice-differentiable scalar function and the
straight line through its endpoint values is at most sup|f″| times
(interval length)²/8. Componentwise addition bounds the ℓ¹ interpolation
remainder; taking the largest component instead bounds the ℓ∞ remainder.
The norm of the chord is bounded by the larger of its endpoint norms.
We cover the entire edge by dyadic intervals, discard an interval only when
both of its proved upper bounds are sufficiently close to global lower bounds,
and return the largest upper bound on any retained leaf. Continuous upper
bounds are not estimated by extrapolating from a finite validation grid.

**Floating-point envelope.** All computations use IEEE binary64; require
ordinary correctly rounded basic operations and a float64 BLAS whose matrix
product satisfies the standard dot-product forward-error bound (no reduced-
precision products). All test inputs are binary64 and within the domain
checked by the source; the dyadic endpoints and their midpoints are exact.
Let e=2⁻⁵² and g=4096(n+1)e. Evaluation uses
((1−x)(1+x))² w² / ((x−c)²+w²); nontrivial operations are positive
products/quotients and a sum of nonnegative terms. Each nonzero b value
has a relative error below 32e (roundoff in the squared difference enters
the denominator with weight ≤1). For a naive sequential dot product of
n terms the absolute error is at most γ_(2n) times the sum of absolute
products, with γ_k=ke/(1−ke); these bounds also cover FMA and reassociation
with no longer accumulation chains. The subsequent absolute row sum is
bounded using γ_n. Since |bⱼ|≤1, the total additive uncertainty in either
returned endpoint norm of bX is safely bounded by
g(1+Σᵢⱼ|Xᵢⱼ|). The same envelope covers a residual row sum, including
subtraction of the identity. For a residual column use
ng(1+maxⱼΣᵢ|Xᵢⱼ|). The factors in g exceed those of these composite bounds
by over two orders of magnitude; they include rounding of the sums of |X|.
Curvature estimates, residual bounds, and endpoint upper bounds are padded
outward by (1+g), and endpoint lower bounds by (1−g), which covers the
remaining O(n) positive arithmetic operations. No input is near overflow
or underflow at the certified range/resolution. This is a forward-error
certificate under that arithmetic model, not an interval-verified FE solve.

Each row reports bounds on both maxₓ Σᵢ|hᵢ(x)| and maxₓ,ᵢ |hᵢ(x)|. Only
the latter should be tested against the maxvol threshold τ=1.05; violating
the *continuous* entry threshold does not invalidate the verified discrete
threshold. Certification is applied to all five methods, whether or not
they use a point-exchange stopping rule. Relative bracket tolerance: 1e-4.

**Reproduce.** Run `py load_certificate.py` from this folder after generating
the formal design and operator files. `py test_load_certificate.py`
checks a scalar analytic maximum and independently optimizes finite-grid
local maxima with high-precision evaluation for selected formal operators.
