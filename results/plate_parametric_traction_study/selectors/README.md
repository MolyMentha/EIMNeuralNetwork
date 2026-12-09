# Five scalar traction selectors

All methods search the same discrete candidate positions. The ordinary residual
snapshot rule chooses the training column with largest residual maximum,
then selects its maximum row. All tests use direct point values; repeated
selection and numerical rank exhaustion are not silently accepted. The portable
representation consists of the original selected training column and row IDs.
For any prescribed positions the corresponding snapshot values are evaluated
from the original analytic traction profile, not interpolated a second time.

* **standard**: freeze the residual-greedy sequence, never replace a node.
* **post**: fix the ordinary snapshot prefix and apply local row-volume
  exchange, initialized at ordinary nodes. Number of swaps is for this n.
* **stage**: exchange after EVERY enrichment (not just requested reporting
  ranks), then compute the next training residual using those updated nodes.
  Swaps are cumulative, and the whole sequence is recorded.
* **qdeim**: CPQR of Uᵀ, U from a thin Householder QR of the ordinary candidate
  basis. CPQR is not applied to raw unorthogonalized snapshots.
* **srrqr**: independently perform strong rank-revealing QR of Uᵀ with
  initial CPQR permutation. The Gu–Eisenstat test for swapping leading
  column i with trailing column j uses the square root of
  |(R11⁻¹R12)ᵢⱼ|² + ||eᵢᵀ R11⁻¹||₂² ||R22 eⱼ||₂². We recompute the QR blocks
  after each accepted swap. In the actual rank-exact n-by-M case R22 has zero
  rows, so the certificate reduces to the local-volume test on the nonpivot
  cardinal entries. **No swap is needed when the Q-DEIM initializer already
  satisfies this test.** Ties with Q-DEIM are legitimate and are not a fifth
  independent node geometry. Post has different initialization. The code is
  not optimized for leading-order operation count.

Relevant primary references: [Drmač & Gugercin, Q-DEIM](https://doi.org/10.1137/15M1019271);
[Gu & Eisenstat, strong RRQR](https://math.berkeley.edu/~mgu/MA273/Strong_RRQR.pdf).

`py test_selectors.py` tests all five selectors and exact replay of greedy
decisions. On separate small fixtures with actual post-CPQR swaps, all QR
volume ratios are independently checked by enumerating direct determinant
ratios, both for rank-exact and nonzero trailing blocks. Five synthetic LHS
preflight input sets of the prescribed shape test the rank limit; these are
**not** FE experiment results. The formal design and its scientific outcomes
are stored by the parent run in ../data. No test or FE quantity selects a
snapshot or node. For certificates on the full real top edge, see
[LOAD_CERTIFICATE.md](LOAD_CERTIFICATE.md).
