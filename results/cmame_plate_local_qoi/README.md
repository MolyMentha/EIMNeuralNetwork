# Hole crown versus arc-mean hoop stress under reconstructed traction

**Question.** Is the modest sensitivity of the previously studied arc mean hiding a much greater sensitivity to sensor placement at one physically distinguished location? The geometry, P3 discretization, displacement and traction boundary conditions, five seeds, 513 sensor candidates, training atoms, fixed online operators, 231 unseen test loads and noise fields are unchanged from [the archived experiment](../plate_parametric_traction_study/README.md). We changed the observation, not the sensor placement or governing equation. No new training, coordinate optimization or best-case parameter selection is involved.

**Prespecified observation.** At the crown of the circular hole, the stored boundary vertex is (1.225e−17,0.2), corresponding to θ=π/2 up to representation error. With the exact-circle tangent, σθθ=σxx=(λ+2μ)∂x ux+λ∂y uy in plane strain. P3 displacement is continuous; its stress has distinct element traces. We take the arithmetic mean of the material traces from exactly the two triangles carrying the incident left and right hole-boundary edges. We do not include the other vertex-fan triangles or apply nodal stress smoothing. This is a fixed-point signed stress, not a search for the maximum on the circumference. The two individual traces for the full test loads are provided in references.csv.

**Discrete measurement.** With the same FE load and stiffness operators as the archive, an adjoint for each one-sided trace maps the top-edge traction quadrature values to stress increments. For the averaged observation, let a contain the n responses to the n traction cardinal functions. Then the exact worst-case observable perturbation for |δyi|≤η is ηG with G=∑|ai|. This is not the full-edge Lebesgue norm. Clean RMSE compares the same-mesh full analytic loading with loading reconstructed from n sensors, not with a continuum stress. The archived noisy data use 128 paired uniform fields and η=0, 10⁻⁴, 10⁻³, 10⁻². The seed-level basis and training design hashes are in audit.json.

| Selector | Crown RMSE | Arc mean RMSE | Crown G | Arc mean G |
|---|---:|---:|---:|---:|
| Standard EIM | 3.125e−5 | 1.840e−5 | 0.62608 | 0.34699 |
| Post-S-EIM | 1.593e−5 | 8.102e−6 | 0.61166 | 0.34255 |
| Stage-S-EIM | 1.032e−5 | 5.186e−6 | 0.61232 | 0.34287 |
| Q-DEIM / strong RRQR | 6.569e−6 | 3.806e−6 | 0.61205 | 0.34358 |

Five-seed medians at rank 40, refined mesh. Each seed RMSE is computed over all 231 held-out loads. The two QR rules select the same nodes, hence the identical outputs. Absolute crown gains are approximately 1.8 times the arc-mean gains. Nevertheless, the difference between largest and smallest median worst-case gain, relative to the largest, remains just 2.30% at the crown (arc mean 1.28%). The guarded methods need not dominate: Q-DEIM had the lowest median clean error at both locations; Post had the lowest median deterministic crown gain, but its random-noise 95% gain (0.1440) was slightly higher than Standard's (0.1434).

**Resolution and checks.** Native / locally refined meshes have 99,396 / 231,954 displacement DOFs. Unloaded crown stresses were 3.54648 / 3.45126. RMS intermesh discrepancy of load-induced crown stress increments was 0.004431, or 2.52% of their fine-mesh RMS (0.17600); the analogous arc-mean relative discrepancy was 0.96%. RMS trace jumps for the held-out total stresses were 0.001395 and 0.000330 on the two meshes. These mesh differences are larger than several quoted reconstruction errors. They delimit any inference about continuum point-stress accuracy.

For each mesh, the two constitutive rows were checked with an independent local Cartesian cubic Vandermonde differentiation, and the full RHS was assembled and directly solved for one complete held-out traction and five sets of 20 cardinal perturbation responses plus three reconstructed loads per method (116 direct test RHS per mesh). The maximum absolute discrepancy with the adjoint results, including signed worst noise directions, was 2.50e−14. A separate read-only script reconstructs all 80,850 outputs through full quadrature before observation and compares the arc columns to archived data; its maximum discrepancy was 8.51e−14. This checks the discrete implementation, not convergence to a continuum stress.

**Reproduce.** In this directory run `py -B run.py` followed by `py -B verify.py` (Python, NumPy, SciPy, h5py, Matplotlib; proof-of-origin hashes and environment in audit.json). The original P3 MATLAB archive is read from the path in the archived FE builder. Computation only writes to the new study directory.

- [All rank and method medians](summary.csv), [per-seed paired outcomes](by_operator.csv), [all predictions](case_errors.csv.gz), [both reference traces](references.csv).
- [Observation weights](weights.csv), [noise results](noise.csv), [coverage and intermesh checks](audit.json), [native checks](native.json), [refined checks](refined.json).
