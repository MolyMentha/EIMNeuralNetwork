# Plane-strain load-to-output map

This subexperiment modifies the loading of the original square plate with a centered hole, not its material constants or imposed side displacements. E=1, nu=0.3, plane strain, square [-1,1]², hole radius 0.2. On the entire left/right edges u=(-1,0)/(1,0); the hole and bottom remain free. The new *physical* load on the top edge is the vertical traction vector (0,g(x)). This is a finite-element mechanics experiment, not fitting complex scalar KM potentials to displacement data. Both direct and interpolated loads are inserted into the same weak form.

The scalar output is the signed mean physical hoop stress on the upper circular hole arc, theta in [pi/3,2pi/3]:

    J(u) = 1/(theta2-theta1) integral t(theta)' sigma(u)(r cos(theta), r sin(theta)) t(theta) dtheta,
    t(theta)=(-sin(theta),cos(theta)).

The straight-sided triangles form a polygonal hole inscribed in the true circle; at the quadrature points on the true arc the displacement gradients are evaluated in the containing material-side finite element, not taken from extrapolated nodal stresses. There is no radial offset or smoothing. Arc integration splits at the physical hole vertices. Geometry sensitivity and FE error are part of the mesh-level comparison. The computed values are not continuum reference stresses.

The original archived affine P3 adaptive mesh is read from the same original file used by the existing manuscript experiment. A conforming second mesh red-refines the load/output regions, green-refines neighboring triangles, projects new hole vertices to the circle and rebuilds P3 nodes. The stronger second reference is a locally refined mesh, not an exact solution and not recomputed adaptive refinement driven by each individual load. Stiffness assembly uses the polynomial-exact 4×4 tensor Gauss/Duffy rule. The P3 shape functions and plane-strain constants match the original MATLAB formulation; on the native mesh the zero-top-load displacement was cross-checked against the archived MATLAB field.

Let A be the constrained stiffness matrix on free degrees of freedom, j the discrete output vector and T the top-edge quadrature-to-nodal assembly (including quadrature weights). Solve once per mesh for the imposed-displacement background u0 and the adjoint A^T z=j_free. The entries exported as **weights** incorporate both the adjoint map and top-edge quadrature. For each mesh file:

    gvals = g(f['x'])
    incremental_J = f['weights'] @ gvals
    full_J = float(f['baseline']) + incremental_J

The quadrature points in x **are not paid sensors**: after selecting n measurements to build a traction interpolant, one evaluates that interpolant at the assembly points. The oracle full-profile finite-element solution uses g itself at the quadrature points and is not a competing n-measurement method. x12/weights12 provide a lower quadrature order for separate checks. In the jsons, signed_nodal_gain_l1 refers to the uncompressed map measured from freely perturbed quadrature data, not any EIM-selected sensor gain. With interpolation cardinal weights H evaluated on x, the physics-specific sensor gain is ||weights^T H||_1.

Original degree-of-freedom count: 99,396; refined count: 231,954. Five center/width load pairs on **each** mesh were also solved directly with the full mechanical load vector, independently validating the adjoint treatment of loading. From the mesh refinement, the zero-top-load output changes from 2.9489498738 to 2.9544412484, approx. 0.186%. Consequently differences between two load reconstructions on a common mesh should not be presented as resolved continuum errors merely because their FEM output errors are small.

Reproduce in a fresh path with Python (NumPy, SciPy, h5py, Matplotlib):

    py build_response.py --out NEW_DIRECTORY

Use --archive to relocate the original MATLAB HDF5 v7.3 reference. The default absolute source and its SHA-256, script hashes, mesh dimensions, material constants, direct checks and quadrature sensitivity are recorded in build_response.py, summary.json, native.json and refined.json.

Independent checks after producing ../data/: `py check_patch.py` verifies the response to affine displacement fields against the analytic arc-average stress and checks the independent force/moment resultants for a linear top-edge traction. `py check_full_response.py` performs 116 further direct FE solves at the prescribed seed 1, rank 20, held-out case 49 on the refined mesh: one full-traction reference, 20 independent unit sensor perturbations per method for **each of the five methods**, and full nonhomogeneous solves for the clean reading and both extremizing perturbations. This check rebuilds the mechanical system and does not use the saved adjoint to choose the worst noise sign. Numerical results and limits are in patch_checks.json and full_response_checks.json. Across all 231 full load profiles the intermesh RMS difference in incremental output is 0.00075109, or 0.9633% of the refined loads' RMS increment.
