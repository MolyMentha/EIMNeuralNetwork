function test_plate_hole_fields(cfg,mat)
% Check the added analytic gradient against independent finite differences
% and the original project's displacement/stress evaluator.
q = make_fixed_holomorphic_basis(cfg);
q(end+1) = makeHolomorphicBasis('pole',0,0.1+0.02i);
c = sin((1:4*numel(q)).')/100;
z = [0.43+0.24i;-0.37+0.41i;0.69-0.17i];
f = plate_hole_eval_fields(z,q,c,mat);
old = eval_km_solution_from_basis(z,q,c,mat);
for name = ["ux","uy","sxx","syy","sxy"]
    assert(max(abs(f.(name)-old.(name))) < 2e-11,'KM field consistency failed.');
end
h = 1e-6;
xp = plate_hole_eval_fields(z+h,q,c,mat); xm = plate_hole_eval_fields(z-h,q,c,mat);
yp = plate_hole_eval_fields(z+1i*h,q,c,mat); ym = plate_hole_eval_fields(z-1i*h,q,c,mat);
fd = [(xp.ux-xm.ux)/(2*h),(yp.ux-ym.ux)/(2*h), ...
      (xp.uy-xm.uy)/(2*h),(yp.uy-ym.uy)/(2*h)];
exact = [f.g11,f.g12,f.g21,f.g22];
assert(max(abs(fd-exact),[],'all') < 2e-7,'Analytic KM gradient check failed.');
fprintf('KM evaluator: original fields and finite-difference gradient checks passed.\n');
end
