function e = plate_hole_measure(q,c,ref,mat)
% Full-domain integration on the reference AFEM's seven-point quadrature.
z = ref.geom.quadPts(:,1)+1i*ref.geom.quadPts(:,2);
f = plate_hole_eval_fields(z,q,c,mat);
e = compute_km_errors_against_fem(ref.geom,ref,f,mat);
w = ref.geom.quadWeights;
du2 = (f.ux-ref.ux).^2+(f.uy-ref.uy).^2;
u2 = ref.ux.^2+ref.uy.^2;
dg2 = (f.g11-ref.g11).^2+(f.g12-ref.g12).^2+ ...
    (f.g21-ref.g21).^2+(f.g22-ref.g22).^2;
g2 = ref.g11.^2+ref.g12.^2+ref.g21.^2+ref.g22.^2;
e.relH1Semi = sqrt(sum(w.*dg2)/sum(w.*g2));
e.relH1 = sqrt(sum(w.*(du2+dg2))/sum(w.*(u2+g2)));
rzz = mat.nu*(ref.sxx+ref.syy);
rvm = sqrt(max(0,0.5*((ref.sxx-ref.syy).^2+ ...
    (ref.syy-rzz).^2+(rzz-ref.sxx).^2)+3*ref.sxy.^2));
e.relVonMises = sqrt(sum(w.*(f.vonMises-rvm).^2)/sum(w.*rvm.^2));
end
