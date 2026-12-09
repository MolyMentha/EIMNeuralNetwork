function f = plate_hole_eval_fields(z, qList, coeff, mat)
% Analytic KM displacement, full displacement gradient, and stress.
% Four real coefficients per holomorphic atom: Re(phi), Im(phi),
% Re(psi), Im(psi). Derivatives are evaluated before FEM comparison.
z = z(:);
c = reshape(coeff, 4, []);
phi = zeros(size(z)); phip = phi; phipp = phi;
psi = phi; psip = phi;
for j = 1:numel(qList)
    [q, dq, ddq] = eval_holomorphic_basis_and_derivatives(z, qList(j));
    a = c(1,j) + 1i*c(2,j); b = c(3,j) + 1i*c(4,j);
    phi = phi + a*q; phip = phip + a*dq; phipp = phipp + a*ddq;
    psi = psi + b*q; psip = psip + b*dq;
end
U = (mat.kappa*phi-z.*conj(phip)-conj(psi))/(2*mat.mu);
Ux = (mat.kappa*phip-conj(phip)-z.*conj(phipp)-conj(psip))/(2*mat.mu);
Uy = 1i*(mat.kappa*phip-conj(phip)+z.*conj(phipp)+conj(psip))/(2*mat.mu);
f = struct('ux',real(U),'uy',imag(U),'g11',real(Ux),'g12',real(Uy), ...
    'g21',imag(Ux),'g22',imag(Uy), ...
    'sxx',real(2*phip-conj(z).*phipp-psip), ...
    'syy',real(2*phip+conj(z).*phipp+psip), ...
    'sxy',imag(conj(z).*phipp+psip));
f.szz = mat.nu*(f.sxx+f.syy);
f.vonMises = sqrt(max(0,0.5*((f.sxx-f.syy).^2+ ...
    (f.syy-f.szz).^2+(f.szz-f.sxx).^2)+3*f.sxy.^2));
end
