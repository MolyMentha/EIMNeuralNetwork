function refresh_plate_hole_validation(outputRoot)
% Re-evaluate the coefficient readout on a 4x midpoint boundary grid.
% This grid is disjoint from both the original 1x fitting grid and the 2x
% boundary-enriched selection grid. It changes no selected atoms or solution.
scriptsDir = fileparts(fileparts(mfilename('fullpath')));
sourceRoot = 'D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM';
addpath(sourceRoot,scriptsDir);
rankWarning = warning('query','MATLAB:rankDeficientMatrix');
restoreWarnings = onCleanup(@() warning(rankWarning.state,rankWarning.identifier)); %#ok<NASGU>
warning('off','MATLAB:rankDeficientMatrix');
files = dir(fullfile(outputRoot,'seed_*.mat')); combined = table();
for file = files.'
    checkpoint = fullfile(file.folder,file.name);
    S = load(checkpoint,'pair','cfg','errors','solutions','reference');
    cfg = S.cfg; mat = S.reference.material;
    cfgTest = cfg; cfgTest.nBoundarySide = 4*cfg.nBoundarySide;
    cfgTest.nBoundaryHole = 4*cfg.nBoundaryHole;
    fit = make_boundary_points_plate_hole(cfg); val = make_boundary_points_plate_hole(cfgTest);
    assert(isempty(intersect([fit.zD;fit.zN],[val.zD;val.zN])),'Validation grid overlaps fitting grid.');
    cfg2 = cfg; cfg2.nBoundarySide = 2*cfg.nBoundarySide; cfg2.nBoundaryHole = 2*cfg.nBoundaryHole;
    train2 = make_boundary_points_plate_hole(cfg2);
    assert(isempty(intersect([train2.zD;train2.zN],[val.zD;val.zN])),'Validation grid overlaps enriched grid.');
    errors = S.errors;
    for backbone = ["six_modes","P71_L6"]
        cfgSolve = cfg;
        if backbone == "P71_L6"
            cfgSolve.fixedPolyPowers = 0:71; cfgSolve.fixedLaurentPowers = 1:6;
            cfgSolve.fixedPolyScale = sqrt(2)*cfg.L;
        end
        qFixed = make_fixed_holomorphic_basis(cfgSolve);
        for selector = ["Standard EIM","Stage-S-EIM"]
            if selector == "Standard EIM", state = S.pair.standard; else, state = S.pair.stage; end
            qPoles = arrayfun(@(p) makeHolomorphicBasis('pole',0,p),state.poles);
            qFull = [qFixed(:);qPoles(:)];
            A = assemble_km_boundary_matrix(fit,qFull,cfgSolve,mat);
            Av = assemble_km_boundary_matrix(val,qFull,cfgTest,mat);
            rows = find(errors.backbone==backbone & errors.selector==selector);
            for id = rows.'
                n = errors.n(id); cols = 1:4*(numel(qFixed)+n);
                c = solve_km_boundary_lsq(A(:,cols),fit.b,fit.Wsqrt,cfgSolve);
                value = norm(val.Wsqrt.*(Av(:,cols)*c-val.b))/norm(val.Wsqrt.*val.b);
                errors.boundaryTest(id) = value;
                if selector == "Standard EIM"
                    post = errors.backbone==backbone & errors.selector=="Post-S-EIM" & errors.n==n;
                    errors.boundaryTest(post) = value;
                end
            end
        end
    end
    save(checkpoint,'errors','cfgTest','-append');
    writetable(errors,fullfile(outputRoot,sprintf('seed_%d_errors.csv',errors.seed(1))));
    combined = [combined;errors]; %#ok<AGROW>
    fprintf('Disjoint 4x boundary validation refreshed for seed %d.\n',errors.seed(1));
end
writetable(combined,fullfile(outputRoot,'plate_hole_errors.csv'));
end
