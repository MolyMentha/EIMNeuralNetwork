function test_plate_hole_experiment_outputs()
paperRoot = fileparts(fileparts(mfilename('fullpath')));
for suffix = ["","_boundary_enriched"]
    folder = fullfile(paperRoot,'results','stabilized_eim_plate_hole_full'+suffix);
    E = readtable(fullfile(folder,'plate_hole_errors.csv'),'TextType','string');
    D = readtable(fullfile(folder,'plate_hole_diagnostics.csv'),'TextType','string');
    assert(height(E)==240 && height(D)==105,'Incomplete paired experiment.');
    assert(numel(unique(E.seed))==5 && max(E.n)==100);
    assert(all(isfinite(E.relL2) & isfinite(E.relH1) & isfinite(E.relStress)));
    a = sortrows(E(E.selector=="Standard EIM",:),{'seed','backbone','n'});
    b = sortrows(E(E.selector=="Post-S-EIM",:),{'seed','backbone','n'});
    names = {'relL2','relH1','relH1Semi','relStress','relEnergy','boundaryTrain','boundaryTest'};
    assert(isequal(a{:,names},b{:,names}),'Fixed-space PDE identity failed.');
    stable = D(D.selector~="Standard EIM",:);
    assert(all(stable.hmaxTrain<=1.05*(1+1e-8)));
    assert(all(stable.lambdaTrain<=1.05*stable.n*(1+1e-8)));
    meta = load(fullfile(folder,'reference_metadata.mat'),'reference');
    assert(meta.reference.dofs==99396 && meta.reference.elements==10928);
    assert(meta.reference.quadraturePoints==76496);
    if suffix==""
        old = readtable(fullfile('D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM', ...
            ['PlateHole_KM_StrictStandardRandomizedEIM_P3AFEM100k_', ...
            'N100_DictN2_Crand1_nu03_p3afem100k_convergence.csv']));
        r = a(a.seed==2028 & a.backbone=="six_modes" & a.n==100,:);
        truth = old(old.greedy_step==100,:);
        assert(abs(r.relL2-truth.relative_L2_displacement)<1e-8);
        assert(abs(r.relStress-truth.relative_L2_stress)<1e-8);
    end
    fprintf('Verified complete results, reference, discrete bounds and PDE identity: %s\n',folder);
end
end
