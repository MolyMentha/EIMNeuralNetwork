function run_stabilized_eim_plate_hole(mode,overrides)
%RUN_STABILIZED_EIM_PLATE_HOLE KM-EIM boundary LSQ vs existing P3-AFEM.
% run_stabilized_eim_plate_hole('smoke')
% run_stabilized_eim_plate_hole('full')
% Outputs are isolated in this paper's results directory. The reference is
% loaded from the user's original project and is never used for selection.
if nargin < 1, mode = 'full'; end
if nargin < 2, overrides = struct(); end
mode = string(mode);
scriptsDir = fileparts(mfilename('fullpath')); paperRoot = fileparts(scriptsDir);
sourceRoot = 'D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM';
addpath(scriptsDir,fullfile(scriptsDir,'plate_hole'),sourceRoot, ...
    fullfile(fileparts(sourceRoot),'PlateHole_RandomizedEIM'));
refFile = fullfile(sourceRoot,['PlateHole_KM_StrictStandardRandomizedEIM_', ...
    'P3AFEM100k_N100_DictN2_Crand1_nu03_p3afem100k_results.mat']);
R = load(refFile,'cfg','p3Ref','p3History','p3Self');
baseFile = fullfile(sourceRoot,['PlateHole_KM_StrictStandardRandomizedEIM_', ...
    'P3AFEM100k_N100_DictN2_Crand1_nu03_randeim_results.mat']);
B = load(baseFile,'mat','eimZ','interpIds','eimBasisVal','eimTransform','qRawEimSelected');
cfg = R.cfg; mat = B.mat;
seeds = 2028:2032; nList = [0 5 10 20 40 60 80 100]; tau = 1.05;
pointMode = "original";
if mode == "smoke", seeds = 2028; nList = [0 5 10]; end
if isfield(overrides,'seeds'), seeds = overrides.seeds; end
if isfield(overrides,'nList'), nList = overrides.nList; end
if isfield(overrides,'pointMode'), pointMode = string(overrides.pointMode); end
cfg.maxGreedySteps = max(nList); cfg.poleBatchSize = 1024;
outputRoot = fullfile(paperRoot,'results',['stabilized_eim_plate_hole_',char(mode)]);
if pointMode ~= "original", outputRoot = [outputRoot,'_',char(pointMode)]; end
if isfield(overrides,'outputRoot'), outputRoot = overrides.outputRoot; end
if ~exist(outputRoot,'dir'), mkdir(outputRoot); end
assert(R.p3Ref.degree == 3);
assert(cfg.E == 1 && cfg.nu == 0.3 && cfg.L == 1 && cfg.r == 0.2 && cfg.delta == 1);
test_plate_hole_fields(cfg,mat);
fprintf('Plate with a hole: P3-AFEM reference, %d DOFs, %d triangles, %d quadrature points.\n', ...
    2*size(R.p3Ref.p3Node,1),size(R.p3Ref.geom.elem,1),numel(R.p3Ref.geom.quadWeights));
fprintf('n=%s, seeds=%s, tau=%g\n',mat2str(nList),mat2str(seeds),tau);
boundary = make_boundary_points_plate_hole(cfg);
cfgVal = cfg; cfgVal.nBoundarySide = 4*cfg.nBoundarySide; cfgVal.nBoundaryHole = 4*cfg.nBoundaryHole;
boundaryVal = make_boundary_points_plate_hole(cfgVal);
testZ = independent_grid(cfg.L,cfg.r,121);
reference = struct('file',refFile,'history',R.p3History,'self',R.p3Self, ...
    'dofs',2*size(R.p3Ref.p3Node,1),'elements',size(R.p3Ref.geom.elem,1), ...
    'quadraturePoints',numel(R.p3Ref.geom.quadWeights),'material',mat);
save(fullfile(outputRoot,'reference_metadata.mat'),'reference','cfg','seeds','nList','tau','pointMode');
writetable(R.p3History,fullfile(outputRoot,'reference_afem_history.csv'));
writetable(R.p3Self,fullfile(outputRoot,'reference_recorded_self_difference.csv'));
for seed = seeds
    checkpoint = fullfile(outputRoot,sprintf('seed_%d.mat',seed));
    if exist(checkpoint,'file')
        saved = load(checkpoint,'cfg','errors');
        assert(saved.cfg.maxGreedySteps == cfg.maxGreedySteps && ...
            isequal(sort(unique(saved.errors.n)).',sort(nList)), ...
            'Cached experiment has different ranks. Use a new outputRoot.');
        fprintf('Reusing completed seed %d.\n',seed); continue;
    end
    fprintf('\n=== Paired Plate with a hole, seed %d ===\n',seed);
    cfg.seed = seed; rng(seed,'twister');
    % The original geometry constructor draws a preliminary sample set.
    % Repeat this step to recover the exact original RNG state at seed 2028.
    make_plate_hole_geometry(cfg);
    z = sample_interior(cfg);
    if seed == 2028
        assert(max(abs(z-B.eimZ)) < 1e-14,'Original training-point reproduction failed.');
    end
    if pointMode == "boundary_enriched"
        cfgGrid = cfg; cfgGrid.nBoundarySide = 2*cfg.nBoundarySide;
        cfgGrid.nBoundaryHole = 2*cfg.nBoundaryHole;
        bGrid = make_boundary_points_plate_hole(cfgGrid);
        corners = cfg.L*[1+1i;1-1i;-1+1i;-1-1i];
        z = unique([z;bGrid.zD;bGrid.zN;corners],'stable');
        fprintf('Boundary-enriched candidate interpolation set: %d points.\n',numel(z));
    elseif pointMode ~= "original"
        error('Unknown interpolation point mode: %s.',pointMode);
    end
    pair = plate_hole_select_pair(z,cfg,tau);
    if seed == 2028 && pointMode == "original"
        oldPoles = reshape([B.qRawEimSelected(1:cfg.maxGreedySteps).pole],[],1);
        fprintf('Original standard-EIM poles reproduced: %d/%d.\n', ...
            nnz(abs(pair.standard.poles-oldPoles)<1e-12),cfg.maxGreedySteps);
    end
    testZseed = testZ(~ismember(testZ,z));
    diagnostics = interpolation_diagnostics(pair,testZseed,nList,seed,tau);
    errors = table(); solutions = struct([]);
    for backbone = ["six_modes","P71_L6"]
        cfgSolve = cfg;
        if backbone == "P71_L6"
            cfgSolve.fixedPolyPowers = 0:71; cfgSolve.fixedLaurentPowers = 1:6;
            cfgSolve.fixedPolyScale = sqrt(2)*cfg.L;
        end
        qFixed = make_fixed_holomorphic_basis(cfgSolve);
        for selector = ["Standard EIM","Stage-S-EIM"]
            if selector == "Standard EIM", state = pair.standard; else, state = pair.stage; end
            qPoles = arrayfun(@(p) makeHolomorphicBasis('pole',0,p),state.poles);
            qFull = [qFixed(:);qPoles(:)];
            A = assemble_km_boundary_matrix(boundary,qFull,cfgSolve,mat);
            Av = assemble_km_boundary_matrix(boundaryVal,qFull,cfgVal,mat);
            for n = nList
                nScalar = numel(qFixed)+n; cols = 1:4*nScalar;
                [c,info] = solve_km_boundary_lsq(A(:,cols),boundary.b,boundary.Wsqrt,cfgSolve);
                e = plate_hole_measure(qFull(1:nScalar),c,R.p3Ref,mat);
                val = norm(boundaryVal.Wsqrt.*(Av(:,cols)*c-boundaryVal.b))/norm(boundaryVal.Wsqrt.*boundaryVal.b);
                [hoopL2,hoopMax] = hoop_error(qFull(1:nScalar),c,R.p3Ref,cfgSolve,mat);
                row = table(seed,selector,backbone,n,nScalar,4*nScalar, ...
                    e.relL2Displacement,e.relH1,e.relH1Semi,e.relL2Stress,e.relEnergy, ...
                    e.relVonMises,hoopL2,hoopMax,info.relativeResidual,val, ...
                    'VariableNames',{'seed','selector','backbone','n','scalarModes','realCoefficients', ...
                    'relL2','relH1','relH1Semi','relStress','relEnergy','relVonMises', ...
                    'relHoopL2','relHoopMax','boundaryTrain','boundaryTest'});
                errors = [errors;row]; %#ok<AGROW>
                if selector == "Standard EIM"
                    row.selector(:) = "Post-S-EIM"; errors = [errors;row]; %#ok<AGROW>
                end
                fprintf('  %s %s n=%3d: L2 %.4e, H1 %.4e, stress %.4e, energy %.4e, held-out boundary %.4e\n', ...
                    selector,backbone,n,e.relL2Displacement,e.relH1,e.relL2Stress,e.relEnergy,val);
                if n == max(nList)
                    item = struct('selector',selector,'backbone',backbone,'n',n,'q',qFull(1:nScalar),'coeff',c);
                    solutions = [solutions;item]; %#ok<AGROW>
                end
            end
        end
    end
    writetable(errors,fullfile(outputRoot,sprintf('seed_%d_errors.csv',seed)));
    writetable(diagnostics,fullfile(outputRoot,sprintf('seed_%d_diagnostics.csv',seed)));
    save(checkpoint,'pair','solutions','errors','diagnostics','cfg','reference','pointMode','-v7.3');
end
refresh_plate_hole_validation(outputRoot);
errors = concatenate(outputRoot,'seed_*_errors.csv');
diagnostics = concatenate(outputRoot,'seed_*_diagnostics.csv');
errors = errors(ismember(errors.seed,seeds),:);
diagnostics = diagnostics(ismember(diagnostics.seed,seeds),:);
writetable(errors,fullfile(outputRoot,'plate_hole_errors.csv'));
writetable(diagnostics,fullfile(outputRoot,'plate_hole_diagnostics.csv'));
plot_stabilized_eim_plate_hole(outputRoot,R.p3Ref,mat,cfg,nList,seeds);
fprintf('\nCompleted Plate with a hole experiment: %s\n',outputRoot);
end

function z = independent_grid(L,r,N)
t = linspace(-L+1e-5,L-1e-5,N); [x,y] = ndgrid(t,t);
keep = hypot(x,y)>r+1e-5; z = x(keep)+1i*y(keep);
end

function z = sample_interior(cfg)
z = complex(zeros(cfg.numEimSamples,1)); n = 0;
while n < numel(z)
    x = -cfg.L+2*cfg.L*rand; y = -cfg.L+2*cfg.L*rand;
    if hypot(x,y)>cfg.r+cfg.safeDist && max(abs([x,y]))<cfg.L-cfg.safeDist
        n = n+1; z(n) = x+1i*y;
    end
end
end

function D = interpolation_diagnostics(pair,zTest,nList,seed,tau)
D = table();
for n = nList(nList>0)
    for selector = ["Standard EIM","Post-S-EIM","Stage-S-EIM"]
        if selector == "Stage-S-EIM", s = pair.stage; else, s = pair.standard; end
        Q = s.Q(:,1:n); rows = s.pivotHistory{n}; exchanges = 0;
        if selector == "Post-S-EIM"
            stable = stabilize_eim_points(Q,rows,tau); rows = stable.rows; exchanges = stable.numExchanges;
        elseif selector == "Stage-S-EIM"
            exchanges = sum(s.exchanges(1:n));
        end
        Qtest = (1./(zTest-s.poles(1:n).'))*s.transform(1:n,1:n);
        B = Q(rows,:); H = Q/B; Htest = Qtest/B;
        hmax = max(abs(H),[],'all'); lambda = max(sum(abs(H),2));
        if selector ~= "Standard EIM"
            assert(hmax <= tau*(1+1e-8) && lambda <= tau*n*(1+1e-8),'Discrete stabilization bound failed.');
        end
        row = table(seed,selector,n,hmax,max(abs(Htest),[],'all'),lambda, ...
            max(sum(abs(Htest),2)),cond(B),exchanges, ...
            'VariableNames',{'seed','selector','n','hmaxTrain','hmaxTest','lambdaTrain','lambdaTest','condNormalizedB','exchanges'});
        D = [D;row]; %#ok<AGROW>
    end
end
end

function [a,b] = hoop_error(q,c,ref,cfg,mat)
th = ref.geom.boundary.holeTheta; z = (cfg.r+cfg.hoopOffset)*exp(1i*th);
f = plate_hole_eval_fields(z,q,c,mat);
r = ref.hole;
num = f.sxx.*sin(th).^2+f.syy.*cos(th).^2-2*f.sxy.*sin(th).*cos(th);
truth = r.sxx.*sin(th).^2+r.syy.*cos(th).^2-2*r.sxy.*sin(th).*cos(th);
a = norm(num-truth)/norm(truth); b = max(abs(num-truth))/max(abs(truth));
end

function T = concatenate(folder,pattern)
T = table(); files = dir(fullfile(folder,pattern));
for f = files.'
    T = [T;readtable(fullfile(f.folder,f.name),'TextType','string')]; %#ok<AGROW>
end
end
