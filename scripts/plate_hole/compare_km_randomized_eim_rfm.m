function compare_km_randomized_eim_rfm(outputRoot,mode)
% Same pre-drawn candidate pools and KM solves; only the pole selector differs.
if nargin < 2, mode = "full"; end
if nargin < 1 || isempty(outputRoot)
    outputRoot = fullfile(fileparts(fileparts(fileparts(mfilename('fullpath')))), ...
        'results','plate_km_randomized_eim_vs_rfm');
end
assert(any(mode == ["full","smoke"]));
seeds = 2028:2037;
nList = [0 5 10 20 40 60 80 100];
if mode == "smoke", seeds = 2028; nList = [0 5]; end
source = 'D:\Matlab Files\EINN\PlateHole_KM_RandomizedEIM';
addpath(source,fullfile(fileparts(source),'PlateHole_RandomizedEIM'));
stem = 'PlateHole_KM_StrictStandardRandomizedEIM_P3AFEM100k_N100_DictN2_Crand1_nu03_';
refFile = fullfile(source,[stem,'p3afem100k_results.mat']);
baseFile = fullfile(source,[stem,'randeim_results.mat']);
data = load(refFile,'cfg','p3Ref');
old = load(baseFile,'mat','eimZ');
cfg = data.cfg; ref = data.p3Ref; mat = old.mat;
cfg.maxGreedySteps = max(nList); cfg.poleBatchSize = 1024;
assert(cfg.E == 1 && cfg.nu == .3 && cfg.delta == 1 && cfg.r == .2 && cfg.L == 1);
assert(ref.degree == 3 && 2*size(ref.p3Node,1) == 99396 && ...
    numel(ref.geom.quadWeights) == 76496 && size(ref.geom.elem,1)==10928);
assert(cfg.tikhonov == 1e-12);
fit = make_boundary_points_plate_hole(cfg);
valCfg = cfg;
valCfg.nBoundarySide = 4*cfg.nBoundarySide;
valCfg.nBoundaryHole = 4*cfg.nBoundaryHole;
held = make_boundary_points_plate_hole(valCfg);
gridCfg = cfg;
gridCfg.nBoundarySide = 2*cfg.nBoundarySide;
gridCfg.nBoundaryHole = 2*cfg.nBoundaryHole;
grid = make_boundary_points_plate_hole(gridCfg);
corners = cfg.L*[1+1i;1-1i;-1+1i;-1-1i];
solveCfg = cfg;
solveCfg.fixedPolyPowers = 0:71;
solveCfg.fixedLaurentPowers = 1:6;
solveCfg.fixedPolyScale = sqrt(2)*cfg.L;
qFixed = make_fixed_holomorphic_basis(solveCfg);
assert(numel(qFixed)==78 && cfg.numEimSamples==700);
test_plate_hole_fields(solveCfg,mat);
rankTol = cfg.eimResidualTol;
steps = (1:max(nList)).^2;
edges = [0,cumsum(steps)];
if ~isfolder(outputRoot), mkdir(outputRoot); end
assert(~isfile(fullfile(outputRoot,'raw.csv')),'Output already contains a full run.');
save(fullfile(outputRoot,'protocol.mat'),'cfg','solveCfg','refFile','baseFile','seeds', ...
    'nList','edges','fit','held','grid','mat','mode','qFixed','rankTol','-v7');
fprintf('P3 AFEM 99396 DOFs, 76496 quadrature points; %d coefficients at n=0.\n',4*numel(qFixed));
fprintf('Each seed: %d pre-drawn shared pole candidates, %d ranked checkpoints.\n',edges(end),numel(nList));
allRows = table();
for seed = seeds
    file = fullfile(outputRoot,sprintf('seed_%d.mat',seed));
    assert(~isfile(file),'Seed archive exists. Use a fresh output directory.');
    rng(seed,'twister');
    seedCfg = cfg; seedCfg.seed = seed;
    % Preserve the RNG order of the published boundary-enriched experiment.
    make_plate_hole_geometry(seedCfg);
    z0 = sample_interior(seedCfg);
    if seed == 2028
        assert(max(abs(z0-old.eimZ)) < 1e-14,'Original candidate-site reproduction failed.');
    end
    z = unique([z0;grid.zD;grid.zN;corners],'stable');
    assert(numel(z)==2464);
    % Freeze the whole finite pool before either selector runs. Contiguous
    % pre-drawn disjoint batches of size k^2 reproduce randomized EIM.
    shared = complex(zeros(edges(end),1));
    randIds = zeros(numel(steps),1);
    rfm = RandStream('mt19937ar','Seed',seed+10000);
    for k = 1:numel(steps)
        ids = (edges(k)+1):edges(k+1);
        shared(ids) = sample_holomorphic_candidate_poles(steps(k),seedCfg);
        randIds(k) = edges(k)+randi(rfm,steps(k),1,1);
    end
    assert(all(abs(shared)<cfg.r | abs(real(shared))>cfg.L | abs(imag(shared))>cfg.L));
    assert(numel(unique(shared))==numel(shared),'Unexpected repeated candidate pole.');
    [eimIds,pivotIds,scores] = standard_select(shared,edges,z,cfg.poleBatchSize,rankTol);
    assert(all(eimIds > edges(1:end-1).' & eimIds <= edges(2:end).'));
    assert(all(randIds > edges(1:end-1).' & randIds <= edges(2:end).'));
    assert(eimIds(1)==randIds(1));
    oldFile = fullfile(fileparts(outputRoot),'stabilized_eim_plate_hole_full_boundary_enriched', ...
        sprintf('seed_%d.mat',seed));
    replayed = false;
    if exist(oldFile,'file')
        prev = load(oldFile,'pair');
        assert(isequal(shared(eimIds),prev.pair.standard.poles(1:numel(steps))), ...
            'Greedy poles differ from archived Standard EIM.');
        replayed = true;
    end
    fprintf('Seed %d: selected all poles; original standard prefix reproduced: %d.\n',seed,replayed);
    rows = table(); coeffs = cell(numel(nList),2);
    methods = ["Randomized EIM","RFM"];
    both = [eimIds,randIds];
    for im = 1:2
        q = arrayfun(@(p)makeHolomorphicBasis('pole',0,p),shared(both(:,im)));
        q = [qFixed(:);q(:)];
        A = assemble_km_boundary_matrix(fit,q,solveCfg,mat);
        Av = assemble_km_boundary_matrix(held,q,valCfg,mat);
        for j = 1:numel(nList)
            n = nList(j); nScalar = numel(qFixed)+n; cols = 1:4*nScalar;
            [c,info] = solve_km_boundary_lsq(A(:,cols),fit.b,fit.Wsqrt,solveCfg);
            coeffs{j,im} = c;
            m = plate_hole_measure(q(1:nScalar),c,ref,mat);
            errVal = norm(held.Wsqrt.*(Av(:,cols)*c-held.b))/norm(held.Wsqrt.*held.b);
            [hoopL2,hoopMax] = hoop_error(q(1:nScalar),c,ref,solveCfg,mat);
            stats = [m.relL2Displacement m.relH1 m.relH1Semi m.relL2Stress m.relEnergy ...
                m.relVonMises hoopL2 hoopMax info.relativeResidual errVal];
            assert(all(isfinite(stats)) && all(stats>=0) && all(isfinite(c)));
            row = table(seed,methods(im),n,nScalar,numel(cols),m.relL2Displacement, ...
                m.relH1,m.relH1Semi,m.relL2Stress,m.relEnergy,m.relVonMises, ...
                hoopL2,hoopMax,info.relativeResidual,errVal,info.rank,info.rcond, ...
                'VariableNames',{'seed','method','n','scalarModes','realCoefficients','relL2', ...
                'relH1','relH1Semi','relStress','relEnergy','relVonMises','relHoopL2','relHoopMax', ...
                'boundaryTrain','boundaryTest','weightedRank','normalMatrixRcond'});
            rows = [rows;row]; %#ok<AGROW>
            fprintf('%d %-14s n=%3d : L2=%9.3e H1=%9.3e stress=%9.3e hoop=%9.3e\n', ...
                seed,methods(im),n,m.relL2Displacement,m.relH1,m.relL2Stress,hoopL2);
        end
    end
    assert(isequal(coeffs{1,1},coeffs{1,2}),'Readout mismatch in common no-pole baseline.');
    save(file,'rows','shared','edges','z','eimIds','randIds','pivotIds','scores', ...
        'replayed','coeffs','seed','-v7');
    allRows = [allRows;rows]; %#ok<AGROW>
end
assert(height(allRows)==numel(seeds)*numel(nList)*2);
writetable(allRows,fullfile(outputRoot,'raw.csv'));
fprintf('Complete: %d rows written to %s\n',height(allRows),outputRoot);
end

function [selected,piv,scores] = standard_select(pool,edges,z,blockSize,tol)
n = numel(edges)-1;
Q = complex(zeros(numel(z),n)); selected=zeros(n,1); piv=selected; scores=selected;
for k=1:n
    prev=1:k-1; nodes=piv(prev);
    best=-Inf;
    for first=edges(k)+1:blockSize:edges(k+1)
        ids=first:min(first+blockSize-1,edges(k+1));
        r=1./(z-pool(ids).');
        if k>1
            r=r-Q(:,prev)*(Q(nodes,prev)\r(nodes,:));
        end
        [v,j]=max(max(abs(r),[],1));
        if v>best
            best=v; selected(k)=ids(j); bestResidual=r(:,j);
        end
    end
    assert(isfinite(best) && best>tol);
    [~,piv(k)]=max(abs(bestResidual));
    Q(:,k)=bestResidual/bestResidual(piv(k));
    assert(~ismember(piv(k),nodes));
    scores(k)=best;
end
end

function z = sample_interior(cfg)
z=complex(zeros(cfg.numEimSamples,1)); n=0;
while n<numel(z)
    x=-cfg.L+2*cfg.L*rand; y=-cfg.L+2*cfg.L*rand;
    if hypot(x,y)>cfg.r+cfg.safeDist && max(abs([x,y]))<cfg.L-cfg.safeDist
        n=n+1; z(n)=x+1i*y;
    end
end
end

function [el2,emax] = hoop_error(q,c,ref,cfg,mat)
th = ref.geom.boundary.holeTheta;
nearHole = (cfg.r+cfg.hoopOffset)*exp(1i*th);
f = plate_hole_eval_fields(nearHole,q,c,mat);
r = ref.hole;
num=f.sxx.*sin(th).^2+f.syy.*cos(th).^2-2*f.sxy.*sin(th).*cos(th);
target=r.sxx.*sin(th).^2+r.syy.*cos(th).^2-2*r.sxy.*sin(th).*cos(th);
el2=norm(num-target)/norm(target);
emax=max(abs(num-target))/max(abs(target));
end
