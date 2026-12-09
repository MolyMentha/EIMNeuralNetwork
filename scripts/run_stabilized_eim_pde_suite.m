function run_stabilized_eim_pde_suite(mode)
%RUN_STABILIZED_EIM_PDE_SUITE Full paired PDE comparison for stabilized EIM.
%
%   run_stabilized_eim_pde_suite('smoke')
%   run_stabilized_eim_pde_suite('full')

if nargin < 1
    mode = 'full';
end
mode = lower(string(mode));
thisDir = fileparts(mfilename('fullpath'));
paperRoot = fileparts(thisDir);
frameworkRoot = 'D:\Matlab Files\EINN\RandomizedPDEEIMFramework';
addpath(thisDir);
addpath(frameworkRoot);
setup_randomized_pde_paths();

if mode == "smoke"
    seeds = 1;
    nList = [5 10];
    outputRoot = fullfile(paperRoot, 'results', 'stabilized_eim_pde_smoke');
else
    seeds = 1:10;
    nList = [5 10 20 30 40 50];
    outputRoot = fullfile(paperRoot, 'results', 'stabilized_eim_full', 'pde');
end
tau = 1.05;
rawDir = fullfile(outputRoot, 'raw');
if ~exist(rawDir, 'dir'), mkdir(rawDir); end

problems = ["smooth_cubic_poisson", "lshape_poisson", ...
    "nonlinear_diffusion"];
for problemName = problems
    for seed = seeds
        diagnosticsFile = fullfile(rawDir, sprintf( ...
            '%s_seed%02d_diagnostics.csv', problemName, seed));
        errorsFile = fullfile(rawDir, sprintf( ...
            '%s_seed%02d_errors.csv', problemName, seed));
        if exist(diagnosticsFile, 'file') && exist(errorsFile, 'file')
            fprintf('Skipping completed %s seed %d.\n', problemName, seed);
            continue;
        end
        fprintf('\n=== %s, seed %d, mode %s ===\n', problemName, seed, mode);
        [diagnostics, errors] = run_one_problem( ...
            problemName, seed, nList, tau, mode);
        writetable(diagnostics, diagnosticsFile);
        writetable(errors, errorsFile);
        fprintf('Saved %s seed %d checkpoints.\n', problemName, seed);
    end
end

diagnostics = concatenate_csv(rawDir, '*_diagnostics.csv');
errors = concatenate_csv(rawDir, '*_errors.csv');
writetable(diagnostics, fullfile(outputRoot, 'pde_diagnostics.csv'));
writetable(errors, fullfile(outputRoot, 'pde_errors.csv'));
save(fullfile(outputRoot, 'pde_suite.mat'), 'diagnostics', 'errors', ...
    'tau', 'nList', 'seeds', 'mode', '-v7.3');
fprintf('\nSaved aggregate PDE suite to %s\n', outputRoot);
end

function [diagnostics, errors] = run_one_problem( ...
    problemName, seed, requestedN, tau, mode)

[problem, nList, evalForEim, testPoints] = make_problem( ...
    problemName, seed, requestedN, mode);
cfg = problem.cfg;

fprintf('Selecting ordinary randomized EIM.\n');
eimStandard = stabilized_randomized_eim_select( ...
    problem.eimPoints, cfg, problem.sampleCandidates, evalForEim, []);
fprintf('Selecting stagewise stabilized EIM (tau=%.3g).\n', tau);
eimStage = stabilized_randomized_eim_select( ...
    problem.eimPoints, cfg, problem.sampleCandidates, evalForEim, tau);

maxAvailable = min(eimStandard.maxRank, eimStage.maxRank);
nList = nList(nList <= maxAvailable);
problem.cfg.nList = nList;
problem.cfg.ranks = nList;
diagnostics = build_diagnostics(problemName, problem, testPoints, ...
    eimStandard, eimStage, nList, seed, tau);

switch problemName
    case "smooth_cubic_poisson"
        standardErrors = solve_smooth(problem, eimStandard, nList, ...
            seed, "Standard EIM", "standard");
        stageErrors = solve_smooth(problem, eimStage, nList, ...
            seed, "Stage-S-EIM", "stagewise");
    case "lshape_poisson"
        standardErrors = solve_lshape(problem, eimStandard, nList, ...
            seed, "Standard EIM", "standard");
        stageErrors = solve_lshape(problem, eimStage, nList, ...
            seed, "Stage-S-EIM", "stagewise");
    case "nonlinear_diffusion"
        standardErrors = solve_nonlinear(problem, eimStandard, nList, ...
            seed, "Standard EIM", "standard");
        stageErrors = solve_nonlinear(problem, eimStage, nList, ...
            seed, "Stage-S-EIM", "stagewise");
    otherwise
        error('Unknown problem %s.', problemName);
end

% The PDE coefficient readouts do not use interpolation points.  Therefore
% point-only stabilization has exactly the same PDE coefficients and errors.
postErrors = standardErrors;
postErrors.selector(:) = "Post-S-EIM";
postErrors.spaceMode(:) = "fixed-space";
errors = [standardErrors; postErrors; stageErrors];
end

function [problem, nList, evalForEim, testPoints] = make_problem( ...
    problemName, seed, requestedN, mode)

nMax = max(requestedN);
switch problemName
    case "smooth_cubic_poisson"
        overrides = struct('nMax', nMax, 'nList', requestedN, ...
            'seed', seed, 'logEvery', 10);
        if mode == "smoke"
            overrides.maxEimSample = 1000;
        end
        paths = setup_randomized_pde_paths();
        problem = setup_smooth_cubic_problem(paths, overrides);
        evalForEim = @(X, Mu, ~) problem.dictionary( ...
            X, Mu, ones(size(Mu, 1), 1));
        [F, ~, ~, ~] = smooth_boundary_factor( ...
            problem.data.p2Node, problem.cfg.a, problem.cfg.R);
        testPoints = problem.data.p2Node(abs(F) > 1e-5, :);
        testPoints = independent_rows(testPoints, problem.eimPoints);
        testPoints = deterministic_subsample(testPoints, 30000, seed + 9000);
    case "lshape_poisson"
        overrides = struct('nMax', nMax, 'nList', requestedN, ...
            'seed', seed, 'logEvery', 10, ...
            'poisson1UseSingularEnrichment', false, ...
            'coefficientSolver', 'galerkin');
        if mode == "smoke"
            overrides.estimatorGridN = 35;
            overrides.afemReferenceOrder = 'P1';
        else
            overrides.estimatorGridN = 100;
            overrides.afemReferenceOrder = 'P2';
        end
        paths = setup_randomized_pde_paths();
        problem = setup_lshape_problem(paths, overrides);
        evalForEim = problem.dictionaryValues;
        testGridN = 71;
        if mode == "full", testGridN = 201; end
        testPoints = make_lshape_interior_grid(testGridN);
        testPoints = independent_rows(testPoints, problem.eimPoints);
    case "nonlinear_diffusion"
        overrides = struct('nMax', nMax, 'ranks', requestedN, ...
            'seed', seed, 'logEvery', 10);
        if mode == "smoke"
            overrides.eimGridN = 25;
            overrides.solveGridN = 25;
            overrides.evalGridN = 31;
            overrides.alphas = 1;
            overrides.maxIter = 15;
        else
            overrides.alphas = [1 10 50];
        end
        paths = setup_randomized_pde_paths();
        problem = setup_nonlinear_diffusion_problem(paths, overrides);
        evalForEim = problem.dictionaryValues;
        testPoints = independent_rows(problem.evalPoints, problem.eimPoints);
    otherwise
        error('Unknown problem %s.', problemName);
end
nList = requestedN(requestedN <= problem.cfg.nMax);
end

function X = independent_rows(X, train)
[~, ids] = setdiff(X, train, 'rows', 'stable');
X = X(ids, :);
if isempty(X)
    error('Independent test point set is empty.');
end
end

function X = deterministic_subsample(X, maxRows, seed)
if size(X, 1) <= maxRows, return; end
rng(seed, 'twister');
ids = randperm(size(X, 1), maxRows);
X = X(ids, :);
end

function diagnostics = build_diagnostics(problemName, problem, testPoints, ...
    eimStandard, eimStage, nList, seed, tau)

[trainStandard, testStandard] = atom_matrices( ...
    problemName, problem, testPoints, eimStandard);
[trainStage, testStage] = atom_matrices( ...
    problemName, problem, testPoints, eimStage);
diagnostics = empty_diagnostics();
for n = nList
    rowsStandard = eimStandard.pivotHistory{n};
    diagnostics = [diagnostics; diagnostic_row(problemName, ...
        "Standard EIM", "standard", seed, n, NaN, ...
        trainStandard(:, 1:n), testStandard(:, 1:n), rowsStandard, 0, 0)]; %#ok<AGROW>

    stable = stabilize_eim_points(eimStandard.Q(:, 1:n), ...
        rowsStandard, tau);
    diagnostics = [diagnostics; diagnostic_row(problemName, ...
        "Post-S-EIM", "fixed-space", seed, n, tau, ...
        trainStandard(:, 1:n), testStandard(:, 1:n), stable.rows, ...
        stable.numExchanges, stable.numExchanges)]; %#ok<AGROW>

    rowsStage = eimStage.pivotHistory{n};
    diagnostics = [diagnostics; diagnostic_row(problemName, ...
        "Stage-S-EIM", "stagewise", seed, n, tau, ...
        trainStage(:, 1:n), testStage(:, 1:n), rowsStage, ...
        eimStage.exchangeCount(n), sum(eimStage.exchangeCount(1:n)))]; %#ok<AGROW>
end
end

function [Atrain, Atest] = atom_matrices(problemName, problem, testPoints, eim)
mu = eim.selectedMu;
scale = eim.selectedScale;
switch problemName
    case "smooth_cubic_poisson"
        Atrain = problem.dictionary(problem.eimPoints, mu, scale);
        Atest = problem.dictionary(testPoints, mu, scale);
    case {"lshape_poisson", "nonlinear_diffusion"}
        Atrain = problem.dictionaryValues( ...
            problem.eimPoints, mu, problem.cfg) ./ scale(:).';
        Atest = problem.dictionaryValues( ...
            testPoints, mu, problem.cfg) ./ scale(:).';
end
end

function row = diagnostic_row(problem, selector, spaceMode, seed, n, tau, ...
    Atrain, Atest, rows, exchangesStage, exchangesTotal)

B = Atrain(rows, :);
Htrain = Atrain / B;
Htest = Atest / B;
hmaxTrain = max(abs(Htrain(:)));
lambdaTrain = max(sum(abs(Htrain), 2));
if isfinite(tau)
    if hmaxTrain > tau * (1 + 1e-9) || ...
            lambdaTrain > tau * n * (1 + 1e-9)
        error('Discrete stabilized-EIM bound failed for %s, n=%d.', ...
            selector, n);
    end
end
[~, R] = qr(B, 0);
row = table(string(problem), string(selector), string(spaceMode), seed, n, ...
    tau, hmaxTrain, max(abs(Htest(:))), lambdaTrain, ...
    max(sum(abs(Htest), 2)), cond(B), sum(log(abs(diag(R)))), ...
    exchangesStage, exchangesTotal, ...
    'VariableNames', {'problem','selector','spaceMode','seed','n','tau', ...
    'hmaxTrain','hmaxTest','lambdaTrain','lambdaTest','condB', ...
    'logabsdetB','exchangesStage','exchangesTotal'});
end

function T = empty_diagnostics()
T = table('Size', [0 14], ...
    'VariableTypes', {'string','string','string','double','double','double', ...
    'double','double','double','double','double','double','double','double'}, ...
    'VariableNames', {'problem','selector','spaceMode','seed','n','tau', ...
    'hmaxTrain','hmaxTest','lambdaTrain','lambdaTest','condB', ...
    'logabsdetB','exchangesStage','exchangesTotal'});
end

function errors = solve_smooth(problem, eim, nList, seed, selector, spaceMode)
systems = assemble_smooth_reduced_systems( ...
    problem, eim.selectedMu, eim.selectedScale);
errors = empty_errors();
for n = nList
    A = systems.Astrong(:, 1:n);
    coeff = real(lsqminnorm(A, systems.bstrong));
    err = measure_smooth_reference_error(problem, eim.selectedMu(1:n, :), ...
        eim.selectedScale(1:n), coeff);
    residual = norm(A * coeff - systems.bstrong) / norm(systems.bstrong);
    errors = [errors; error_row("smooth_cubic_poisson", selector, ...
        spaceMode, "strong-LSQ", seed, n, NaN, err.relL2, err.relH1, ...
        NaN, residual, scaled_condition(A), NaN, NaN, "solved")]; %#ok<AGROW>

    K = systems.Kweak(1:n, 1:n);
    F = systems.Fweak(1:n);
    coeff = solve_symmetric_min_norm(K, F);
    err = measure_smooth_reference_error(problem, eim.selectedMu(1:n, :), ...
        eim.selectedScale(1:n), coeff);
    residual = norm(K * coeff - F) / max(norm(F), eps);
    errors = [errors; error_row("smooth_cubic_poisson", selector, ...
        spaceMode, "Galerkin", seed, n, NaN, err.relL2, err.relH1, ...
        NaN, residual, scaled_condition(K), NaN, NaN, "solved")]; %#ok<AGROW>
end
end

function errors = solve_lshape(problem, eim, nList, seed, selector, spaceMode)
problem.cfg.nList = nList;
systems = assemble_lshape_reduced_systems( ...
    problem, eim.selectedMu, eim.selectedScale);
cases = solve_lshape_reduced_systems(problem, systems, eim.maxRank);
cases = measure_lshape_cases( ...
    problem, cases, eim.selectedMu, eim.selectedScale);
errors = empty_errors();
for i = 1:numel(cases)
    item = cases(i);
    errors = [errors; error_row("lshape_poisson", selector, spaceMode, ...
        string(item.solver), seed, item.n, NaN, item.relL2, ...
        item.relH1semi, item.relLocalL2, item.relResidual, ...
        item.scaledCondition, item.effectiveRank, NaN, "solved")]; %#ok<AGROW>
end
end

function errors = solve_nonlinear(problem, eim, nList, seed, selector, spaceMode)
errors = empty_errors();
for alpha = problem.cfg.alphas(:).'
    omega = nonlinear_omega_for_alpha(alpha, problem.cfg);
    [~, ~, ~, fSolve] = problem.exact(problem.solvePoints, alpha);
    for n = nList
        centers = eim.selectedMu(1:n, :);
        basisSolve = problem.dictionaryBasis(problem.solvePoints, centers);
        dataSolve = struct('f', fSolve, 'w', problem.solveWeights);
        solveCfg = problem.cfg;
        solveCfg.alpha = alpha;
        solveCfg.omega = omega;
        sol = problem.solve(basisSolve, dataSolve, solveCfg);
        basisEval = problem.dictionaryBasis(problem.evalPoints, centers);
        err = problem.measure(sol.c, basisEval, problem.evalPoints, ...
            problem.evalWeights, alpha);
        condition = 1 / max(sol.hist.scaledNormalRcond(end), realmin);
        errors = [errors; error_row("nonlinear_diffusion", selector, ...
            spaceMode, "Picard-LSQ", seed, n, alpha, err.relL2, ...
            err.relH1, NaN, err.relResidual, condition, NaN, ...
            sol.numIter, string(sol.status))]; %#ok<AGROW>
    end
end
end

function row = error_row(problem, selector, spaceMode, readout, seed, n, ...
    alpha, relL2, relH1, relLocalL2, residual, readoutCondition, ...
    effectiveRank, iterations, status)

row = table(string(problem), string(selector), string(spaceMode), ...
    string(readout), seed, n, alpha, relL2, relH1, relLocalL2, ...
    residual, readoutCondition, effectiveRank, iterations, string(status), ...
    'VariableNames', {'problem','selector','spaceMode','readout','seed','n', ...
    'alpha','relL2','relH1','relLocalL2','residual','readoutCondition', ...
    'effectiveRank','iterations','status'});
end

function T = empty_errors()
T = table('Size', [0 15], ...
    'VariableTypes', {'string','string','string','string','double','double', ...
    'double','double','double','double','double','double','double','double', ...
    'string'}, ...
    'VariableNames', {'problem','selector','spaceMode','readout','seed','n', ...
    'alpha','relL2','relH1','relLocalL2','residual','readoutCondition', ...
    'effectiveRank','iterations','status'});
end

function value = scaled_condition(A)
scale = vecnorm(A, 2, 1);
scale(scale < eps) = 1;
s = svd(A ./ scale);
positive = s(s > eps * max(size(A)) * s(1));
if isempty(positive)
    value = Inf;
else
    value = positive(1) / positive(end);
end
end

function combined = concatenate_csv(folder, pattern)
files = dir(fullfile(folder, pattern));
combined = table();
for i = 1:numel(files)
    current = readtable(fullfile(files(i).folder, files(i).name), ...
        'TextType', 'string');
    combined = [combined; current]; %#ok<AGROW>
end
end
