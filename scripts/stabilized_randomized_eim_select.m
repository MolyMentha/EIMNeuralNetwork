function eim = stabilized_randomized_eim_select( ...
    Xeim, cfg, sampleCandidates, evalDictionary, tau)
%STABILIZED_RANDOMIZED_EIM_SELECT Stagewise stabilized randomized EIM.
%
% Set tau=[] to reproduce ordinary randomized EIM while retaining the same
% diagnostics and per-stage interpolation-point history.

nPts = size(Xeim, 1);
Q = zeros(nPts, cfg.nMax);
B = zeros(cfg.nMax, cfg.nMax);
pivotIds = zeros(cfg.nMax, 1);
selectedMu = complex(zeros(cfg.nMax, size(Xeim, 2)));
selectedScale = zeros(cfg.nMax, 1);
residualInf = zeros(cfg.nMax, 1);
pivotAbs = zeros(cfg.nMax, 1);
candidateCount = zeros(cfg.nMax, 1);
exchangeCount = zeros(cfg.nMax, 1);
hmaxTrain = zeros(cfg.nMax, 1);
lambdaTrain = zeros(cfg.nMax, 1);
pivotHistory = cell(cfg.nMax, 1);
exchangeHistory = cell(cfg.nMax, 1);

for n = 1:cfg.nMax
    Mu = sampleCandidates(n, cfg);
    candidateCount(n) = size(Mu, 1);
    [residualInf(n), muBest, scaleBest, residual] = selectBestCandidate( ...
        Xeim, Mu, Q, B, pivotIds, n, cfg, evalDictionary);
    [pivotAbs(n), pivotIds(n)] = max(abs(residual));
    if ~isfinite(residualInf(n)) || pivotAbs(n) < cfg.pivotTol
        warning('stabilized_randomized_eim_select:SmallPivot', ...
            'Stopped at n=%d because pivot %.3e is too small.', n, pivotAbs(n));
        break;
    end

    selectedMu(n, :) = muBest;
    selectedScale(n) = scaleBest;
    Q(:, n) = residual / residual(pivotIds(n));
    if ~isempty(tau)
        stable = stabilize_eim_points(Q(:, 1:n), pivotIds(1:n), tau);
        pivotIds(1:n) = stable.rows;
        exchangeCount(n) = stable.numExchanges;
        hmaxTrain(n) = stable.hmax;
        lambdaTrain(n) = stable.lebesgue;
        exchangeHistory{n} = stable.history;
    else
        H = Q(:, 1:n) / Q(pivotIds(1:n), 1:n);
        hmaxTrain(n) = max(abs(H(:)));
        lambdaTrain(n) = max(sum(abs(H), 2));
        exchangeHistory{n} = struct([]);
    end
    B(1:n, 1:n) = Q(pivotIds(1:n), 1:n);
    pivotHistory{n} = pivotIds(1:n);

    if n == 1 || mod(n, cfg.logEvery) == 0 || n == cfg.nMax
        fprintf(['  EIM step %3d/%3d, M_n=%d, residual=%.3e, ', ...
            'exchanges=%d, Lambda=%.3e\n'], n, cfg.nMax, ...
            candidateCount(n), residualInf(n), exchangeCount(n), ...
            lambdaTrain(n));
    end
end

nSel = find(selectedScale > 0, 1, 'last');
if isempty(nSel)
    nSel = 0;
end
eim = struct();
eim.selectedMu = selectedMu(1:nSel, :);
if isreal(eim.selectedMu)
    eim.selectedMu = real(eim.selectedMu);
end
eim.selectedScale = selectedScale(1:nSel);
eim.pivotIds = pivotIds(1:nSel);
eim.pivotHistory = pivotHistory(1:nSel);
eim.exchangeHistory = exchangeHistory(1:nSel);
eim.exchangeCount = exchangeCount(1:nSel);
eim.hmaxTrain = hmaxTrain(1:nSel);
eim.lambdaTrain = lambdaTrain(1:nSel);
eim.residualInf = residualInf(1:nSel);
eim.pivotAbs = pivotAbs(1:nSel);
eim.candidateCount = candidateCount(1:nSel);
eim.Q = Q(:, 1:nSel);
eim.maxRank = nSel;
eim.tau = tau;
end

function [bestResidual, bestMu, bestScale, bestVector] = selectBestCandidate( ...
    Xeim, Mu, Q, B, pivotIds, n, cfg, evalDictionary)

bestResidual = -Inf;
bestMu = nan(1, size(Mu, 2));
bestScale = NaN;
bestVector = [];
blockSize = getOption(cfg, 'candidateBlockSize', 5000);
numCandidates = size(Mu, 1);
for first = 1:blockSize:numCandidates
    last = min(first + blockSize - 1, numCandidates);
    ids = first:last;
    Uraw = evalDictionary(Xeim, Mu(ids, :), cfg);
    scale = max(abs(Uraw), [], 1);
    scale(scale < 1e-14) = 1;
    U = Uraw ./ scale;
    if n == 1
        R = U;
    else
        coeff = B(1:n-1, 1:n-1) \ U(pivotIds(1:n-1), :);
        R = U - Q(:, 1:n-1) * coeff;
    end
    [colMax, ~] = max(abs(R), [], 1);
    [localBest, localId] = max(colMax);
    if localBest > bestResidual
        bestResidual = localBest;
        bestMu = Mu(ids(localId), :);
        bestScale = scale(localId);
        bestVector = R(:, localId);
    end
end
end

function value = getOption(cfg, name, defaultValue)
if isfield(cfg, name)
    value = cfg.(name);
else
    value = defaultValue;
end
end
