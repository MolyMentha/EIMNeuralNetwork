function pair = plate_hole_select_pair(z, cfg, tau)
% Paired value-based randomized EIM. Both methods see the same n^2 poles.
% Fixed polynomial/Laurent modes belong to the KM readout, not this scalar
% interpolation problem, matching the existing strict-EIM experiment.
nMax = cfg.maxGreedySteps;
S = empty_state(numel(z), nMax); T = S;
for n = 1:nMax
    poles = sample_holomorphic_candidate_poles(ceil(n^2), cfg);
    S = enrich(S, z, poles, n, cfg, []);
    T = enrich(T, z, poles, n, cfg, tau);
    if n == 1 || mod(n,10) == 0 || n == nMax
        fprintf('  n=%3d/%d, candidates=%5d, standard residual %.3e, stage %.3e, exchanges %d\n', ...
            n,nMax,numel(poles),S.scores(n),T.scores(n),T.exchanges(n));
    end
end
pair = struct('standard',S,'stage',T,'z',z,'tau',tau);
end

function s = empty_state(m,n)
s = struct('Q',zeros(m,n),'transform',zeros(n,n),'rows',zeros(n,1), ...
    'poles',complex(zeros(n,1)),'pivotHistory',{cell(n,1)}, ...
    'exchanges',zeros(n,1),'scores',zeros(n,1),'history',{cell(n,1)});
end

function s = enrich(s,z,poles,n,cfg,tau)
best = -Inf; bestPole = NaN; bestR = []; bestC = [];
if n > 1
    Qold = s.Q(:,1:n-1); rowsOld = s.rows(1:n-1);
    Bold = Qold(rowsOld,:);
end
for first = 1:cfg.poleBatchSize:numel(poles)
    ids = first:min(first+cfg.poleBatchSize-1,numel(poles));
    V = 1./(z-poles(ids).');
    if n == 1
        C = zeros(0,numel(ids)); R = V;
    else
        C = Bold\V(rowsOld,:); R = V-Qold*C;
    end
    scores = max(abs(R),[],1);
    [score,j] = max(scores);
    if score > best
        best = score; bestPole = poles(ids(j)); bestR = R(:,j); bestC = C(:,j);
    end
end
if ~isfinite(best) || best <= cfg.eimResidualTol
    error('plate_hole_select_pair:SmallResidual','EIM residual exhausted at n=%d.',n);
end
[~,id] = max(abs(bestR)); pivot = bestR(id);
s.Q(:,n) = bestR/pivot; s.poles(n) = bestPole; s.rows(n) = id;
s.transform(n,n) = 1/pivot;
if n > 1
    s.transform(1:n-1,n) = -s.transform(1:n-1,1:n-1)*bestC/pivot;
end
if ~isempty(tau)
    out = stabilize_eim_points(s.Q(:,1:n),s.rows(1:n),tau);
    s.rows(1:n) = out.rows; s.exchanges(n) = out.numExchanges;
    s.history{n} = out.history;
end
s.scores(n) = best; s.pivotHistory{n} = s.rows(1:n);
end
