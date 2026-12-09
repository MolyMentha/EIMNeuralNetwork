function out = stabilize_eim_points(A, initialRows, tau, options)
%STABILIZE_EIM_POINTS Determinant-increasing row exchanges on a finite grid.

arguments
    A
    initialRows
    tau (1,1) double {mustBeGreaterThanOrEqual(tau, 1)}
    options.RelativeTolerance (1,1) double = 1e-12
    options.MaxExchanges (1,1) double = max(1000, 20 * size(A, 1))
    options.VerifyIdentity (1,1) logical = true
end

[m, n] = size(A);
rows = initialRows(:);
if numel(rows) ~= n || numel(unique(rows)) ~= n || ...
        any(rows < 1) || any(rows > m)
    error('stabilize_eim_points:InvalidRows', ...
        'Expected one distinct valid row for every column.');
end
if rank(A(rows, :)) < n
    error('stabilize_eim_points:SingularInitialMatrix', ...
        'The initial interpolation matrix is singular.');
end

history = repmat(struct('iteration', 0, 'column', 0, 'oldRow', 0, ...
    'newRow', 0, 'multiplier', NaN, 'logdetIncrement', NaN, ...
    'identityError', NaN), 0, 1);

for iteration = 0:options.MaxExchanges
    B = A(rows, :);
    H = A / B;
    [multiplier, linearId] = max(abs(H(:)));
    [newRow, column] = ind2sub(size(H), linearId);
    if multiplier <= tau * (1 + options.RelativeTolerance)
        out = struct();
        out.rows = rows;
        out.hmax = max(abs(H(:)));
        out.lebesgue = max(sum(abs(H), 2));
        out.logabsdet = logabsdet(B);
        out.numExchanges = numel(history);
        out.history = history;
        return;
    end

    oldRow = rows(column);
    oldLogdet = logabsdet(B);
    rows(column) = newRow;
    newLogdet = logabsdet(A(rows, :));
    expected = log(multiplier);
    actual = newLogdet - oldLogdet;
    identityError = abs(actual - expected);
    if options.VerifyIdentity && ...
            identityError > 5e-7 * max(1, abs(expected))
        error('stabilize_eim_points:DeterminantIdentity', ...
            ['Determinant identity failed: actual %.6e, ', ...
             'expected %.6e.'], actual, expected);
    end
    item = struct('iteration', iteration + 1, 'column', column, ...
        'oldRow', oldRow, 'newRow', newRow, ...
        'multiplier', multiplier, 'logdetIncrement', actual, ...
        'identityError', identityError);
    history(end+1, 1) = item; %#ok<AGROW>
end
error('stabilize_eim_points:NoTermination', ...
    'Exchange loop exceeded %d iterations.', options.MaxExchanges);
end

function value = logabsdet(B)
[~, R] = qr(B, 0);
d = abs(diag(R));
if any(d == 0)
    value = -Inf;
else
    value = sum(log(d));
end
end

