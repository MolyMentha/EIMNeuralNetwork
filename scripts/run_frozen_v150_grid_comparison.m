function out=run_frozen_v150_grid_comparison(source,out)
% Same saved V_150, different candidate grids; no dictionary re-selection.
% source: tau_scale_full_20261103 directory, or a saved frozen_spaces.mat.
root=fileparts(fileparts(mfilename('fullpath')));
if nargin<1, source='D:/Matlab Files/EINN/StabilizedEIM_PointExchange/results/tau_scale_full_20261103'; end
if nargin<2, out=fullfile(root,'results','stabilized_eim_frozen_v150_grids_20261123'); end
assert(~isfolder(out),'Choose a fresh output directory.');
mkdir(out); diary(fullfile(out,'run.log')); finishLog=onCleanup(@()diary('off')); %#ok<NASGU>
n=150; tau=1.05;
families=["product2d_fixed","product2d_randomized"];
if isfile(source)
    S=load(source,'spaces'); spaces=S.spaces;
else
    C=jsondecode(fileread(fullfile(source,'completion.json')));
    assert(strcmp(C.status,'complete_verified') && C.trajectoryCount==105);
    manifest=readlines(fullfile(source,'checkpoint_manifest.csv'),'Encoding','UTF-8');
    X0=tensor_grid(linspace(-1,1,65)); spaces=struct([]);
    for family=families
        for seed=1:5
            key=sprintf('%s_seed%d_standard.mat',family,seed);
            path=fullfile(source,'checkpoints',key); sha=file_hash(path);
            entry=manifest(startsWith(manifest,string(key)+","));
            assert(numel(entry)==1 && sha==extractAfter(entry,','));
            F=load(path,'state'); e=F.state;
            assert(e.maxRank==n && isempty(e.tau) && size(unique(e.selectedMu,'rows'),1)==n);
            s=struct('family',family,'seed',seed,'mu',real(e.selectedMu), ...
                'scale',e.selectedScale,'transform',real(e.transform), ...
                'sourceCheckpoint',string(key),'sourceSHA256',sha,'sourceRepresentationError',NaN);
            assert(all(imag(e.selectedMu)==0,'all') && all(imag(e.transform)==0,'all'));
            b=basis_values(X0,s);
            s.sourceRepresentationError=norm(b-e.Q,'fro')/norm(e.Q,'fro');
            assert(s.sourceRepresentationError<1e-6);
            if isempty(spaces), spaces=s; else, spaces(end+1)=s; end %#ok<AGROW>
        end
    end
end
assert(numel(spaces)==10);
for family=families
    assert(isequal(sort([spaces([spaces.family]==family).seed]),1:5));
end
save(fullfile(out,'frozen_spaces.mat'),'spaces');
gridNames=["uniform65","chebyshev65","uniform129"];
grids={tensor_grid(linspace(-1,1,65)),tensor_grid(cos(pi*(0:64)/64)), ...
    tensor_grid(linspace(-1,1,129))};
assert(all(ismember(grids{1},grids{3},'rows')));
% Disjoint test grid union, including a boundary-clustered probe for sup norms.
Zmid=tensor_grid(-1+2*((0:255)+.5)/256);
Zedge=tensor_grid(cos(pi*((0:255)+.5)/256));
Z=[Zmid;Zedge]; assert(size(unique(Z,'rows'),1)==size(Z,1));
for j=1:numel(grids), assert(~any(ismember(Z,grids{j},'rows'))); end
T=table(); operators=struct([]); maxIdentity=0; maxRawCheck=0;
for s=spaces
    Qz=basis_values(Z,s);
    for j=1:numel(grids)
        X=grids{j}; A=basis_values(X,s);
        [U,~]=qr(A,0);
        [~,~,order]=qr(U.','vector'); initial=order(1:n).';
        stable=stabilize_eim_points(A,initial,tau);
        if ~isempty(stable.history)
            assert(all([stable.history.multiplier]>tau) && all([stable.history.logdetIncrement]>0));
            maxIdentity=max(maxIdentity,max([stable.history.identityError]));
        end
        assert(stable.hmax<=tau*(1+1e-8) && stable.lebesgue<=tau*n*(1+1e-8));
        record=struct('family',s.family,'seed',s.seed,'grid',gridNames(j), ...
            'initialRows',initial,'stableRows',stable.rows,'points',X(stable.rows,:), ...
            'history',stable.history);
        if isempty(operators), operators=record; else, operators(end+1)=record; end %#ok<AGROW>
        for phase=["CPQR","exchange"]
            ids=initial; swaps=0;
            if phase=="exchange", ids=stable.rows; swaps=stable.numExchanges; end
            B=A(ids,:); H=A/B;
            cardinal=norm(H(ids,:)-eye(n),'inf'); assert(cardinal<1e-8);
            ltrain=max(sum(abs(H),2)); htrain=max(abs(H),[],'all');
            htest=0; ltest=0; testPeak=[NaN NaN]; sumSq=zeros(1,2); absMax=zeros(1,2);
            nodalData=target_values(X(ids,:)); testNorm=sum(target_values(Zmid).^2,1);
            for start=1:8192:size(Z,1)
                idx=start:min(start+8191,size(Z,1)); Hz=Qz(idx,:)/B;
                htest=max(htest,max(abs(Hz),[],'all'));
                [l,k]=max(sum(abs(Hz),2));
                if l>ltest, ltest=l; testPeak=Z(idx(k),:); end
                err=Hz*nodalData-target_values(Z(idx,:));
                absMax=max(absMax,max(abs(err),[],1));
                if start<=size(Zmid,1)
                    assert(idx(end)<=size(Zmid,1)); sumSq=sumSq+sum(err.^2,1);
                end
            end
            if phase=="exchange"
                % Assess an independent, raw-atom solve at the amplified point.
                raw=raw_values(testPeak,s)/raw_values(X(ids,:),s);
                restored=basis_values(testPeak,s)/B;
                rawCheck=norm(raw-restored,1)/max(1,norm(raw,1));
                assert(rawCheck<1e-5,'Raw-atom and residual-basis peak values disagree.');
                maxRawCheck=max(maxRawCheck,rawCheck);
            end
            l2=sqrt(sumSq./testNorm);
            T=[T;table(s.family,s.seed,gridNames(j),phase,n,tau,size(X,1),size(Z,1), ...
                ltrain,htrain,ltest,htest,ltest/ltrain,testPeak(1),testPeak(2),swaps, ...
                cardinal,cond(B),l2(1),l2(2),absMax(1),absMax(2), ...
                'VariableNames',{'family','seed','grid','phase','rank','tau','candidatePoints', ...
                'testPoints','lambdaGrid','hmaxGrid','lambdaHeldout','hmaxHeldout', ...
                'normingLowerBound','peakX','peakY','exchanges','cardinalError','condResidualBasis', ...
                'relL2Manufactured','relL2Sin','absLinfManufactured','absLinfSin'})]; %#ok<AGROW>
        end
        fprintf('%s seed=%d %s: grid=%.5f independent=%.5f exchanges=%d\n', ...
            s.family,s.seed,gridNames(j),ltrain,ltest,swaps);
    end
end
assert(height(T)==60 && height(unique(T(:,1:4)))==60);
W=T(T.phase=="exchange",:);
assert(height(W)==30 && all(W.hmaxGrid<=tau*(1+1e-8)) && all(W.lambdaGrid<=tau*n*(1+1e-8)));
writetable(T,fullfile(out,'diagnostics.csv'));
S=table();
for family=families
    for grid=gridNames
        for phase=["CPQR","exchange"]
            w=T(T.family==family & T.grid==grid & T.phase==phase,:);
            assert(height(w)==5); r=w(1,{'family','grid','phase','candidatePoints','testPoints'});
            r.seeds=height(w);
            for col=["lambdaGrid","lambdaHeldout","hmaxHeldout","normingLowerBound", ...
                    "exchanges","relL2Manufactured","relL2Sin","absLinfManufactured","absLinfSin"]
                val=w.(col); r.(col+"Median")=median(val);
                a=prctile(val,[25 75]); r.(col+"Q25")=a(1); r.(col+"Q75")=a(2);
            end
            S=[S;r]; %#ok<AGROW>
        end
    end
end
writetable(S,fullfile(out,'summary.csv'));
save(fullfile(out,'operators.mat'),'operators','grids','Zmid','Zedge','n','tau');
audit=struct('status','checks_passed','spaces',numel(spaces),'rawRows',height(T), ...
    'stabilizedRows',height(W),'allDiscreteCapsPassed',true,'disjointCommonProbes',true, ...
    'maxSourceRepresentationError',max([spaces.sourceRepresentationError]), ...
    'maxDeterminantIdentityError',maxIdentity,'maxRawBasisRelativePeakDifference',maxRawCheck, ...
    'maxCardinalError',max(T.cardinalError),'sourceCheckpointHashes',{[spaces.sourceSHA256]}, ...
    'sourceCheckpointFiles',{[spaces.sourceCheckpoint]}, ...
    'runnerSHA256',file_hash([mfilename('fullpath'),'.m']), ...
    'exchangeSourceSHA256',file_hash(which('stabilize_eim_points')), ...
    'fullContinuousCertificationClaimed',false);
fid=fopen(fullfile(out,'audit.json'),'w','n','UTF-8'); assert(fid>=0);
fprintf(fid,'%s\n',jsonencode(audit,'PrettyPrint',true)); fclose(fid);
plot_frozen_v150_grid_comparison(out);
end

function X=tensor_grid(t)
[x,y]=ndgrid(t,t); X=[x(:),y(:)];
end

function A=raw_values(X,s)
x=X(:,1); y=X(:,2);
A=((1-x.^2).*(1-y.^2))./((x-s.mu(:,1).').*(y-s.mu(:,2).'))./s.scale.';
end

function Q=basis_values(X,s)
Q=raw_values(X,s)*s.transform;
end

function F=target_values(X)
x=X(:,1); y=X(:,2);
F=[(1-x.^2).*(1-y.^2).*exp(x+y),sin(pi*x).*sin(pi*y)];
end

function h=file_hash(path)
fid=fopen(path,'rb'); assert(fid>=0); cleanup=onCleanup(@()fclose(fid)); %#ok<NASGU>
bytes=fread(fid,Inf,'*uint8'); md=java.security.MessageDigest.getInstance('SHA-256');
md.update(typecast(bytes,'int8'));
h=string(lower(reshape(dec2hex(typecast(md.digest(),'uint8'),2).',1,[])));
end
