function outputFile = plot_plate_hole_folded_comparison()
%PLOT_PLATE_HOLE_FOLDED_COMPARISON Join AFEM and Stage-S-EIM on two faces.
% The fold is a display transformation only, not displacement or stress
% height. Both complete fields retain the same scalar colour scale.
paperRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
dataFile = fullfile(paperRoot,'results','stabilized_eim_plate_hole_full', ...
    'display_fields.mat');
S = load(dataFile,'x','y','keep','r','v','seeds','nList');
assert(isequal(size(S.x),size(S.y),size(S.keep)));
assert(nnz(S.keep)==numel(S.r.vonMises) && ...
    nnz(S.keep)==numel(S.v.vonMises));
assert(S.seeds(1)==2028 && max(S.nList)==100);
afem = nan(size(S.x)); stage = afem;
afem(S.keep) = S.r.vonMises;
stage(S.keep) = S.v.vonMises;
limits = [min([S.r.vonMises;S.v.vonMises]), ...
    max([S.r.vonMises;S.v.vonMises])];
% Values at vertices INSIDE the empty hole are display padding only. The
% exact white circle below hides them. Extending the texture there avoids
% NaN-cell staircases OUTSIDE the circular boundary; no valid sample changes.
if any(~S.keep,'all')
    Fa = scatteredInterpolant(S.x(S.keep),S.y(S.keep),S.r.vonMises, ...
        'nearest','nearest');
    Fs = scatteredInterpolant(S.x(S.keep),S.y(S.keep),S.v.vonMises, ...
        'nearest','nearest');
    afem(~S.keep) = Fa(S.x(~S.keep),S.y(~S.keep));
    stage(~S.keep) = Fs(S.x(~S.keep),S.y(~S.keep));
end

% Use every second saved display sample (101x101), with no change to any
% experiment data or error norms. This keeps EPS interpolated meshes small
% enough for practical vector export. The shared limits use the full data.
ix = 1:2:size(S.x,1); iy = 1:2:size(S.x,2);
S.x = S.x(ix,iy); S.y = S.y(ix,iy);
afem = afem(ix,iy); stage = stage(ix,iy);

% Explicit projected faces avoid camera occlusion. This is an affine
% display map; both complete domains retain their original scalar samples.
t = (S.x+1)/2; s = (S.y+1)/2;
upperX = 1.6*t; upperY = .55*t+1.8*s;
lowerX = 1.6*t+1.5*s; lowerY = .55*t-.8*s;
fig = figure('Visible','off','Color','w','Position',[80 60 1000 840]);
ax = axes(fig,'Position',[.04 .04 .77 .93]); hold(ax,'on');
set(ax,'FontName','Times New Roman','FontSize',14);
patch(ax,[-.32 0 0 -.32],[.9 0 1.8 2.7],[.94 .97 1], ...
    'EdgeColor',[.28 .47 .75],'LineWidth',.7);
surf(ax,upperX,upperY,zeros(size(t)),afem, ...
    'EdgeColor','none','FaceColor','interp');
surf(ax,lowerX,lowerY,zeros(size(t)),stage, ...
    'EdgeColor','none','FaceColor','interp');
colormap(ax,parula(256)); clim(ax,limits);

% Transform the exact circular hole along with each face, covering all
% padded samples in the void.
theta = linspace(0,2*pi,361);
ht = (1+.2*cos(theta))/2; hs = (1+.2*sin(theta))/2;
patch(ax,1.6*ht,.55*ht+1.8*hs,.001*ones(size(theta)), ...
    'w','EdgeColor',[.65 .65 .65],'LineWidth',.45);
patch(ax,1.6*ht+1.5*hs,.55*ht-.8*hs,.001*ones(size(theta)), ...
    'w','EdgeColor',[.65 .65 .65],'LineWidth',.45);
plot(ax,[0 1.6 1.6 0 0],[0 .55 2.35 1.8 0], ...
    '-','Color',[.21 .39 .67],'LineWidth',.8);
plot(ax,[0 1.6 3.1 1.5 0],[0 .55 -.25 -.8 0], ...
    '-','Color',[.68 .35 .13],'LineWidth',.8);
plot(ax,[0 1.6],[0 .55],'-','Color',[.85 .08 .06],'LineWidth',1.4);

% An external Bezier fold arrow follows the user's reference illustration.
a = linspace(0,1,160);
P = [3.36 -.02;3.65 1.75;2.92 2.83;1.83 2.31];
arc = ((1-a).^3).'*P(1,:)+ (3*(1-a).^2.*a).'*P(2,:) + ...
    (3*(1-a).*a.^2).'*P(3,:)+(a.^3).'*P(4,:);
plot(ax,arc(:,1),arc(:,2),'-','Color',[.9 .08 .06],'LineWidth',1.25);
tip = arc(end,:); tangent = tip-arc(end-2,:);
tangent = tangent/norm(tangent); side = [-tangent(2),tangent(1)];
base = tip-.13*tangent;
patch(ax,'Vertices',[tip;base+.045*side;base-.045*side], ...
    'Faces',[1 2 3],'FaceColor',[.9 .08 .06],'EdgeColor','none');

view(ax,2); axis(ax,'equal'); axis(ax,'off');
xlim(ax,[-.43 3.75]); ylim(ax,[-1.22 2.90]);
text(ax,.8,2.55,'P3-AFEM','FontName','Times New Roman', ...
    'FontSize',17,'HorizontalAlignment','center');
text(ax,1.92,-.97,'Stage-S-EIM','FontName','Times New Roman', ...
    'FontSize',17,'HorizontalAlignment','center');
cb = colorbar(ax,'Position',[.88 .28 .019 .48]);
cb.FontName = 'Times New Roman'; cb.FontSize = 14;
cb.Label.String = '\sigma_{VM}'; cb.Label.Interpreter = 'tex';
cb.Label.FontSize = 17;
ax.Position = [.04 .04 .77 .93];

folder = fullfile(paperRoot,'figures','stabilized_eim_plate_hole_eps','original');
if ~isfolder(folder), mkdir(folder); end
stem = fullfile(folder,'plate_hole_von_mises_AFEM_Stage_folded');
exportgraphics(fig,[stem,'.png'],'Resolution',220);
print(fig,[stem,'.eps'],'-depsc','-painters');
close(fig);
outputFile = [stem,'.eps'];
fprintf('Folded AFEM--Stage-S-EIM figure: %s\n',outputFile);
end
