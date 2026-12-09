function outputFile = plot_plate_hole_von_mises_parallel()
%PLOT_PLATE_HOLE_VON_MISES_PARALLEL EIM-NN / P3 AFEM stress comparison.
% The EIM-NN panel uses the saved Stage-S-EIM field from the preceding
% comparison. The AFEM reference and experimental data are unchanged.
paperRoot = fileparts(fileparts(fileparts(mfilename('fullpath'))));
source = fullfile(paperRoot,'results','stabilized_eim_plate_hole_full', ...
    'display_fields.mat');
S = load(source,'x','y','keep','r','v','seeds','nList');
assert(S.seeds(1)==2028 && max(S.nList)==100);
assert(nnz(S.keep)==numel(S.r.vonMises) && ...
    nnz(S.keep)==numel(S.v.vonMises));

fields = {S.v.vonMises,S.r.vonMises};
limits = [min([fields{1};fields{2}]),max([fields{1};fields{2}])];
fig = figure('Visible','off','Color','w','Position',[80 80 1250 600]);
positions = {[.065 .22 .34 .71],[.49 .22 .34 .71]};
ax = gobjects(1,2);
theta = linspace(0,2*pi,361);
for k = 1:2
    values = nan(size(S.x)); values(S.keep) = fields{k};
    % Padding is confined to the empty hole and hidden by the exact circle.
    % Every saved physical-domain stress sample is preserved.
    if any(~S.keep,'all')
        F = scatteredInterpolant(S.x(S.keep),S.y(S.keep),fields{k}, ...
            'nearest','nearest');
        values(~S.keep) = F(S.x(~S.keep),S.y(~S.keep));
    end
    assert(isequal(values(S.keep),fields{k}));
    ax(k) = axes(fig,'Position',positions{k});
    imagesc(ax(k),S.x(1,:),S.y(:,1),values);
    set(ax(k),'YDir','normal','FontName','Times New Roman','FontSize',14, ...
        'XTick',[-1 0 1],'YTick',[-1 0 1],'LineWidth',.8,'Layer','top');
    hold(ax(k),'on');
    patch(ax(k),.2*cos(theta),.2*sin(theta),'w','EdgeColor',[.65 .65 .65], ...
        'LineWidth',.5);
    axis(ax(k),'image'); xlim(ax(k),[-1 1]); ylim(ax(k),[-1 1]);
    colormap(ax(k),parula(256)); clim(ax(k),limits);
    xlabel(ax(k),'x','FontSize',15); ylabel(ax(k),'y','FontSize',15);
end
title(ax(1),'EIM-Neural Network','FontWeight','normal','FontSize',18);
title(ax(2),'\fontname{Cambria Math}ℙ_{3}\fontname{Times New Roman} AFEM','Interpreter','tex', ...
    'FontWeight','normal','FontSize',18);
cb = colorbar(ax(2),'Position',[.875 .255 .017 .64]);
cb.FontName = 'Times New Roman'; cb.FontSize = 14;
cb.Label.String = '\sigma_{VM}'; cb.Label.FontSize = 17;
ax(2).Position = positions{2};

% Mixed Chinese and mathematical typefaces in a single centered caption.
caption = ['\fontname{SimSun}等效应力分布', ...
    '\fontname{Times New Roman}(EIM-Neural Network / ', ...
    '\fontname{Cambria Math}ℙ_{3}\fontname{Times New Roman} AFEM)'];
annotation(fig,'textbox',[.05 .045 .90 .08],'String',caption, ...
    'Interpreter','tex','FontSize',20,'EdgeColor','none','Margin',0, ...
    'HorizontalAlignment','center','VerticalAlignment','middle');

folder = fullfile(paperRoot,'figures','stabilized_eim_plate_hole_eps','original');
if ~isfolder(folder), mkdir(folder); end
stem = fullfile(folder,'plate_hole_von_mises_EIMNN_P3AFEM_parallel');
exportgraphics(fig,[stem,'.png'],'Resolution',220);
print(fig,[stem,'.eps'],'-depsc','-painters');
close(fig);
outputFile = [stem,'.eps'];
fprintf('Parallel EIM-NN / P3 AFEM figure: %s\n',outputFile);
end
