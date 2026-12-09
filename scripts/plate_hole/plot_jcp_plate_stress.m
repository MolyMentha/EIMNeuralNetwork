function plot_jcp_plate_stress(out)
% Display-only figure: use the saved boundary-enriched AFEM/KM field samples.
root=fileparts(fileparts(fileparts(mfilename('fullpath'))));
folder=fullfile(root,'results','stabilized_eim_plate_hole_full_boundary_enriched');
if nargin<1, out=folder; end
S=load(fullfile(folder,'display_fields.mat'),'x','y','keep','r','v','seeds','nList');
assert(S.seeds(1)==2028 && max(S.nList)==100);
reference=S.r.vonMises(:); stage=S.v.vonMises(:);
assert(nnz(S.keep)==numel(reference) && numel(reference)==numel(stage));
errorFloor=1e-5;
values={reference,stage,log10(max(abs(reference-stage),errorFloor))};
titles={'(a) Cubic AFEM','(b) Stage-S-EIM','(c) Absolute error (log scale)'};
scale=[min([reference;stage]) max([reference;stage])];
f=figure('Visible','off','Color','w','Position',[80 80 1020 345]);
t=tiledlayout(f,1,3,'Padding','compact','TileSpacing','compact');
for j=1:3
    a=nexttile(t); V=nan(size(S.x)); V(S.keep)=values{j};
    % The archived grids are produced by meshgrid for this figure.
    assert(all(diff(S.x(1,:))>0) && all(diff(S.y(:,1))>0));
    imagesc(a,S.x(1,:),S.y(:,1),V,'AlphaData',isfinite(V));
    set(a,'YDir','normal','Color','w','FontSize',10,'XTick',[-1 0 1],'YTick',[-1 0 1]);
    axis(a,'image'); xlim(a,[-1 1]); ylim(a,[-1 1]);
    xlabel(a,'x'); ylabel(a,'y'); title(a,titles{j}); colormap(a,parula(256));
    if j<3, clim(a,scale); else, clim(a,[log10(errorFloor) max(values{3})]); end
    if j>1
        cb=colorbar(a);
        if j==3
            cb.Ticks=log10(errorFloor):floor(max(values{3}));
            cb.TickLabels=compose('10^{%d}',cb.Ticks); cb.TickLabelInterpreter='tex';
        end
    end
end
exportgraphics(f,fullfile(out,'jcp_plate_von_mises.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(out,'jcp_plate_von_mises.png'),'Resolution',200);
print(f,fullfile(out,'jcp_plate_von_mises.eps'),'-depsc','-painters'); close(f);
end
