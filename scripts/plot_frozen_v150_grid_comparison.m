function plot_frozen_v150_grid_comparison(out)
% Main-text figure. Lines pair the very same frozen space across grids.
T=readtable(fullfile(out,'diagnostics.csv'),'TextType','string');
T=T(T.phase=="exchange",:);
f=figure('Color','w','Visible','off','Position',[100 100 960 365]);
t=tiledlayout(f,1,2,'Padding','compact','TileSpacing','compact');
names=["uniform65","chebyshev65","uniform129"];
blue=[.12 .38 .67]; orange=[.76 .28 .09];
family=["product2d_fixed","product2d_randomized"];
for i=1:2
    ax=nexttile(t); hold(ax,'on'); set(ax,'YScale','log','FontSize',11,'Box','on');
    L=zeros(5,3); G=L;
    for j=1:3
        w=sortrows(T(T.family==family(i) & T.grid==names(j),:),'seed');
        assert(height(w)==5); L(:,j)=w.lambdaHeldout; G(:,j)=w.lambdaGrid;
    end
    for seed=1:5
        plot(ax,1:3,L(seed,:),'.-','Color',.65+.35*orange,'LineWidth',.9,'HandleVisibility','off');
    end
    plot(ax,1:3,median(L,1),'o-','Color',orange,'MarkerFaceColor',orange, ...
        'LineWidth',1.8,'DisplayName','Independent probes (median)');
    plot(ax,1:3,median(G,1),'s--','Color',blue,'MarkerFaceColor',blue, ...
        'LineWidth',1.5,'DisplayName','Candidate grid (median)');
    xticks(ax,1:3); xticklabels(ax,{'Uniform 65^2','Chebyshev 65^2','Uniform 129^2'});
    xlim(ax,[.82 3.18]);
    ylim(ax,[.8*min([T.lambdaGrid;T.lambdaHeldout]) 1.25*max([T.lambdaGrid;T.lambdaHeldout])]); grid(ax,'on');
    ylabel(ax,'Lebesgue constant');
    lbl=["(a) Fixed dictionary","(b) Randomized dictionary"]; title(ax,lbl(i));
    if i==1, legend(ax,'Location','northeast','FontSize',9); end
end
exportgraphics(f,fullfile(out,'frozen_v150_grid_comparison.pdf'),'ContentType','vector');
exportgraphics(f,fullfile(out,'frozen_v150_grid_comparison.png'),'Resolution',175);
print(f,fullfile(out,'frozen_v150_grid_comparison.eps'),'-depsc','-painters'); close(f);
end
