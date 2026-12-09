function plot_stabilized_eim_plate_hole(outputRoot,ref,mat,cfg,nList,seeds)
E = readtable(fullfile(outputRoot,'plate_hole_errors.csv'),'TextType','string');
D = readtable(fullfile(outputRoot,'plate_hole_diagnostics.csv'),'TextType','string');
selectors = ["Standard EIM","Post-S-EIM","Stage-S-EIM"];
colors = [0 .32 .72;.9 .46 .05;.1 .6 .3];
backbones = ["six_modes","P71_L6"];
summary = table();
for backbone = backbones
    for method = selectors
        for n = nList
            t = E(E.backbone==backbone & E.selector==method & E.n==n,:);
            if isempty(t), continue; end
            row = t(1,:); row.seed = NaN;
            for name = ["relL2","relH1","relH1Semi","relStress","relEnergy", ...
                    "relVonMises","relHoopL2","relHoopMax","boundaryTrain","boundaryTest"]
                row.(name) = median(t.(name));
            end
            row.numSeeds = height(t); summary = [summary;row]; %#ok<AGROW>
        end
    end
end
writetable(summary,fullfile(outputRoot,'plate_hole_error_medians.csv'));
diagSummary = table();
for method = selectors
    for n = nList(nList>0)
        t = D(D.selector==method & D.n==n,:); row = t(1,:); row.seed = NaN;
        for name = ["hmaxTrain","hmaxTest","lambdaTrain","lambdaTest","condNormalizedB","exchanges"]
            row.(name) = median(t.(name));
        end
        row.numSeeds = height(t); diagSummary = [diagSummary;row]; %#ok<AGROW>
    end
end
writetable(diagSummary,fullfile(outputRoot,'plate_hole_diagnostic_medians.csv'));
fig = figure('Visible','off','Color','w','Position',[30 30 1300 730]);
tiledlayout(2,3,'TileSpacing','compact');
metrics = ["relL2","relH1","relStress"];
labels = ["Relative displacement L^2 error","Relative displacement H^1 error","Relative stress L^2 error"];
for b = 1:2
    for k = 1:3
        nexttile; hold on;
        for m = 1:3
            t = summary(summary.backbone==backbones(b) & summary.selector==selectors(m),:);
            if m==2, style='--s'; else, style='-o'; end
            semilogy(t.n,t.(metrics(k)),style,'Color',colors(m,:),'LineWidth',1.4);
        end
        set(gca,'YScale','log'); grid on; xlabel('EIM-selected poles n'); ylabel(labels(k));
        if b == 1, title('6 fixed analytic modes'); else, title('78 fixed analytic modes (P71/L6)'); end
        if b==1 && k==1, legend(selectors,'Location','best'); end
    end
end
sgtitle('Five-seed medians. Post-S-EIM and Standard EIM have identical PDE solutions.');
save_figure(fig,outputRoot,'plate_hole_convergence');
fig = figure('Visible','off','Color','w','Position',[30 30 1100 380]);
tiledlayout(1,2,'TileSpacing','compact');
for k = 1:2
    nexttile; hold on;
    for m = 1:3
        t = diagSummary(diagSummary.selector==selectors(m),:);
        if k == 1, y = t.lambdaTest; else, y = t.exchanges; end
        plot(t.n,y,'-o','Color',colors(m,:),'LineWidth',1.4);
    end
    grid on; xlabel('EIM-selected poles n');
    if k == 1, ylabel('Held-out Lebesgue constant'); legend(selectors,'Location','best');
    else, ylabel('Point exchanges (Stage: cumulative)'); end
end
save_figure(fig,outputRoot,'plate_hole_interpolation_stability');
% Use the historically recorded seed, not a seed selected for its error.
S = load(fullfile(outputRoot,sprintf('seed_%d.mat',seeds(1))),'solutions','pair');
t = linspace(-cfg.L,cfg.L,201); [x,y] = meshgrid(t,t);
keep = hypot(x,y)>cfg.r+2e-4; pts = [x(keep),y(keep)]; z = pts(:,1)+1i*pts(:,2);
r = eval_plate_hole_p3_reference_at_points(ref,pts,mat);
r.szz = mat.nu*(r.sxx+r.syy);
r.vonMises = sqrt(max(0,.5*((r.sxx-r.syy).^2+(r.syy-r.szz).^2+ ...
    (r.szz-r.sxx).^2)+3*r.sxy.^2));
for backbone = backbones
    a = S.solutions([S.solutions.backbone]==backbone & [S.solutions.selector]=="Standard EIM");
    b = S.solutions([S.solutions.backbone]==backbone & [S.solutions.selector]=="Stage-S-EIM");
    u = plate_hole_eval_fields(z,a.q,a.coeff,mat);
    v = plate_hole_eval_fields(z,b.q,b.coeff,mat);
    displayFields = ["sxx","syy","sxy","vonMises"];
    fig = figure('Visible','off','Color','w','Position',[15 15 1550 1050]);
    tiledlayout(4,5,'TileSpacing','compact','Padding','compact');
    for j = 1:4
        f = displayFields(j); rv = r.(f); uv = u.(f); vv = v.(f);
        lim = [min([rv;uv;vv]),max([rv;uv;vv])];
        data = {rv,uv,vv,abs(uv-rv),abs(vv-rv)};
        names = ["AFEM","Standard / Post-S-EIM","Stage-S-EIM","|Standard - AFEM|","|Stage - AFEM|"];
        errCap = max(quantile([data{4};data{5}],.995),eps);
        for k = 1:5
            nexttile; image_field(x,y,keep,data{k});
            if k<=3, clim(lim); else, clim([0 errCap]); end
            colorbar; title(f+": "+names(k),'Interpreter','none');
        end
    end
    sgtitle(sprintf('%s, seed %d, n=%d. Error colours capped at joint 99.5th percentile.', ...
        backbone,seeds(1),max(nList)),'Interpreter','none');
    save_figure(fig,outputRoot,'plate_hole_stress_'+backbone);
    ru = hypot(r.ux,r.uy); uu = hypot(u.ux,u.uy); vu = hypot(v.ux,v.uy);
    errU = hypot(u.ux-r.ux,u.uy-r.uy); errV = hypot(v.ux-r.ux,v.uy-r.uy);
    fig = figure('Visible','off','Color','w','Position',[30 30 1200 600]);
    tiledlayout(2,3,'TileSpacing','compact');
    values = {ru,uu,vu,errU,errV,errU};
    names = ["AFEM displacement magnitude","Standard / Post-S-EIM displacement", ...
        "Stage-S-EIM displacement","Standard displacement error","Stage displacement error"];
    for k = 1:5
        nexttile; image_field(x,y,keep,values{k}); colorbar; title(names(k));
        if k<=3, clim([0 max([ru;uu;vu])]); else, clim([0 max([errU;errV])]); end
    end
    nexttile; triplot(ref.geom.elem,ref.geom.node(:,1),ref.geom.node(:,2),'Color',[.3 .3 .3]);
    axis equal tight; title(sprintf('P3-AFEM: %d DOFs',2*size(ref.p3Node,1)));
    save_figure(fig,outputRoot,'plate_hole_displacement_'+backbone);
end
fig = figure('Visible','off','Color','w','Position',[30 30 1000 390]);
tiledlayout(1,2,'TileSpacing','compact'); th = ref.geom.boundary.holeTheta;
zh = (cfg.r+cfg.hoopOffset)*exp(1i*th);
rh = ref.hole.sxx.*sin(th).^2+ref.hole.syy.*cos(th).^2-2*ref.hole.sxy.*sin(th).*cos(th);
for b = 1:2
    nexttile; plot(th*180/pi,rh,'k-','LineWidth',1.8); hold on;
    for method = ["Standard EIM","Stage-S-EIM"]
        a = S.solutions([S.solutions.backbone]==backbones(b) & [S.solutions.selector]==method);
        f = plate_hole_eval_fields(zh,a.q,a.coeff,mat);
        h = f.sxx.*sin(th).^2+f.syy.*cos(th).^2-2*f.sxy.*sin(th).*cos(th);
        plot(th*180/pi,h,'LineWidth',1.4);
    end
    xlabel('Hole angle (degrees)'); ylabel('Hoop stress'); grid on;
    title(backbones(b),'Interpreter','none'); legend('P3-AFEM','Standard / Post','Stage','Location','best');
end
save_figure(fig,outputRoot,'plate_hole_hoop_stress');
save(fullfile(outputRoot,'display_fields.mat'),'x','y','keep','r','u','v','seeds','nList','-v7.3');
disp(summary(summary.n==max(nList),:));
disp(diagSummary(diagSummary.n==max(nList),:));
end

function image_field(x,y,keep,values)
Z = NaN(size(x)); Z(keep) = values;
imagesc(x(1,:),y(:,1),Z,'AlphaData',double(keep));
set(gca,'YDir','normal','Color','w'); axis equal tight;
colormap(parula(256)); xlabel('x'); ylabel('y');
end

function save_figure(fig,folder,name)
name = string(name);
exportgraphics(fig,fullfile(folder,name+'.png'),'Resolution',180);
exportgraphics(fig,fullfile(folder,name+'.pdf'),'ContentType','vector');
print(fig,fullfile(folder,name+'.eps'),'-depsc','-painters'); close(fig);
end
