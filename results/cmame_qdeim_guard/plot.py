"""Six-selector width curves, combining unchanged archived and newly replayed rows."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
here=Path(__file__).resolve().parent
methods=['Standard EIM','Post-S-EIM','Stage-S-EIM','CPQR','Q-DEIM','Q-DEIM+guard']
colors=['#595959','#008357','#0068A8','#89778F','#CC6600','#822C63']
markers=['o','s','^','v','D','P']
labels=['Standard EIM','Post-S-EIM','Stage-S-EIM','Raw CPQR','Q-DEIM','Q-DEIM + safeguard']
new=pd.read_csv(here/'paired_metrics.csv')
for typ,path,cols,yl,stem in [
        ('rational','stabilized_eim_full/e1_e2_rational_metrics.csv',
          ['lambda_test','relative_l2'],[r'Held-out $\Lambda_n$',r'Relative $L^2$ error'],'rational_all_selectors'),
        ('noise','stabilized_eim_adversarial_noise/adversarial_noise_raw.csv',
          ['adversarial_gain','random_gain_q95'],['Worst-case gain','Random-phase gain (95th pct.)'],'noise_all_selectors')]:
    f=pd.concat([pd.read_csv(here.parent/path),new[(new.experiment==typ)&new.method.isin(methods[-2:])]])
    fig,axes=plt.subplots(1,2,figsize=(8.1,3.35))
    for m,c,k,label,ls in zip(methods,colors,markers,labels,['-','-','-','--','--','-.']):
        gp=f[f.method==m].groupby('n')
        assert all(gp.size()==10)
        for ax,col,desc in zip(axes,cols,yl):
            if typ=='noise':
                q25,q75=gp[col].quantile(.25),gp[col].quantile(.75)
                ax.fill_between(q25.index.to_numpy(),q25.to_numpy(),q75.to_numpy(),
                     facecolor=c,alpha=.11,linewidth=0,zorder=-2)
                ax.set_rasterization_zorder(-1)
            series=gp[col].median();ax.semilogy(series.index,series.values,color=c,marker=k,ms=4.3,
               label=label,lw=1.35,ls=ls,markerfacecolor='white',markeredgewidth=.85)
            ax.set(xlabel='Number of atoms and sensors $n$',ylabel=desc)
            ax.grid(color='#e4e4e4',which='major');ax.spines[['top','right']].set_visible(False)
    if typ=='noise':
        for ax in axes:ax.set_xticks([10,20,40,60,80])
    ticks=([2,4,8,12,20],[.08,.1,.2,.4,.8]) if typ=='rational' else ([4,8,16,32],[2,3,4,6,8])
    for ax,ts in zip(axes,ticks):
        ax.set_yticks(ts,labels=[f'{v:g}' for v in ts]);ax.yaxis.set_minor_formatter(NullFormatter())
    handles,text=axes[0].get_legend_handles_labels()
    fig.legend(handles,text,ncol=3,loc='upper center',frameon=False,fontsize=8,handlelength=2.5)
    fig.subplots_adjust(top=.78,bottom=.19,left=.095,right=.98,wspace=.30)
    for ext in ['pdf','eps','png']:
        fig.savefig(here/f'{stem}.{ext}',dpi=170 if ext=='png' else 300,bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
