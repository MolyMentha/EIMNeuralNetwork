"""Plot the sealed Table-7 data; no training or numerical refits."""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/"results/nonlinear_width_sweep"
OUT=ROOT/"paper"
RANKS=(40,80,120,160,200)
METHODS=(("eim","EIM","#0072B2","o","-"),
         ("cauchynn_pinn_adam","CauchyNN","#008363","^","--"))


def read(p):
    with p.open(encoding="utf-8",newline="") as f:return list(csv.DictReader(f))


def main():
    assert json.loads((DATA/"completion.json").read_text())["complete_verified"]
    raw=read(DATA/"raw.csv")
    summary={(int(r["n"]),float(r["alpha"]),r["method"]):r for r in read(DATA/"summary.csv")}
    plt.rcParams.update({"font.family":"serif","font.serif":["STIXGeneral"],
                         "mathtext.fontset":"stix","font.size":10,"ps.fonttype":42})
    alpha_styles={1.:("o","-"),10.:("^","--"),50.:("s","-.")}
    fig,axes=plt.subplots(1,2,figsize=(9.0,3.9),sharex=True)
    for row,metric in enumerate(("relL2","relH1semi")):
        ax=axes[row]
        for method,label,color,_,_ in METHODS:
            for alpha,(marker,ls) in alpha_styles.items():
                values=[]; lower=[]; upper=[]
                for n in RANKS:
                    v=np.array([float(r[metric]) for r in raw
                                if (int(r["n"]),float(r["alpha"]),r["method"])==(n,alpha,method)])
                    assert len(v)==(1 if method=="eim" else 10)
                    lo,med,hi=np.quantile(v,(.25,.5,.75))
                    assert np.isclose(med,float(summary[n,alpha,method][metric+"_median"]),rtol=1e-13)
                    values.append(med);lower.append(lo);upper.append(hi)
                if method!="eim":
                    ax.vlines(RANKS,lower,upper,color=color,lw=.65,zorder=1)
                    ax.plot(RANKS,lower,ls="none",marker="_",ms=4,color=color)
                    ax.plot(RANKS,upper,ls="none",marker="_",ms=4,color=color)
                ax.plot(RANKS,values,color=color,marker=marker,ls=ls,lw=1.4,ms=4,
                        markerfacecolor="white")
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1]*1.8)
        ax.set_xticks(RANKS);ax.set_xlim(35,205)
        ax.grid(axis="y",color=".88",lw=.6)
        ax.set_axisbelow(True)
        handles=[Line2D([0],[0],color=color,lw=1.4,label=label)
                 for _,label,color,_,_ in METHODS]
        handles += [Line2D([0],[0],color=".25",marker=m,ls=ls,ms=4,
                          markerfacecolor="white",label=r"$\alpha="+str(int(a))+"$")
                    for a,(m,ls) in alpha_styles.items()]
        ax.legend(handles=handles,loc="upper right",ncol=1,fontsize=8.5,
                  framealpha=1,facecolor="white",edgecolor=".75",
                  fancybox=False,handlelength=2.2,columnspacing=1.)
        ax.set_xlabel("$n$")
        ax.set_ylabel(r"Relative $L^2$ error" if row==0 else r"Relative $H^1$ seminorm error")
    fig.subplots_adjust(left=.085,right=.985,bottom=.15,top=.97,wspace=.27)
    stem=OUT/"nonlinear_diffusion_error_curves"
    fig.savefig(stem.with_suffix(".eps"),bbox_inches="tight")
    fig.savefig(stem.with_suffix(".png"),dpi=180,bbox_inches="tight")
    fig.canvas.draw()
    for ax,name in zip(axes,("relative_l2","relative_h1")):
        box=ax.get_tightbbox(fig.canvas.get_renderer()).transformed(fig.dpi_scale_trans.inverted())
        fig.savefig(OUT/f"nonlinear_diffusion_{name}.eps",bbox_inches=box.expanded(1.025,1.04))
    plt.close(fig)
    print("Verified all 60 plotted medians; EIM and Adam-only CauchyNN; saved EPS/PNG.")


if __name__=="__main__":main()
