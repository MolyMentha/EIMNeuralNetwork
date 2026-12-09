"""Verify and report the full three-method interpolation experiment (no training).

Run: python supplementary/limited_eim_comparison/report.py
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
METHODS = ("standard", "stage", "limited")
LABEL = dict(standard="Standard EIM", stage="Stage-S-EIM", limited="Limited EIM")
STYLE = dict(standard=("#0072b2", "-", "o"), stage=("#d55e00", "--", "^"),
             limited=("#008665", "-.", "s"))
CASES = dict(bad=("Exponential counterexample", 30, (0,)),
             rational_fresh=("2D rational dictionary: fresh candidates", 50, tuple(range(1, 11))))
REQ = ("lambda_grid", "lambda_test", "test_rel_l2", "repro_max_abs", "offline_seconds",
       "score_entries_cum", "swaps_cum", "clipped_grid_cum")
AUX = ("diagnostic_seconds", "repro_new_abs", "candidate_count_cum",
       "candidate_projection_complex_macs_cum", "exchange_scan_entries_cum",
       "exchange_update_entries_cum", "chord_scan_entries_cum", "clipped_test_cum",
       "distinct_raw_atoms","dictionary_repro_max_abs","exchange_scans_cum")
KEY = ["case", "method", "seed", "n"]


def load(root):
    a = pd.read_csv(root / "bad" / "curves.csv").rename(columns={
        "score_count_cum": "candidate_count_cum", "limiter_rows_cum": "clipped_grid_cum"})
    a["score_entries_cum"] = 32*a.candidate_count_cum
    b = pd.read_csv(root / "rational" / "rational_metrics.csv")
    for df, expected in ((a, {"bad"}), (b, set(CASES) - {"bad"})):
        if df.columns.duplicated().any() or set(df.case) != expected:
            raise ValueError(f"Unexpected columns or cases: {list(df.columns)}, {set(df.case)}")
        for col in (*KEY, *REQ):
            if col not in df:
                raise ValueError(f"Missing column {col}")
        if df.duplicated(KEY).any() or not np.isfinite(df[list(REQ)]).all().all():
            raise ValueError("Duplicate rows or nonfinite required metrics")
        if (df[list(REQ)] < 0).any().any():
            raise ValueError("Unexpected negative error, norm, count or duration")
        for case in expected:
            _, nmax, seeds = CASES[case]
            observed = df.loc[df.case == case].set_index(KEY[1:]).index
            want = pd.MultiIndex.from_product([METHODS, seeds, range(1, nmax + 1)])
            if len(observed) != len(want) or len(want.difference(observed)):
                raise ValueError(f"Incomplete {case}: found {len(observed)}; missing {list(want.difference(observed)[:10])}")
        if (df.lambda_grid < 1 - 1e-8).any():
            raise ValueError("Grid Lebesgue factor below one; check node interpolation")
    return pd.concat([a, b], ignore_index=True).sort_values(KEY)


def summarize(d):
    cols = list(REQ) + [c for c in AUX if c in d]
    grouped = d.groupby(["case", "method", "n"], sort=True)[cols]
    summary = pd.concat({k: fun() for k, fun in {
        "median": grouped.median, "q25": lambda: grouped.quantile(.25),
        "q75": lambda: grouped.quantile(.75), "mean": grouped.mean,
        "sd": grouped.std, "min": grouped.min, "max": grouped.max}.items()}, axis=1)
    summary = summary.copy()
    summary.columns = [f"{c}_{k}" for k, c in summary.columns]
    summary["seeds"] = grouped.size()
    return summary.reset_index()


def draw(ax, s, case, metric, ylabel, log=False, symlog=False, guide=None):
    name, nmax, seeds = CASES[case]
    for i, method in enumerate(METHODS):
        x = s[(s.case == case) & (s.method == method)].sort_values("n")
        ranks = x.n.to_numpy()
        y = x[f"{metric}_median"].to_numpy()
        color, style, marker = STYLE[method]
        # Offset open symbols so coincident curves remain distinguishable.
        interval = 13 if nmax > 30 else 6
        ax.plot(ranks, y, color=color, ls=style, lw=1.5, marker=marker, mfc="white",
                ms=4, markevery=(i * 2, interval), label=LABEL[method], zorder=3)
        if len(seeds) > 1:
            ind = np.arange(6 + i * 2, len(ranks), 21)
            lo, hi = x[f"{metric}_q25"].to_numpy(), x[f"{metric}_q75"].to_numpy()
            ax.vlines(ranks[ind], lo[ind], hi[ind], color=color, lw=1., zorder=2)
    if guide is not None:
        ranks = np.arange(1, nmax+1)
        ax.plot(ranks, guide*ranks, color="0.35", ls=":", lw=1.15,
                label=r"$n$ (limiter bound)" if guide==1 else rf"$\tau n$, $\tau={guide:g}$")
    if log:
        ax.set_yscale("log")
    if symlog:
        # Keep exact zeros rather than replacing them by arbitrary positive values.
        ax.set_yscale("symlog", linthresh=1e-15, linscale=.65)
        values = s[s.case == case][f"{metric}_max"].dropna()
        positive = float(values.max())
        ticks = [0.] + [10.**p for p in range(-15, 13, 3) if 10.**p <= max(positive*2, 1e-15)]
        ax.yaxis.set_major_locator(FixedLocator(ticks))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: "0" if t == 0 else
                                                  rf"$10^{{{round(np.log10(t))}}}$"))
        ax.set_ylim(bottom=0, top=max(2e-15, positive*1.25))
    ax.set_xlim(1, nmax)
    ax.set_xticks(([1, 5, 10, 15, 20, 25, 30] if nmax == 30 else [1, 10, 20, 30, 40, 50]))
    ax.set_xlabel("Rank $n$")
    ax.set_ylabel(ylabel)
    ax.grid(which="major", linewidth=.45, color=".87")
    ax.set_axisbelow(True)


def save(fig, root, name):
    for fmt in ("eps", "png"):
        fig.savefig(root / f"{name}.{fmt}", dpi=190, format=fmt, facecolor="white", bbox_inches="tight")
    plt.close(fig)


def figure_set(s, root, taus):
    plt.rcParams.update({"font.family":"DejaVu Sans", "font.size":9,
                         "axes.titlesize":10, "ps.fonttype":42, "axes.linewidth":.7})
    for case, (title, _, seeds) in CASES.items():
        fig, ax = plt.subplots(1, 3, figsize=(11.1, 3.65))
        fig.subplots_adjust(bottom=.28, top=.80, left=.075, right=.985, wspace=.37)
        draw(ax[0], s, case, "lambda_grid", r"$\Lambda_n$ on design grid", log=True, guide=1.)
        draw(ax[1], s, case, "test_rel_l2", r"Test relative $L^2$ error", log=True)
        draw(ax[2], s, case, "repro_max_abs", r"Max. selected-atom defect", symlog=(case!="bad"))
        for a, t in zip(ax, ("(a) Interpolation stability", "(b) Held-out target", "(c) Reproduction on test set")):
            a.set_title(t)
        handles, labels = ax[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5,.012))
        fig.suptitle(title + ("  |  seed median; bars: interquartile range" if len(seeds)>1 else ""),
                     y=.98, fontsize=11)
        save(fig, root, case + "_curves")
    fig, axes = plt.subplots(3, len(CASES), figsize=(8.8, 8.5))
    fig.subplots_adjust(bottom=.098, top=.915, left=.089, right=.98, hspace=.65, wspace=.35)
    for j, (case, (title, _, _)) in enumerate(CASES.items()):
        draw(axes[0,j], s, case, "offline_seconds", "Offline seconds (cumul.)", log=True)
        draw(axes[1,j], s, case, "swaps_cum", "Accepted point exchanges")
        draw(axes[2,j], s, case, "clipped_grid_cum", "Limited grid rows (cumul.)")
        if s.loc[s.case==case,"clipped_grid_cum_max"].max()==0:
            axes[2,j].set_ylim(-.075,1)
            axes[2,j].set_yticks([0,1])
            axes[2,j].text(.48,.5,"No design-grid clipping\nin any run",transform=axes[2,j].transAxes,
                           va="center",ha="center",color="0.32")
        axes[0,j].set_title({"bad":"Exponential counterexample","rational_fresh":"2D: fresh candidates"}[case])
    handles, labs = axes[0,0].get_legend_handles_labels()
    fig.legend(handles, labs, frameon=False, ncol=3, loc="lower center")
    fig.suptitle("Offline construction cost and method-specific work", y=.988)
    save(fig, root, "offline_cost")
    # Separate held-out operator norms so they are not confused with the grid certificate.
    fig, axes = plt.subplots(1, len(CASES), figsize=(8.6, 3.55))
    fig.subplots_adjust(bottom=.27, top=.78, left=.075, right=.985, wspace=.35)
    for a, case in zip(axes, CASES):
        draw(a,s,case,"lambda_test",r"$\max_{x\in T}\sum_i |h_i(x)|$",log=True,guide=1.)
        a.set_title({"bad":"Exponential counterexample","rational_fresh":"2D: fresh candidates"}[case])
    handles, labs = axes[-1].get_legend_handles_labels()
    fig.legend(handles[:3], labs[:3], frameon=False, ncol=3, loc="lower center")
    fig.suptitle("Lebesgue functions on held-out points  |  dotted: limiter bound $n$",y=.98)
    save(fig, root, "heldout_lebesgue")


def number(x):
    if pd.isna(x):
        return "—"
    if x == 0:
        return "0"
    if abs(x) < .001 or abs(x) >= 1e6:
        return f"{x:.3e}"
    return f"{x:.4g}"


def write_report(d,s,e,root,taus):
    lines = ["# 标准 EIM、Stage-S-EIM 与局部限幅 EIM",
             "", "反例做到秩 30；二维有理插值用同一目标和配对种子 1–10，沿用既有实验的完整秩 1–50。"
             "下表是各算例最终秩的结果，二维报中位数；各秩的均值、样本标准差、四分位数和极值均见 summary.csv。"
             "横向比较须在同一算例、同一秩内进行。", "",
             "| 算例 | 方法 | 训练网格 Λ | 测试点 Λ | 测试相对 L² | 所选原子最大再现误差 | 离线秒 | 累计换点 | 累计限幅行 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("lambda_grid","lambda_test","test_rel_l2","repro_max_abs","offline_seconds",
            "swaps_cum","clipped_grid_cum")
    for case in CASES:
        group = e[e.case==case].set_index("method")
        for method in METHODS:
            vals = group.loc[method]
            lines.append("| " + " | ".join([case, LABEL[method], *[number(vals[k+"_median"]) for k in keys]])+" |")
    lines += ["", "## 这些指标回答什么问题", "",
        "- 训练网格上的 Lebesgue 函数最大值和独立测试点上的最大值分别记录。有限测试集不是连续域上确界的证明。"
        "逐阶点交换以 max|h_j|≤1.05 为停止条件，在训练网格给出 Λₙ≤1.05n。"
        "修正版则在每个查询点检查行绝对值和，并在超出 n 时沿插值更新方向逐点限幅，故 Λₙ≤n；二者不是同一个证书。",
        "- 再现误差是当前秩下所有已选原子在测试点上的最大绝对误差，不是目标函数误差，也不是只查最后一个原子。"
        "限幅后的插值算子不必再现原始已选原子的线性张成空间。图中保留机器计算所得的零；反例的再现误差用线性轴，"
        "二维算例的再现误差轴在 10⁻¹⁵ 附近线性、其余为对数。",
        "- 二维算例使用独立的 32,768 个测试点；未用测试误差选取原子、魔点或参数。"
        "每一步重新抽取候选，三法共用同一种子和秩的候选批次。既有算例中对同一空间作事后换点不是本轮比较的第四种方法。",
        "- 三种方法在有限反例上的字典为分段常数。留出点按区间分层，字典行类别与训练网格相同，"
        "两组离散 Lebesgue 常数理论上一致，不意味着在其他字典上也一致。",
        "", "## 成本与准确性", "",
        "成本图只用离线构造时间，不把测试诊断算进求解。不同算法的选点、换点、限幅及基更新工作并不相同，"
        "因此即使同一候选数也不代表相同浮点运算量。累计换点是接受的交换数，累计限幅行是每步触发阈值的训练行数之和（同一行可重复计数）。"
        "具体运行协议、并发与计时重复方式见对应子目录。", ""]
    for case in CASES:
        g = e[e.case==case].set_index("method")
        st, stage, lim = (g.loc[m] for m in METHODS)
        ratio = lambda a,b: number(a/b) if b else "—"
        lines += [f"- {case}，n={CASES[case][1]}：相对于标准 EIM 的端点中位数，"
                  f"Stage / Limited 的训练网格 Λ 比为 {ratio(stage.lambda_grid_median,st.lambda_grid_median)} / "
                  f"{ratio(lim.lambda_grid_median,st.lambda_grid_median)}；目标相对误差比为 "
                  f"{ratio(stage.test_rel_l2_median,st.test_rel_l2_median)} / {ratio(lim.test_rel_l2_median,st.test_rel_l2_median)}；"
                  f"离线计时比为 {ratio(stage.offline_seconds_median,st.offline_seconds_median)} / "
                  f"{ratio(lim.offline_seconds_median,st.offline_seconds_median)}。"
                  "这里用的是中位数之比，不是逐个种子比值的中位数。"]
    bad = d[(d.case=="bad") & (d.method=="limited")]
    transient = list(bad.loc[bad.repro_max_abs>1e-10,"n"])
    lines += ["",f"反例中限幅后的原始原子再现误差在秩 {transient} 超过 10⁻¹⁰，"
              f"峰值为 {number(bad.repro_max_abs.max())}，不能用最终秩的一行数值来判断整个构造都是投影。"
              f"标准 EIM 的网格 Λ₃₀={int(d[(d.case=='bad') & (d.method=='standard')].lambda_grid.max()):,}。"
              "新增测试目标为 1+0.5 sin(2πx)，并非原反例理论的一部分。"
              "该单个目标不是关于所有目标或二维有理字典的精度排序。"]
    last = bad.iloc[-1]
    lines += [f"限幅法在秩 30 只选到 {int(last.distinct_raw_atoms)} 个不同的原始列；允许重复选择是因为它"
              f"不再精确再现原始原子。其终点对已选列的再现误差为 {number(last.repro_max_abs)}，"
              f"对全部 30 个原始列则为 {number(last.dictionary_repro_max_abs)}。"]
    rat = d[d.case=="rational_fresh"]
    final = rat[rat.n==50]
    lim = final[final.method=="limited"]
    matched = final.pivot(index="seed",columns="method",values="test_rel_l2")
    lines += [f"二维 n=50 时 Stage 对标准 EIM 在 {int((matched.stage<matched.standard).sum())}/10 个配对种子"
              f"上降低目标误差。修正版在 {int((matched.limited<matched.standard).sum())}/10 个配对种子上降低"
              f"目标误差。全部阶段共 {int(lim.clipped_grid_cum.sum())} 次训练网格限幅；"
              f"但 {int((lim.clipped_test_cum>0).sum())}/10 个种子在独立测试点上发生过限幅，"
              f"每种子累计 {int(lim.clipped_test_cum.min())}–{int(lim.clipped_test_cum.max())} 次。"
              "因此即便训练节点和网格上的基函数与标准法一致，测试点的基函数也可能不同；"
              "逐点上界不是保证每个秩、每个点都优于标准 EIM 的比较定理。",
              "", "## 离线工作量分解", "",
              "二维 1,024 个训练点，逐轮 max(32,2n) 个配对候选。同一记数口径、每种方法达 n=50 的中位数：", "",
              "| 方法 | 候选个数 | 打分的点×候选条数 | 候选投影复乘加计数 | 换点检查条目 | 换点更新条目 | 限幅检查规模 |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    keys = ("candidate_count_cum","score_entries_cum","candidate_projection_complex_macs_cum",
            "exchange_scan_entries_cum","exchange_update_entries_cum","chord_scan_entries_cum")
    for meth in METHODS:
        block=final[final.method==meth]
        lines.append("| " + " | ".join([LABEL[meth], *[f"{block[k].median():,.0f}" for k in keys]]) + " |")
    lines += ["", "换点检查/更新条目分别按每次扫描/接受交换的矩阵形状记数；限幅检查规模按每步当前行矩阵大小记一次，"
              "不等于精确标量运算数或内存流量。不同列不是同一种单位，不能相加为 FLOP 总数。"
              "二维计时采用单线程 BLAS、多个种子分进程并发，故仅作本机运行描述，不宜仅凭不足一秒的差值宣称加速。"
              "反例计时预热后轮换顺序重复 21 次；其每种方法均检查 900 个候选（含重复考察）。",
              "", "## 文件", "",
              "- raw.csv：各算例、方法、种子与每个秩的原始记录；summary.csv：逐秩统计；endpoints.csv：最后一秩完整统计。"
              "repro_new_abs（若有）另行记录最新选中原子的再现误差。",
              "- bad_curves、rational_fresh_curves：训练网格 Lebesgue 常数、相对目标误差、"
              "全体所选原子再现误差三联图；heldout_lebesgue 是独立测试集 Lebesgue 函数图；offline_cost 是离线成本图。"
              "每图均有 EPS 和 PNG，二维曲线给中位数与稀疏标注的四分位区间，并非置信区间。", ""]
    timings = root/"isolated_timing.csv"
    if timings.exists():
        t = pd.read_csv(timings)
        assert not t.duplicated(["mode","seed","method","repeat"]).any()
        by_mode = {name: a for name,a in t.groupby("mode")}
        online = by_mode["online_new_points"]
        for row in online.itertuples():
            assert np.isclose(row.relative_l2, matched.loc[row.seed,row.method],rtol=1e-8)
        med = t.pivot_table(index="method",columns="mode",values="seconds",aggfunc="median")
        heads = ["## 隔离计时：构造与新点评价", "",
                 "二维 n=50，单进程、单 BLAS 线程，轮换方法顺序。离线构造用 10 个种子各重复 3 次，"
                 "在线用种子 1、一个目标、32,768 个新位置，各重复 3 次；下表为秒数中位数。"
                 "两列均不含计算误差、绘图或文件读写。在线不缓存新位置的基数矩阵。", "",
                 "| 方法 | 离线构造 | 新位置单目标预测 |","|---|---:|---:|"]
        for m in METHODS:
            heads += [f"| {LABEL[m]} | {med.loc[m,'offline']:.4f} | {med.loc[m,'online_new_points']:.4f} |"]
        heads += ["", "标准法与 Stage 法先由节点值解出原始有理基系数，再直接评价；"
                 "限幅法必须保证新位置的逐点上界，本实现重算各阶基数行及限幅。"
                 "因此“不换点”只节省部分离线工作，并非整体加速。若对同一批位置反复计算多个目标，"
                 "三法均可缓存基数行并摊销成本；这里不外推该场景的加速比。"
                 "计时原始值见 isolated_timing.csv，图见 isolated_cost.{eps,png}。",
                 "", "## 独立复核", "",
                 "两种历史基线共 160 个历史检查点；与原归档的测试 Λ 和相对 L² 偏差均小于 1.4×10⁻¹²（相对值）。"
                 "见 rational/rational_audit.json。另用独立评价器，仅由原极点、缩放和节点序列，"
                 "对种子 1、4 的 60 组秩–方法组合重新核对训练/测试 Λ、目标误差及原子再现误差。"
                 "见 independent_replay.csv。反例另外用精确分数运算核查，见 bad/diagnostics.json。", ""]
        j=lines.index("## 文件")
        lines[j:j]=heads
        fig, axes=plt.subplots(1,2,figsize=(8.6,3.35),layout="constrained")
        for ax,(mode,title) in zip(axes,[("offline","(a) Offline construction"),("online_new_points","(b) Prediction at new points")]):
            a=by_mode[mode]
            for i,m in enumerate(METHODS):
                vals=a.loc[a.method==m,"seconds"].to_numpy()
                v=float(np.median(vals))
                ax.bar(i,v,width=.6,color=STYLE[m][0])
                ax.text(i,v,f"{v:.3f}",ha="center",va="bottom",fontsize=10)
            ax.set_ylim(0,float(a.groupby("method").seconds.median().max())*1.22)
            ax.set_xticks(range(3),["Standard","Stage-S","Limited"]); ax.set_ylabel("Median seconds")
            ax.set_title(title); ax.spines[['right','top']].set_visible(False)
        for ext in ("eps","png"):
            fig.savefig(root/f"isolated_cost.{ext}",dpi=175,bbox_inches="tight")
        plt.close(fig)
    (root/"RESULTS_ZH.md").write_text("\n".join(lines),encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT/"results"/"limited_eim_comparison")
    p.add_argument("--tau-bad", type=float, default=1.05)
    p.add_argument("--tau-rational", type=float, default=1.05)
    args = p.parse_args()
    d=load(args.root)
    s=summarize(d)
    e=s[s.apply(lambda r: r.n==CASES[r["case"]][1],axis=1)].copy()
    tau={k:args.tau_bad if k=="bad" else args.tau_rational for k in CASES}
    for case in CASES:
        part = d[d.case==case]
        stage, lim = part[part.method=="stage"], part[part.method=="limited"]
        if (stage.lambda_grid>stage.n*tau[case]+1e-8).any() or any(
                (lim[k]>lim.n+1e-8).any() for k in ("lambda_grid","lambda_test")):
            raise ValueError(f"{case}: point exchange or limiter certificate failed")
    for df,name in ((d,"raw.csv"),(s,"summary.csv"),(e,"endpoints.csv")):
        df.to_csv(args.root/name,index=False,float_format="%.17g")
    figure_set(s,args.root,tau)
    write_report(d,s,e,args.root,tau)
    print(f"Verified {len(d)} raw rows, {len(s)} rank-summary rows, {len(e)} endpoint summaries.")


if __name__=="__main__":
    main()
