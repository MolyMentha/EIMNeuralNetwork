"""Audit tabulated budgets/coverage and plot the full d=p=10 Poisson comparison.

Usage: python scripts/report_poisson10d_linear_stage.py --output results/poisson10d_linear_stage
This reporter never runs a selector or refits coefficients.
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
RANKS = (1, 2, 4, 8, 12, 16, 24, 32, 40, 60, 80, 100, 120, 160, 200, 240)
SEEDS = tuple(range(101, 111))
TARGETS = {"rational_mixture": "有理混合解", "sine_product": "正弦乘积解"}
METRICS = {"relL2": "L²", "relH1": "H¹"}
FACTORS = {"linear_A0p5": .5, "linear_A2": 2, "linear_A8": 8}
FIXED = {"tensor2": 2 ** 10, "tensor3": 3 ** 10}
METHODS = (*FIXED, *FACTORS)
LABEL = dict(tensor2="标准 EIM（固定 2¹⁰）", tensor3="标准 EIM（固定 3¹⁰）",
             **{m: f"Stage-S-EIM（A={a:g}）" for m, a in FACTORS.items()})


def must(ok, message):
    if not ok:
        raise ValueError(message)


def load_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def budget(method, k):
    return FIXED[method] if method in FIXED else int(np.ceil(FACTORS[method] * k))


def cumulative(method, n):
    return sum(budget(method, k) for k in range(1, n + 1))


def data_rows(out, fixed):
    assembled = load_csv(fixed)
    must(len(assembled) == len(FIXED) * len(RANKS) * len(TARGETS), "fixed row count")
    for m in FACTORS:
        for s in SEEDS:
            path = out / f"{m}_{s}_raw.csv"
            rows = load_csv(path)
            must(len(rows) == len(RANKS) * len(TARGETS), f"{path}: incomplete run")
            must(all(r["method"] == m and int(r["seed"]) == s for r in rows), str(path))
            trace = load_csv(out / f"{m}_{s}_steps.csv")
            must(len(trace) == RANKS[-1], f"{m}, {s}: incomplete stages")
            count = 0
            for k, step in enumerate(trace, 1):
                count += budget(m, k)
                must((step["method"], int(step["seed"]), int(step["n"]),
                      int(step["batch_size"]), int(step["cumulative_scores"])) ==
                     (m, s, k, budget(m, k), count), f"stage budget {m}, {s}, {k}")
                must(step["stage_checked"].lower() == "true" and
                     0 < float(step["hmax"]) <= 1.05 * (1 + 1.e-8),
                     f"stage stabilization {m}, {s}, {k}")
            assembled.extend(rows)
    seen = set()
    for r in assembled:
        m, s, n, t = r["method"], int(r["seed"]), int(r["n"]), r["target"]
        key = (m, s, n, t)
        must(m in METHODS and t in TARGETS and n in RANKS and
             s in ((0,) if m in FIXED else SEEDS) and key not in seen, f"invalid key: {key}")
        must(int(r["real_directions"]) == 2 * n and int(r["candidate_scores"]) == cumulative(m, n),
             f"endpoint budget or dimension: {key}")
        must(all(np.isfinite(float(r[k])) and float(r[k]) > 0 for k in METRICS),
             f"invalid normalized error: {key}")
        seen.add(key)
    must(len(seen) == (len(FIXED) + len(FACTORS) * len(SEEDS)) * len(RANKS) * len(TARGETS),
         "incomplete comparison")
    return assembled


def summarize(rows):
    by_seed = {(r["method"], r["target"], int(r["n"]), int(r["seed"])): r for r in rows}
    curves, pairs = {}, []
    for t, n in itertools.product(TARGETS, RANKS):
        samples = {}
        for m in METHODS:
            seeds = (0,) if m in FIXED else SEEDS
            stat = dict(method=m, A=FACTORS.get(m, ""), target=t, n=n, seeds=len(seeds),
                        candidates_at_stage=budget(m, n), cumulative_candidate_scores=cumulative(m, n))
            for metric in METRICS:
                v = np.array([float(by_seed[m, t, n, s][metric]) for s in seeds])
                lo, med, hi = np.quantile(v, (.25, .5, .75))
                stat.update({metric + "_median": med, metric + "_q25": lo if len(v)>1 else "",
                             metric + "_q75": hi if len(v)>1 else "", metric + "_mean": v.mean(),
                             metric + "_sd": v.std(ddof=1) if len(v)>1 else ""})
                samples[m, metric] = v
            curves[m, t, n] = stat
        if n == 1:
            # Grid normalization makes the first maximum a tie. The common
            # first candidate and tie rule give the same space, seed by seed.
            for metric in METRICS:
                for m in ("linear_A2", "linear_A8"):
                    np.testing.assert_allclose(samples[m, metric], samples["linear_A0p5", metric],
                                               rtol=2e-8, atol=1e-10)
        for small, big in itertools.combinations(FACTORS, 2):
            for metric in METRICS:
                x, y = samples[small, metric], samples[big, metric]
                close = np.isclose(x, y, rtol=1.e-12, atol=0)
                pairs.append(dict(target=t, n=n, metric=metric, smaller_A=FACTORS[small],
                                  larger_A=FACTORS[big], larger_over_smaller_median=np.median(y/x),
                                  larger_A_wins=int(np.count_nonzero((y < x) & ~close)),
                                  ties=int(np.count_nonzero(close)), pairs=len(x)))
    return curves, pairs


def draw(out, curves, manuscript=False, ranks=None):
    ranks = RANKS if ranks is None else tuple(ranks)
    # Opaque strokes/whiskers: PDF/EPS and PNG show the same interval.
    styles = {"tensor2": ("Fixed EIM: $2^{10}$", "#666666", "o", ":"),
              "tensor3": ("Fixed EIM: $3^{10}$", "#222222", "^", "--"),
              "linear_A0p5": ("Stage-S-EIM: $A=0.5$", "#0072B2", "s", "-"),
              "linear_A2": ("Stage-S-EIM: $A=2$", "#D55E00", "D", "-"),
              "linear_A8": ("Stage-S-EIM: $A=8$", "#008363", "v", "-")}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "ps.fonttype": 42, "mathtext.fontset": "dejavusans"})
    if manuscript:
        plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral"],
                             "mathtext.fontset": "stix",
                             "axes.spines.top": True, "axes.spines.right": True})
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.45), sharex=True)
        targets = ("rational_mixture",)
    else:
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True)
        targets = TARGETS
    for j, t in enumerate(targets):
        for i, metric in enumerate(METRICS):
            ax = axes[i] if manuscript else axes[i, j]
            for m, (label, color, marker, ls) in styles.items():
                stats = [curves[m, t, n] for n in ranks]
                q = lambda key: np.array([z[metric + "_" + key] for z in stats])
                if m in FACTORS:
                    ax.vlines(ranks, q("q25"), q("q75"), colors=color, linewidths=1.05, zorder=2)
                    for key in ("q25", "q75"):
                        ax.plot(ranks, q(key), linestyle="none", marker="_", color=color,
                                markersize=4, markeredgewidth=.8, zorder=2)
                ax.plot(ranks, q("median"), linestyle=ls, color=color, marker=marker,
                        markersize=3.8, markeredgewidth=1., markerfacecolor="white", linewidth=1.5,
                        label=label, zorder=3)
            ax.set_yscale("log")
            if manuscript:
                # Leave a clear lower-left pocket for the in-panel legend.
                ax.set_ylim(bottom=.03 if i == 0 else .045)
            # Use explicit numeric labels even if the sine errors span less than one decade.
            low, high = ax.get_ylim()
            ticks = sorted(x * 10. ** e for e in range(-9, 3) for x in (1,1.2,1.5,2,2.5,3,4,5,6,7,8,9)
                           if low < x * 10. ** e < high)
            chosen = []
            for x in ticks:
                if not chosen or np.log(x / chosen[-1]) >= .115 * np.log(high/low):
                    chosen.append(x)
            ax.yaxis.set_major_locator(FixedLocator(chosen))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
            ax.yaxis.set_minor_formatter(NullFormatter())
            ax.grid(axis="y", color=".89", linewidth=.65)
            ax.set_axisbelow(True)
            ax.set_xticks([min(ranks), 40, 80, 120, 160, 200, 240])
            ax.set_xlim(min(ranks)-4, max(ranks)+4)
            if j == 0:
                ax.set_ylabel("Relative $L^2$ error" if i == 0 else "Relative $H^1$ error")
            if manuscript:
                ax.set_xlabel("$n$")
            elif i == 0:
                ax.set_title(("Rational mixture", "Separable sine")[j], fontweight="medium")
            else:
                ax.set_xlabel("EIM iterations $n$ (complex atoms)")
    handles, labels = axes.flat[0].get_legend_handles_labels()
    if manuscript:
        for ax in axes:
            legend = ax.legend(handles, labels, loc="lower left", ncol=1,
                               frameon=True, fancybox=False, framealpha=1.,
                               facecolor="white", edgecolor=".75", fontsize=8,
                               handlelength=2.1, borderpad=.4, labelspacing=.22)
            legend.get_frame().set_linewidth(.6)
        fig.subplots_adjust(left=.085, right=.985, bottom=.16, top=.965, wspace=.28)
        stem = "poisson10d_linear_stage_mixture"
    else:
        fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(.5, .035), ncol=3, frameon=False,
                   columnspacing=1.8, handlelength=2.8, fontsize=9.6)
        fig.text(.5, .015, "Randomized: median and interquartile range across 10 paired seeds.   "
                 "Fixed: deterministic.", ha="center", fontsize=9)
        fig.subplots_adjust(left=.085, right=.985, bottom=.225, top=.94, wspace=.17, hspace=.19)
        stem = "poisson10d_linear_stage_errors"
    for fmt in ("eps", "png"):
        fig.savefig(out / f"{stem}.{fmt}", dpi=190, facecolor="white")
    plt.close(fig)


def report(out, curves, pairs):
    last = RANKS[-1]
    lines = ["# 十维 Poisson：线性重抽字典与固定字典标准 EIM", "",
             "在单位十维立方体上求解齐次 Dirichlet 问题 −Δu=f。"
             "两个右端分别由 64 个原子的有理混合精确解和十维正弦乘积精确解制造。"
             "各方法共享同一极点映射、边界因子和 1,024 个空间选点候选。选基不使用右端或精确解。"
             "在共同的 8,192 个拟合点用强形式最小二乘求系数，再用独立的 32,768 个测试点计算相对误差。"
             "H¹ 为完整范数，包含函数值和梯度，而非只取梯度半范数。", "",
             "横轴 n 是所选复原子数，对应 2n 个实方向。标准 EIM 每轮在同一张量字典上搜索，不做换点。"
             "随机化 Stage-S-EIM 每轮重新均匀采样 Nₖ=⌈Ak⌉ 个十维参数，没有最小批量下限；"
             "加入原子后检查点交换（τ=1.05）。同种子同一轮在不同 A 下共享随机序列前缀，不同轮次重抽。"
             "三个 A 使用相同十个种子：101–110。因归一化令第一轮全部同分，随机方法均取首个候选，"
             "故同一种子的三条随机曲线在 n=1 重合。", "",
             "![两种精确解的相对误差曲线](poisson10d_linear_stage_errors.png)", "",
             "点和连线是随机方法的种子中位数，竖线是第 25–75 百分位，不是置信区间；"
             "固定基线为确定性值。曲线在 16 个预定秩上评估，横轴共用，纵轴对数刻度。"
             " [矢量 EPS 图](poisson10d_linear_stage_errors.eps)。", "",
             f"## n={last}：相对误差", "",
             "随机方法列为中位数 [第 25, 75 百分位]。候选评分为每条轨迹的累计数，不是墙钟时间。", "",
             "| 方法 | 累计评分 | 有理混合 L² | 有理混合 H¹ | 正弦乘积 L² | 正弦乘积 H¹ |",
             "|---|---:|---:|---:|---:|---:|"]
    for m in METHODS:
        vals = []
        for t, metric in itertools.product(TARGETS, METRICS):
            z = curves[m, t, last]
            value = f"{z[metric+'_median']:.5f}"
            if m in FACTORS:
                value += f" [{z[metric+'_q25']:.5f}, {z[metric+'_q75']:.5f}]"
            vals.append(value)
        lines.append("| " + " | ".join([LABEL[m], f"{cumulative(m,last):,}", *vals]) + " |")
    lines += ["", "## 如何解读", ""]
    for t, name in TARGETS.items():
        parts = []
        for metric, norm in METRICS.items():
            get = lambda m, n: curves[m,t,n][metric+"_median"]
            best = min(FACTORS, key=lambda m: get(m, last))
            vs_fixed = get(best, last)/get("tensor3", last)
            ranks_better = sum(get(best,n) < get("tensor3",n) for n in RANKS)
            parts.append(f"{norm} 在三档随机预算中终点最低的是 A={FACTORS[best]:g}，"
                         f"相对固定 3¹⁰ 的误差比为 {vs_fixed:.3f}"
                         f"（该 A 在 {ranks_better}/{len(RANKS)} 个测量秩的中位数低于固定 3¹⁰）")
        lines.append(f"- {name}："+"；".join(parts)+"。")
    lines += ["", "### 选基诊断（不参与 PDE 系数拟合）", "",
              "以下 Lebesgue 常数仅在 1,024 个空间选点候选上计算；表中两项统计均为十个种子的中位数。",
              "", "| A | 末轮候选数 | 末轮网格 Lebesgue 常数 | 前 240 轮累计换点 |",
              "|---:|---:|---:|---:|"]
    for m, a in FACTORS.items():
        last_steps = [load_csv(out / f"{m}_{s}_steps.csv")[-1] for s in SEEDS]
        lam = np.median([float(z["lambda_grid"]) for z in last_steps])
        swaps = np.median([int(z["cumulative_swaps"]) for z in last_steps])
        lines.append(f"| {a:g} | {budget(m, last):,} | {lam:.2f} | {swaps:g} |")
    lines += ["", "固定秩和种子下，增大 A 的效果可由配对误差比直接检查。"
              "以下对照预先固定为 A=8 对 A=0.5，不按结果挑选方法。比值小于 1 时大批量较好。", "",
              "| 精确解 | 范数 | n=240 的配对误差比中位数 | A=8 误差更低的种子数 |",
              "|---|---|---:|---:|"]
    for z in pairs:
        if z["n"] == last and z["smaller_A"] == .5 and z["larger_A"] == 8:
            lines.append(f"| {TARGETS[z['target']]} | {METRICS[z['metric']]} | "
                         f"{z['larger_over_smaller_median']:.3f} | {z['larger_A_wins']}/{z['pairs']} |")
    lines += ["", "定理 3.5 给出的是固定参数维数下，解析字典在选点范数中最终空间逼近阶的高概率充分条件，"
              "不保证每一步逼近全局残差最大值，也不预测某个有限秩上的 PDE 误差。"
              "本实验实现了该重抽规则，测量的是最小二乘解在两个特定右端上的表现；"
              "它不能证明连续域指数、标定定理常数或给出某个 A 的普适最优性。"
              "固定字典与随机化方法还同时改变了是否换点，不能把它们的差异单独归因于稳定化。", "",
              "[逐种子逐秩的原始对照](comparison_raw.csv) 汇集五种配置；固定基线每个秩只有一个确定性结果。"
              " [全曲线统计](summary.csv) · [终点统计](endpoints.csv) · [逐秩配对统计](paired_budget.csv)。"]
    if (out/"quadrature_all_meta.json").is_file():
        validation = json.loads((out/"quadrature_all_meta.json").read_text(encoding="utf-8"))
        must(validation["no_refit"] and validation["random_paths"] == 30
             and validation["fixed_paths"] == 2, "incomplete endpoint refinement")
        lines += ["", "## 独立加密网格复核", "",
                  "保留所有 32 条路径在 n=240 的系数，不重新拟合，仅将测试点换成另一套独立扰动的"
                  " 65,536 个 Sobol 点（seed=99101）。主曲线和上表沿用预定的 32,768 点。", "",
                  "| 精确解 | 范数 | 五种方法的终点中位数排序是否保持 | 三档 A 排序保持的配对种子数 |",
                  "|---|---|---|---:|"]
        for t, metric in itertools.product(TARGETS, METRICS):
            st = validation["rankings"][f"{t}/{metric}"]
            lines.append(f"| {TARGETS[t]} | {METRICS[metric]} | "
                         f"{'是' if st['unchanged'] else '否'} | "
                         f"{st['seeds_with_unchanged_order_among_three_A']}/10 |")
        lines += ["", "[两套网格的终点统计](quadrature_all_summary.csv) · "
                  "[逐种子加密数据](quadrature_all_seeds.csv)。"]
    (out / "RESULTS_ZH.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def main(out, fixed):
    data = data_rows(out, fixed or out/"fixed/raw.csv")
    keys = ("method", "seed", "target", "n", "real_directions", "relL2", "relH1",
            "relH1semi", "fit_residual", "test_residual", "rank", "scaled_condition",
            "candidate_scores")
    save_csv(out / "comparison_raw.csv", [{key: row[key] for key in keys} for row in data])
    curves, pairs = summarize(data)
    save_csv(out / "summary.csv", list(curves.values()))
    save_csv(out / "endpoints.csv", [z for z in curves.values() if z["n"] == RANKS[-1]])
    save_csv(out / "paired_budget.csv", pairs)
    draw(out, curves)
    report(out, curves, pairs)
    print(f"{len(data)} full-run error records checked; saved plots and report to {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT/"results/poisson10d_linear_stage")
    parser.add_argument("--fixed", type=Path, help="override deterministic baseline CSV")
    parser.add_argument("--figure4-dir", type=Path,
                        help="only render the two-panel rational-mixture figure here")
    args = parser.parse_args()
    if args.figure4_dir is None:
        main(args.output, args.fixed)
    else:
        rows = data_rows(args.output, args.fixed or args.output/"fixed/raw.csv")
        curves, _ = summarize(rows)
        draw(args.figure4_dir, curves, manuscript=True)
        print(f"{len(rows)} full-run error records checked; wrote Figure 4 to {args.figure4_dir}")
