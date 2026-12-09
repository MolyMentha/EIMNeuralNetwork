"""Make a two-annulus frozen-stage diagnostic plot from the audited summary."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

with (DATA / "summary.csv").open(newline="", encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

plt.rcParams.update({
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.labelsize": 9,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
})
fig, axes = plt.subplots(2, 2, figsize=(7.3, 4.7), sharex=True)
for i, (rank, ax) in enumerate(zip((8, 16, 32, 49), axes.flat)):
    for method, color, band, mark, ls, label in (
        ("ordinary", "#0375ab", "#dcecf4", "o", "-", "Ordinary points"),
        ("stabilized", "#bb571f", "#f5e6dc", "s", "--", "Stabilized points"),
    ):
        v = [r for r in rows if r["method"] == method and float(r["theta"]) == .8 and int(r["rank"]) == rank]
        x = [int(r["N"]) for r in v]
        z = lambda key: [100 * float(r[key]) for r in v]
        ax.fill_between(x, z("min_state_hit"), z("max_state_hit"), color=band, edgecolor="none", zorder=1)
        ax.plot(x, z("median_hit"), color=color, linestyle=ls, linewidth=1.45, marker=mark,
                markersize=4, label=label, markeredgewidth=.8, markerfacecolor="white")
    ax.set_title(f"Frozen prior rank {rank}", loc="left", fontsize=9.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks([1, 4, 8, 16, 32, 64, 128], labels=["1","4","8","16","32","64","128"])
    ax.grid(axis="y", color="#dddddd", linewidth=.6)
    ax.set_ylim(bottom=0)
    if i // 2 == 1:
        ax.set_xlabel("Candidates per batch")
    if i % 2 == 0:
        ax.set_ylabel("Conditional hit rate (%)")
fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
fig.subplots_adjust(left=.12, right=.98, top=.83, bottom=.125, hspace=.42, wspace=.25)
for typ in ["pdf", "png", "eps"]:
    fig.savefig(DATA / f"annulus_hits.{typ}", dpi=250)
