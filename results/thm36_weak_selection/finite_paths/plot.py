"""Plot end-to-end finite full-path hit rates with Wilson intervals."""
import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
with (HERE/'path_summary.csv').open(newline='', encoding='utf8') as f:
    raw = list(csv.DictReader(f))

fig, axs = plt.subplots(1, 2, figsize=(7, 3), layout='constrained', sharey=True)
k = max(int(r['rank']) for r in raw)
sty = {'standard': ('o', '-', '#005A92', 'Randomized EIM'),
       'stage': ('s', '--', '#B44400', 'Randomized Stage-S-EIM')}
for ax, theta in zip(axs, (0.8, 0.9)):
    for m, (marker, ls, color, label) in sty.items():
        z = [r for r in raw if int(r['rank'])==k and r['method']==m
             and float(r['theta'])==theta]
        x = np.array([int(r['budget']) for r in z])
        C = np.array([[float(r[q]) for q in ('hit_rate', 'ci95_lower', 'ci95_upper')]
                      for r in z])
        ax.errorbar(x, C[:, 0], yerr=np.maximum(0,np.stack(
            (C[:, 0]-C[:, 1], C[:, 2]-C[:, 0]))), marker=marker, ls=ls,
            color=color, capsize=3, label=label,
            markersize=7 if m=='stage' else 4,
            markerfacecolor='none' if m=='stage' else color)
    ax.set_xscale('log', base=2)
    ax.set_xticks(x, [str(i) for i in x], rotation=25)
    ax.set_ylim(-.045, 1.055)
    ax.set_title(rf'$\theta={theta:g}$; every step through rank {k}')
    ax.set_xlabel('Parameters drawn per step')
    ax.grid(color='#e8e8e8')
axs[0].set_ylabel('Full-path hit fraction')
axs[1].legend(loc='upper left', fontsize=8, framealpha=1.)
for ext in ('png', 'pdf', 'eps'):
    fig.savefig(HERE/f'finite_path_hits.{ext}', dpi=200)
plt.close(fig)
