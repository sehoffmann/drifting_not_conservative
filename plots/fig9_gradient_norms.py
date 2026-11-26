from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import base
from base import labels, colors, markers

OUT = Path('figures/grad_norms_v1.pdf')

SIGMA = [0.025, 0.1, 0.2, 0.5]
# Gradient-norm numbers produced by
# mnist_and_fashion/clipping/grad_clipping.py
GRAD = {'rbf': [2.0e4, 1.4e3, 3.6e2, 5.9e1],                 # ||g_theta||
        'naive_drift_rbf': [3.2e-2, 3.5e-2, 3.7e-2, 3.7e-2]}
CLIP = 2.0

plt.rcParams['figure.figsize'] = (5.5 * 0.62, 3.399186938124422 * 0.62)

fig, ax = plt.subplots()

for key in ['rbf', 'naive_drift_rbf']:
    ax.plot(SIGMA, GRAD[key], color=colors[key], marker=markers[key], alpha=0.9)

ax.axhline(CLIP, color='black', lw=0.6, ls=':')
ax.text(SIGMA[0], CLIP * 1.6, 'clipping threshold', ha='left', va='bottom', fontsize='x-small')

ax.set_xscale('log')
ax.set_yscale('log')
ax.set_ylim(1e-3, 1e6)
ax.set_xticks(SIGMA)
ax.set_xticklabels([f'{s:g}' for s in SIGMA])
ax.minorticks_off()
ax.set_xlabel('Kernel Width $\\sigma$')
ax.set_ylabel('$\\|\\nabla_\\theta \\mathcal{L}\\|$')

handles = [Line2D([], [], color=colors[k], marker=markers[k], label=labels[k])
           for k in ['rbf', 'naive_drift_rbf']]
ax.legend(handles=handles, loc='upper right', fontsize='x-small', handlelength=1.5)

plt.savefig(OUT, bbox_inches='tight')
print(f'Saved {OUT}')
