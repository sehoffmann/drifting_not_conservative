from pathlib import Path

import matplotlib.pyplot as plt

import base  # noqa: F401  (sets rcParams)

OUT = Path('figures/weight_clipping_v1.pdf')

SIGMA = [0.025, 0.05, 0.1, 0.2, 0.4]
# Weight-clipping numbers produced by
# mnist_and_fashion/clipping/affinity_clipping.py
PANELS = [
    ('Fraction of clipped weights', [0.996, 0.988, 0.952, 0.787, 0.362], (0, 1.05)),
    ('Clipped / unclipped weight mass', [1.99, 1.80, 1.58, 1.30, 1.05], (0.95, 2.05)),
    ('$\\cos(\\mathbf{V}_\\mathrm{clipped}, \\mathbf{V}_\\mathrm{exact})$', [0.09, 0.24, 0.46, 0.78, 0.99], (0, 1.05)),
]

plt.rcParams['figure.figsize'] = (5.5, 3.399186938124422 * 0.5)

fig, axes = plt.subplots(1, 3)

for ax, (title, values, ylim) in zip(axes, PANELS):
    ax.plot(SIGMA, values, color='black', marker='o')
    ax.set_title(title, fontsize='small')
    ax.set_xscale('log')
    ax.set_xticks(SIGMA)
    ax.set_xticklabels([f'{s:g}' for s in SIGMA])
    ax.minorticks_off()
    ax.set_xlabel('Kernel Width $\\sigma$')
    ax.set_ylim(*ylim)

plt.savefig(OUT, bbox_inches='tight')
print(f'Saved {OUT}')
