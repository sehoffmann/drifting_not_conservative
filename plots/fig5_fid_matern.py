from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import pandas as pd

import base
from base import labels, colors, markers

HERE = Path(__file__).parent
OUT = Path('figures/FID_matern_v1.pdf')

# Load results

results = pd.read_csv(HERE / 'data' / 'Matern' / 'matern_ladder.csv', comment='#')
ladder = results.loc[results['order'].notna()].sort_values('order')
naive = results.loc[results['loss_type'] == 'naive_drift_lapl'].iloc[0]

TICKLABELS = ['Laplace', '$\\nu{=}3/2$', '$\\nu{=}7/2$', 'Gauss']
LADDER_COLOR = 'C5'

# --- Plot ---

plt.rcParams['figure.figsize'] = (5.5, 3.399186938124422 * 0.4)
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['figure.autolayout'] = False

fig, axs = plt.subplots(1, 2, squeeze=False)

for ax, (dataset, title) in zip(axs[0], [('mnist', 'MNIST'), ('fmnist', 'Fashion-MNIST')]):
    x = ladder['order'].values
    mean = ladder[f'{dataset}_fid'].values
    std = ladder[f'{dataset}_fid_std'].values

    # log-KDE along the ladder: one marker per kernel, seed spread as shaded area (as in fid.py)
    ax.plot(x, mean, label='$\\text{log-KDE}$ (Mat\\\'ern$^\\#$ ladder)', marker='o',
            color=LADDER_COLOR, alpha=0.9)
    ax.fill_between(x, mean - std, mean + std, color=LADDER_COLOR, alpha=0.15)

    # non-conservative reference across the full width, thin like a gridline,
    # with its value marked on the y-axis (minor tick in the reference colour)
    ref = naive[f'{dataset}_fid']
    ax.axhline(ref, color=colors['naive_drift_lapl'], ls='--', lw=0.6, alpha=0.9,
               label=labels['naive_drift_lapl'])
    ax.yaxis.set_minor_locator(FixedLocator([ref]))
    ax.yaxis.set_minor_formatter(FixedFormatter([f'{ref:.2f}']))
    ax.tick_params(axis='y', which='minor', colors=colors['naive_drift_lapl'], labelsize='x-small')

    ax.set_title(title)
    ax.set_xticks(x)
    ax.set_xticklabels(TICKLABELS)
    ax.set_xlabel('Kernel (smoother $\\rightarrow$)')
    ax.set_xlim(-0.3, 3.3)

axs[0, 0].set_ylabel('FID-50k')

handles, legend_labels = axs[0, 0].get_legend_handles_labels()
# compact legend inside the MNIST panel (upper right is empty there)
axs[0, 0].legend(handles, ['log-KDE', legend_labels[1]], loc='upper right', fontsize='x-small',
                 frameon=False, handlelength=1.5)

plt.savefig(OUT, bbox_inches='tight')
print(f'Saved {OUT}')
