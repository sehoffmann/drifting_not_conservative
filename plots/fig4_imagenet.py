from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

import base
from base import labels, colors, markers
import imagenet_runs as ir

OUT = Path('figures') / 'FID_imagenet_v1.pdf'


sweep = ir.load_sweep()
sweep = sweep.loc[sweep['sigma'] <= 0.4]

DESIGN_RANGES = {
    'feature_encoder': (3.36, 11.05),   # Deng et al., Table 3
    'n_pos':           (8.46, 20.43),   # Deng et al., Table 2 (left)
    'cfg':             (8.60, 16.51),   # ours: CFG-alpha sweep of Drifting-Laplace (Deng objective), rerun 2026-11-04
}

GROUPS = [
    ('log-KDE',  [('rbf', True),              ('lapl_sharp', True)]),
    ('Naive',    [('naive_drift_rbf', True),  ('naive_drift_lapl', False)]),
    ('Drifting', [('drift_rbf', True),        ('drift_lapl', False)]),
]
RANGES = [
    ('feature_encoder', 'Feature enc.'),
    ('n_pos',           '$N_\\text{pos}$'),
    ('cfg',             'CFG $\\alpha$'),
]
SWEEP_ORDER = ir.ORDER

best = sweep.groupby('objective')['fid'].min()

plt.rcParams['figure.figsize'] = (5.5, 3.399186938124422 * 0.5)
plt.rcParams['hatch.linewidth'] = 0.5

fig, (ax_bar, ax_sweep) = plt.subplots(1, 2, width_ratios=[1.15, 1.0])

# --- Left: bars ---
bar_w = 0.8
x = 0.0
group_centers = []
for group, members in GROUPS:
    xs = []
    for loss_type, conservative in members:
        fid = best[loss_type]
        ax_bar.bar(
            x, fid, width=bar_w,
            color=colors[loss_type], alpha=0.9,
            hatch='////' if conservative else None,
            edgecolor='white', linewidth=0,
        )
        ax_bar.text(x, fid + 0.3, f'{fid:.2f}', ha='center', va='bottom', fontsize='xx-small')
        xs.append(x)
        x += 1.0
    group_centers.append(np.mean(xs))
    x += 0.4

# --- Left: design-choice ranges ---
x += 0.3
sep = x - 0.65
ax_bar.axvline(sep, color='0.5', lw=0.5, ls=':')
range_xs = []
for key, label in RANGES:
    lo, hi = DESIGN_RANGES[key]
    range_xs.append(x)
    if lo is not None and hi is not None:
        ax_bar.plot([x, x], [lo, hi], color='0.3', lw=0.9, solid_capstyle='butt')
        for y in (lo, hi):
            ax_bar.plot([x - 0.2, x + 0.2], [y, y], color='0.3', lw=0.9)
        ax_bar.text(x + 0.3, (lo + hi) / 2, label, rotation=90, ha='left', va='center', fontsize='x-small')
    x += 1.1

ax_bar.set_xticks(group_centers + [np.mean(range_xs)])
ax_bar.set_xticklabels([g for g, _ in GROUPS] + ['Other design\nchoices'])
ax_bar.tick_params(axis='x', length=0)
ax_bar.set_xlim(-0.7, x - 0.2)
ax_bar.set_ylim(0, 22)
ax_bar.set_ylabel('FID-50k')
ax_bar.set_title('Best FID per objective')

# --- Right: sigma sweep ---
for loss_type in SWEEP_ORDER:
    df = sweep.loc[sweep['objective'] == loss_type].sort_values('sigma')
    ax_sweep.plot(
        df['sigma'], df['fid'],
        label=labels[loss_type],
        marker=markers[loss_type],
        color=colors[loss_type],
        alpha=0.9,
    )
ax_sweep.set_yscale('log')
ax_sweep.set_ylim(7, 100)
ax_sweep.yaxis.set_minor_formatter(plt.NullFormatter())
ax_sweep.set_xlim(0, 0.41)
ax_sweep.set_xlabel('Kernel Width')
ax_sweep.set_ylabel('FID-50k')
ax_sweep.set_title('Kernel width ablation')

# --- Legend ---
handles, legend_labels = ax_sweep.get_legend_handles_labels()
handles.append(Patch(facecolor='0.6', hatch='////', edgecolor='white', linewidth=0))
legend_labels.append('Conservative')
handles.append(Patch(facecolor='0.6', edgecolor='white', linewidth=0))
legend_labels.append('Non-conservative')
fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.2),
           ncol=4, bbox_transform=fig.transFigure)

OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ('.pdf', '.png'):
    path = OUT.with_suffix(ext)
    plt.savefig(path, bbox_inches='tight')
    print(f'Saved {path}')
