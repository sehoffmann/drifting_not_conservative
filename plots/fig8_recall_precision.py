from pathlib import Path

import matplotlib.pyplot as plt

import base
from base import labels, colors, markers
import imagenet_runs as ir

OUT = Path('figures') / 'recall_precision_vs_cfg_v1.pdf'

series = ir.collect_cfg_series()  # obj -> (sigma, cfg_series DataFrame)

# --- plot ------------------------------------------------------------------
plt.rcParams['figure.figsize'] = (5.5, 3.399186938124422 * 0.5)

fig, (ax_rec, ax_prec) = plt.subplots(1, 2)

for obj in ir.ORDER:
    if obj not in series:
        continue
    sigma, df = series[obj]
    label = f'{labels[obj]} ($\\sigma={sigma:g}$)'
    style = dict(label=label, marker=markers[obj], color=colors[obj], alpha=0.9)
    ax_rec.plot(df['cfg'], df['recall'], **style)
    ax_prec.plot(df['cfg'], df['precision'], **style)

for ax in (ax_rec, ax_prec):
    ax.set_xlabel('CFG scale')
    ax.grid(True, alpha=0.3, linewidth=0.5)
ax_rec.set_ylabel(r'Recall $\uparrow$')
ax_prec.set_ylabel(r'Precision $\uparrow$')

# --- shared legend below both panels (like fig4/fig5) ---
handles, legend_labels = ax_rec.get_legend_handles_labels()
fig.legend(handles, legend_labels, loc='lower center', bbox_to_anchor=(0.5, -0.28),
           ncol=3, bbox_transform=fig.transFigure)

OUT.parent.mkdir(parents=True, exist_ok=True)
for ext in ('.pdf', '.png'):
    path = OUT.with_suffix(ext)
    fig.savefig(path, bbox_inches='tight')
    print(f'Saved {path}')
