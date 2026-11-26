"""Per-class qualitative comparison of the three Laplace objectives.

One figure per class; within it, one row per objective (log-KDE / Drifting /
Naive, Laplace kernel) and PER_CLASS samples across. Checkpoints are selected by
imagenet_runs (best-sigma run per objective, sigma <= 0.4 -- the same machinery
as figs 4-6); each objective is sampled at its own best-FID cfg. Because the runs
share an architecture and seed, column j is the same noise rendered by each
objective, so you can read quality down each column.

Samples (uint8) are produced on GPU by imagenet/gen_compare_samples.py into
figures/imagenet_classes/<objective>.npz. Styling comes from base.py (usetex).
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

import base
from base import labels
import imagenet_runs as ir

# tight packing: trim the space constrained_layout leaves between elements
# (but keep enough that titles don't collide).
plt.rcParams['figure.constrained_layout.h_pad'] = 0.02
plt.rcParams['figure.constrained_layout.w_pad'] = 0.02
plt.rcParams['figure.constrained_layout.hspace'] = 0.0
plt.rcParams['figure.constrained_layout.wspace'] = 0.0

# log-KDE, Naive, Drifting -- Laplace kernel, in display order (top -> bottom).
OBJECTIVES = ['lapl_sharp', 'naive_drift_lapl', 'drift_lapl']
OBJ2DIR = {obj: d for d, obj in ir.DIR2OBJ.items()}

SAMPLES_DIR = Path('figures/imagenet_classes')
PER_CLASS = 6          # samples (columns) shown per objective
GAP = 4                # white pixels between cells

# Curated, recognizable classes -> one figure file each.
CLASSES = [
    (207, 'Golden retriever'),
    (387, 'Red panda'),
    (130, 'Flamingo'),
    (291, 'Lion'),
    (248, 'Husky'),
    (88,  'Macaw'),
]


def resolve_objectives():
    """obj -> dict(sigma, cfg, run, fid) via the shared checkpoint machinery."""
    info = {}
    for obj in OBJECTIVES:
        picked = ir.best_run(ir.ARCHIVE / OBJ2DIR[obj], max_sigma=0.4)
        if picked is None:
            raise SystemExit(f'[imagenet_compare] no run found for {obj}')
        fid, sigma, run = picked
        info[obj] = dict(sigma=sigma, cfg=ir.best_cfg(run), run=run, fid=fid)
        print(f'{obj:18s} sigma={sigma:<5g} cfg={info[obj]["cfg"]:<4g} '
              f'best-FID={fid:6.2f}  [{run.name}]')
    return info


def gen_command(info):
    runs = ' \\\n           '.join(str(info[o]['run']) for o in OBJECTIVES)
    names = ' '.join(OBJECTIVES)
    cfgs = ' '.join(f'{info[o]["cfg"]:g}' for o in OBJECTIVES)
    classes = ','.join(str(c) for c, _ in CLASSES)
    return (
        'Generate the samples on GPU first:\n'
        '  cd ../imagenet && uv run python gen_compare_samples.py \\\n'
        f'    --runs {runs} \\\n'
        f'    --names {names} \\\n'
        f'    --classes {classes} --per-class {PER_CLASS} \\\n'
        f'    --cfg-scales {cfgs} --seed 0 \\\n'
        f'    --out-dir {SAMPLES_DIR.resolve()}'
    )


def load_samples(obj, info):
    p = SAMPLES_DIR / f'{obj}.npz'
    if not p.is_file():
        raise FileNotFoundError(f'missing {p}.\n{gen_command(info)}')
    d = np.load(p)
    return np.asarray(d['arr_0']), [int(c) for c in d['classes']], int(d['per_class'])


def tile(images, rows, cols, gap=GAP, bg=255):
    """Row-major tile of images into a (rows x cols) grid with white gaps."""
    n, h, w, c = images.shape
    H = rows * h + (rows - 1) * gap
    W = cols * w + (cols - 1) * gap
    canvas = np.full((H, W, c), bg, dtype=np.uint8)
    for idx in range(min(n, rows * cols)):
        r, cc = divmod(idx, cols)
        canvas[r * (h + gap):r * (h + gap) + h, cc * (w + gap):cc * (w + gap) + w] = images[idx]
    return canvas


def class_images(obj, cid, arr, classes_list, per_class):
    if cid not in classes_list:
        raise SystemExit(f'[imagenet_compare] class {cid} not in {obj}.npz '
                         f'(has {classes_list}); regenerate with it included.')
    k = classes_list.index(cid)
    ncol = min(PER_CLASS, per_class)
    return arr[k * per_class:k * per_class + ncol]


def slug(title):
    return title.lower().replace(' ', '_')


def main():
    info = resolve_objectives()
    samples = {obj: load_samples(obj, info) for obj in OBJECTIVES}  # raises w/ gen cmd

    out_dir = Path('figures')
    out_dir.mkdir(parents=True, exist_ok=True)

    for cid, title in CLASSES:
        fig, axs = plt.subplots(len(OBJECTIVES), 1, figsize=(5.5,  0.8 * 3.399186938124422))
        for ax, obj in zip(np.atleast_1d(axs), OBJECTIVES):
            arr, classes_list, per_class = samples[obj]
            imgs = class_images(obj, cid, arr, classes_list, per_class)
            strip = tile(imgs, 1, imgs.shape[0])
            ax.imshow(strip, interpolation='none', aspect='equal')
            s = info[obj]
            h, w = strip.shape[:2]
            # method label: white text in a translucent gray box, top-right corner
            ax.text(w - 6, 6, f'{labels[obj]} ($\\sigma={s["sigma"]:g}$)',
                    ha='right', va='top', color='white', fontsize='small',
                    bbox=dict(boxstyle='round,pad=0.3', facecolor='0.175',
                              edgecolor='none', alpha=0.65))
            ax.axis('off')
        fig.suptitle(f'{title} ({cid})', fontsize='medium')

        for ext in ('.pdf', '.png'):
            path = out_dir / f'class_{cid}_{slug(title)}{ext}'
            fig.savefig(path, bbox_inches='tight')
            print(f'Saved {path}')
        plt.close(fig)


if __name__ == '__main__':
    main()
