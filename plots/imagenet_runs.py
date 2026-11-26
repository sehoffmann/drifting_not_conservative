"""
Shared helpers for reading the ImageNet width/CFG sweep archive.

Archive path is overridable via $IMAGENET_ARCHIVE.
"""
import os
import json
from pathlib import Path

import pandas as pd

ARCHIVE = Path(os.environ.get(
    'IMAGENET_ARCHIVE',
    '/path/to/imagenet_archive',
))

# width-sweep dir -> objective key used throughout base.py
DIR2OBJ = {
    'width_sweep_rbf':        'rbf',
    'width_sweep_laplsharp':  'lapl_sharp',
    'width_sweep_drift_rbf':  'drift_rbf',
    'width_sweep_drift_lapl': 'drift_lapl',
    'width_sweep_naive_rbf':  'naive_drift_rbf',
    'width_sweep_naive_lapl': 'naive_drift_lapl',
}

# canonical line / legend order shared across figures
ORDER = ['lapl_sharp', 'rbf', 'drift_lapl', 'drift_rbf', 'naive_drift_lapl', 'naive_drift_rbf']


def parse_sigma(run_name):
    """Kernel width from a run dir name: the digit token is sigma with the
    decimal point dropped (002 -> 0.02, 01 -> 0.1, 10 -> 1.0, 20 -> 2.0)."""
    digits = next((t for t in run_name.split('_') if t.isdigit()), None)
    if digits is None:
        return None
    return float(digits[0] + '.' + digits[1:]) if len(digits) > 1 else float(digits)


def best_fid(run_dir):
    """Best FID-50k over the CFG sweep for one run.

    Prefers the precomputed ``best_metrics.json`` (written by
    imagenet/slurm/collect_metrics.py); falls back to the min over the
    per-cfg ``results_*cfg.json`` files."""
    bm = run_dir / 'best_metrics.json'
    if bm.is_file():
        fid = json.loads(bm.read_text()).get('fid')
        if fid is not None:
            return float(fid)
    fids = [json.loads(p.read_text()).get('fid') for p in run_dir.glob('results_*cfg.json')]
    fids = [f for f in fids if f is not None]
    return min(fids) if fids else None


def load_sweep(archive=ARCHIVE):
    """Scan the archive -> DataFrame with columns objective, sigma, fid
    (one row per run, best FID over its CFG sweep)."""
    rows = []
    for dname, obj in DIR2OBJ.items():
        d = archive / dname
        if not d.is_dir():
            print(f'[warn] missing sweep dir: {d}')
            continue
        for run in sorted(d.iterdir()):
            if not run.is_dir():
                continue
            sigma = parse_sigma(run.name)
            fid = best_fid(run)
            if sigma is None or fid is None:
                print(f'[warn] skipping {run.name} (sigma={sigma}, fid={fid})')
                continue
            rows.append({'objective': obj, 'sigma': sigma, 'fid': fid})
    return pd.DataFrame(rows)


def best_run(objective_dir, max_sigma=0.4):
    """Run dir with the lowest best-FID (sigma <= max_sigma) under one
    width-sweep dir. Returns (best_fid, sigma, run_dir) or None."""
    best = None
    for run in sorted(objective_dir.iterdir()):
        if not run.is_dir():
            continue
        sigma = parse_sigma(run.name)
        if sigma is None or (max_sigma is not None and sigma > max_sigma):
            continue
        fid = best_fid(run)
        if fid is None:
            continue
        if best is None or fid < best[0]:
            best = (fid, sigma, run)
    return best


def best_cfg(run_dir):
    """CFG scale that minimizes FID for one run.

    Prefers ``best_metrics.json`` (its ``cfg_scale`` is the best-FID cfg); falls
    back to the argmin over the per-cfg ``results_*cfg.json`` files."""
    bm = run_dir / 'best_metrics.json'
    if bm.is_file():
        cfg = json.loads(bm.read_text()).get('cfg_scale')
        if cfg is not None:
            return float(cfg)
    best = None
    for p in run_dir.glob('results_*cfg.json'):
        d = json.loads(p.read_text())
        if 'fid' in d and 'cfg_scale' in d and (best is None or d['fid'] < best[0]):
            best = (d['fid'], float(d['cfg_scale']))
    return best[1] if best else None


def cfg_series(run_dir):
    """DataFrame (cfg, fid, is_mean, precision, recall) for one run, by cfg."""
    rows = []
    for p in sorted(run_dir.glob('results_*cfg.json')):
        d = json.loads(p.read_text())
        if 'fid' not in d or 'cfg_scale' not in d:
            continue
        rows.append({
            'cfg': float(d['cfg_scale']),
            'fid': float(d['fid']),
            'is_mean': float(d.get('isc_mean', float('nan'))),
            'precision': float(d.get('precision', float('nan'))),
            'recall': float(d.get('recall', float('nan'))),
        })
    return pd.DataFrame(sorted(rows, key=lambda r: r['cfg']))


def collect_cfg_series(archive=ARCHIVE, max_sigma=0.4):
    """obj -> (sigma, cfg_series DataFrame) for each objective's best-width run.

    'Best width' = lowest best-FID with sigma <= max_sigma, the same selection
    that drives fig4's bars."""
    out = {}
    for dname, obj in DIR2OBJ.items():
        d = archive / dname
        if not d.is_dir():
            print(f'[warn] missing sweep dir: {d}')
            continue
        picked = best_run(d, max_sigma=max_sigma)
        if picked is None:
            print(f'[warn] no runs for {obj} in {d}')
            continue
        fid, sigma, run = picked
        df = cfg_series(run)
        if df.empty:
            print(f'[warn] no results_*cfg.json for {obj} ({run.name})')
            continue
        out[obj] = (sigma, df)
        print(f'{obj:18s} sigma={sigma:<5} best-FID={fid:6.2f}  [{run.name}]')
    return out
