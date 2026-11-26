import argparse
import json
import re
from pathlib import Path

def read_metrics(path: Path):
    with open(path, 'r') as f:
        return json.load(f)

def parse_width(run_dir: Path):
    """Extract kernel width from a run dir name like sweep_drift_lapl_002_<date>."""
    parts = run_dir.name.split('_')
    for i, part in enumerate(parts):
        if i + 1 < len(parts) and re.fullmatch(r'\d{4}-\d{2}-\d{2}', parts[i + 1]) and part.isdigit():
            return f'0.{part[1:]}'
    return run_dir.name

def f1_score(metric):
    p, r = metric.get('precision'), metric.get('recall')
    if not p or not r or (p + r) == 0:
        return float('nan')
    return 2 * p * r / (p + r)

def find_best_metrics(run_dir: Path, write: bool = True):
    metrics = {}
    for path in run_dir.glob('results_*.json'):
        metrics[path.stem] = read_metrics(path)

    if not metrics:
        return

    best_fid = float('inf')
    best_cfg = None
    for name, metric in metrics.items():
        if metric['fid'] < best_fid:
            best_fid = metric['fid']
            best_cfg = name
    width = parse_width(run_dir)
    f1 = f1_score(metrics[best_cfg])
    line = f'- {width}: Best FID={best_fid:.4f}, F1={f1:.4f} (config: {best_cfg})'
    if write:
        with open(run_dir / 'best_metrics.json', 'w') as f:
            best_metrics = metrics[best_cfg]
            best_metrics['best_cfg'] = best_cfg
            json.dump(best_metrics, f, indent=4)
    try:
        sort_key = float(width)
    except ValueError:
        sort_key = float('inf')
    return sort_key, line

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('runs', type=Path)
    parser.add_argument('--single', action='store_true', help='Only find best metrics for a single run directory')
    args = parser.parse_args()

    if args.single:
        result = find_best_metrics(args.runs)
        if result:
            print(result[1], flush=True)
    else:
        results = []
        for run_dir in args.runs.glob('*/'):
            if run_dir.is_dir() and (run_dir / 'params_ema').exists():
                result = find_best_metrics(run_dir)
                if result:
                    results.append(result)
        for _, line in sorted(results):
            print(line, flush=True)
        

if __name__ == "__main__":
    main()