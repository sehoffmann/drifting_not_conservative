from pathlib import Path
import argparse
import json
import yaml


import pandas as pd


def read_metrics(ckpt_dir: Path) -> dict:
    if not ckpt_dir.is_dir():
        return None

    metrics_file = ckpt_dir / 'metrics.json'
    if not metrics_file.exists():
        print(f'Skipping {ckpt_dir.name}: Missing checkpoint')
        return None

    config_file = ckpt_dir / 'config.yaml'
    with open(config_file, 'r') as f:
        config = yaml.safe_load(f)
    
    dct = {
        'run': ckpt_dir.name,
        'dataset': config['dataset'],
        'loss_type': config['loss_type'],
        'kernel_width': config['kernel_width'],
        'p_norm': config['p_norm'],
        'detach': config['loss_fn'].get('detach', False),
    }

    with open(metrics_file, 'r') as f:
        metrics = json.load(f)

    dct.update({
        'is': metrics.get('is', None),
        'fid': metrics.get('fid', None),
        'sfid': metrics.get('sfid', None),
        'precision': metrics.get('precision', None),
        'recall': metrics.get('recall', None),
        'vs': metrics.get('vs', None),
    })
    return dct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-o', '--out', help='output file name', default='results_summary.csv')
    parser.add_argument('run_dirs', nargs='+', help='directories containing runs to summarize')
    args = parser.parse_args()
   
    results = []
    for run_dir in args.run_dirs:
        run_dir = Path(run_dir)
        for ckpt_dir in run_dir.iterdir():
            dct = read_metrics(ckpt_dir)
            if dct is not None:
                results.append(dct)
    
    df = pd.DataFrame(results)
    df.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()