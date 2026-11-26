from pathlib import Path
import subprocess
import yaml
import argparse


CKPT_NAMES = {
    'mnist': 'checkpoints/step_12000.pt',
    'fashion': 'checkpoints/step_16000.pt',
}


def run_inference(ckpt_file):
    subprocess.run([
        'python', '-m', 'kscore.inference',
        str(ckpt_file),
    ], check=True)

def get_ckpt_file(ckpt_dir: Path) -> Path:
    with open(ckpt_dir / 'config.yaml') as f:
        config = yaml.safe_load(f)
    dataset = config['dataset']
    return ckpt_dir / CKPT_NAMES[dataset]

def get_results_file(ckpt_dir: Path) -> Path:
    return ckpt_dir / 'samples_0_50000.npz'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path, help='directories containing runs to evaluate')
    parser.add_argument('-s', '--shard', type=int)
    parser.add_argument('-w', '--workers', type=int, default=3)
    args = parser.parse_args()

    ckpt_dirs = [d for d in args.run_dir.iterdir() if d.is_dir()]
    if args.shard is not None:
        ckpt_dirs = [d for i, d in enumerate(ckpt_dirs) if i % args.workers == args.shard]
        print(f'Shard: {args.shard + 1}/{args.workers}, evaluating {len(ckpt_dirs)} runs', flush=True)

    for ckpt_dir in ckpt_dirs:
        ckpt_file = get_ckpt_file(ckpt_dir)
        if not ckpt_file.exists():
            print(f'Skipping {ckpt_dir.name}: Missing checkpoint', flush=True)
            continue

        results_file = get_results_file(ckpt_dir)
        if results_file.exists():
            print(f'Skipping {ckpt_dir.name}: Results already exist.', flush=True)
            continue

        print(f'Running inference for {ckpt_dir.name}...', flush=True)
        run_inference(ckpt_file)


if __name__ == "__main__":
    main()