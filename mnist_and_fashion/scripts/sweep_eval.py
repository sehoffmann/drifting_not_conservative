from pathlib import Path
import subprocess
import argparse

REF_FILES = {
    'mnist': 'refs/ref_mnist_train0_50000.npz',
    'cifar10': 'refs/ref_cifar10_train0_50000.npz',
    'fashion': 'refs/ref_fashion_train0_50000.npz',
    'imagenet': 'refs/ref_imagenet_train0_50000.npz',
}

BLOCK_SIZES = {
    'mnist': 7,
    'cifar10': 8,
    'fashion': 7,
    'imagenet': 8,
}

def run_eval(ckpt_dir, ckpt_file):
    dataset = ckpt_dir.name.split('-')[0]
    ref_file = Path(REF_FILES[dataset])
    subprocess.run([
        'python', '-m', 'kscore.evaluator',
        str(ref_file),
        str(ckpt_file),
        '--out', str(ckpt_dir / 'metrics.json'),
    ], check=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run_dir', type=Path, help='directories containing runs to evaluate')
    parser.add_argument('-s', '--shard', type=int)
    parser.add_argument('-w', '--workers', type=int, default=3)
    args = parser.parse_args()

    ckpt_dirs = [d for d in args.run_dir.iterdir() if d.is_dir()]
    if args.shard is not None:
        ckpt_dirs = [d for i, d in enumerate(ckpt_dirs) if i % args.workers == args.shard]
        print(f'Shard: {args.shard+1}/{args.workers}')

    print(f'Found {len(ckpt_dirs)} runs to evaluate')

    for ckpt_dir in ckpt_dirs:
        results_file = ckpt_dir / 'samples_0_50000.npz'
        if not results_file.exists():
            print(f'Skipping {ckpt_dir.name}: No results yet')
            continue

        metrics_file = ckpt_dir / 'metrics.json'
        if metrics_file.exists():
            print(f'Skipping {ckpt_dir.name}: Metrics already exist')
            continue

        print(f'Running eval for {ckpt_dir.name}...', flush=True)
        run_eval(ckpt_dir, results_file)

if __name__ == "__main__":
    main()