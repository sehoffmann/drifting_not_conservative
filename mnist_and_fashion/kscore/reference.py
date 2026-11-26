import argparse
import time

import torch
import numpy as np
import dmlcloud as dml
from tqdm import tqdm

from .datasets import get_dataset, ClassBatchSampler
from . import util


_num_classes = {
    'mnist': 10,
    'cifar10': 10,
    'fashion': 10,
}


def precalc(data: np.ndarray) -> np.ndarray:
    import tensorflow.compat.v1 as tf
    from .evaluator import Evaluator

    config = tf.ConfigProto(
        allow_soft_placement=True  # allows DecodeJpeg to run on CPU in Inception graph
    )
    config.gpu_options.allow_growth = True
    evaluator = Evaluator(tf.Session(config=config))

    acts_pooled, acts_spatial = evaluator.compute_activations(util.batched(data, 64))
    stats = evaluator.compute_statistics(acts_pooled)
    stats_spatial = evaluator.compute_statistics(acts_spatial)
    return stats, stats_spatial


def main():
    dml.init()

    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dataset', choices=['mnist', 'cifar10', 'fashion'], required=True)
    parser.add_argument('-n', '--num-samples', default=50_000, type=int, help='number of samples')
    parser.add_argument('-o', '--out', help='output file name')
    parser.add_argument('--val', action='store_true', help='use validation set instead of training set')
    parser.add_argument('--seed', default=0, type=int, help='random seed for sampling')
    parser.add_argument('--stratified', action='store_true', help='stratified sampling by class')
    parser.add_argument('--batch-size', default=1000, type=int)
    parser.add_argument('--no-stats', action='store_true', help='Pre-calculate features')
    
    args = parser.parse_args()

    train_ds, val_ds = get_dataset(args.dataset, seed=args.seed)
    ds = val_ds if args.val else train_ds

    if args.out is None:
        args.out = f'ref_{args.dataset}_{"val" if args.val else "train"}{args.seed}_{args.num_samples}.npz'

    print('Number of samples in dataset:', len(ds))

    if args.stratified:
        batch_sampler = ClassBatchSampler(
            ds, 
            batch_size=args.batch_size,
            classes_per_batch=_num_classes[args.dataset],
            seed=args.seed,
        )
    else:
        gen = torch.Generator().manual_seed(args.seed)
        sampler = torch.utils.data.RandomSampler(
            ds, generator=gen,
        )
        batch_sampler = torch.utils.data.BatchSampler(
            sampler,
            batch_size=args.batch_size,
            drop_last=False,
        )

    data_loader = torch.utils.data.DataLoader(
        ds,
        batch_sampler=batch_sampler,
        num_workers=4,
    )


    samples = []
    for x, _ in tqdm(data_loader, smoothing=0.02, total=(args.num_samples + args.batch_size - 1) // args.batch_size):
        samples.append(util.to_rgb(x))
        if len(samples) * x.shape[0] >= args.num_samples:
            break
    samples = np.concatenate(samples, axis=0)[:args.num_samples]

    if not args.no_stats:
        print('Pre-calculating feature statistics...')
        ts = time.perf_counter()
        stats, stats_spatial = precalc(samples)
        print(f'Pre-calculated feature statistics in {time.perf_counter() - ts:.2f} seconds')
    else:
        stats = stats_spatial = None

    ts = time.perf_counter()
    if not args.no_stats:
        np.savez_compressed(
            args.out, 
            samples, 
            mu=stats.mu,
            sigma=stats.sigma,
            mu_s=stats_spatial.mu,
            sigma_s=stats_spatial.sigma,
        )
    else:
        np.savez_compressed(args.out, samples)
    print(f'Saved {len(samples)} samples to {args.out} in {time.perf_counter() - ts:.2f} seconds')


if __name__ == '__main__':
    main()