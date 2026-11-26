import argparse
import yaml
import time
from pathlib import Path

import torch
import numpy as np
import dmlcloud as dml
from tqdm import tqdm

from . import util

_num_classes = {
    'mnist': 10,
    'cifar10': 10,
    'fashion': 10,
}

@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('checkpoint', type=Path, help='path to model checkpoint')
    parser.add_argument('--seed', default=0, type=int, help='random seed for sampling')
    parser.add_argument('-n', '--num-samples', default=50_000, type=int, help='number of samples to generate')
    parser.add_argument('--batch-size', default=1000, type=int)
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device('cuda')
    else:
        device = torch.device('cpu')

    if not args.checkpoint.is_file():
        raise ValueError(f'Checkpoint file {args.checkpoint} does not exist.')
    
    checkpoint_dir = args.checkpoint.parent.parent
    config_path = checkpoint_dir / 'config.yaml'
    if not config_path.is_file():
        raise ValueError(f'Config file {config_path} does not exist. Is this a valid checkpoint?')

    with open(config_path) as f:
        config = yaml.safe_load(f)

    if not args.batch_size % _num_classes[config['dataset']] == 0:
        raise ValueError(f'Batch size must be a multiple of the number of classes ({_num_classes[config["dataset"]]}).')

    print('Loading checkpoint from ', args.checkpoint)
    torch.manual_seed(args.seed)
    model = dml.obj_from_cfg(config['model']).eval().requires_grad_(False)
    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint['model_state'])
    model.to(device)

    rng = torch.Generator(device).manual_seed(args.seed)
    input_shape = config['input_shape']
    noise_scale = config['noise_scale']

    num_batch = (args.num_samples + args.batch_size - 1) // args.batch_size
    samples = []
    for _ in tqdm(range(num_batch), smoothing=0.02):
        noise = noise_scale * torch.randn((args.batch_size, *input_shape), generator=rng, device=device)
        labels = torch.arange(args.batch_size, device=device) % _num_classes[config['dataset']]
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=config['bfloat16']):
            sample = model(noise, labels)
        samples.append(util.to_rgb(sample))
    samples = np.concatenate(samples, axis=0)[:args.num_samples]

    ts = time.perf_counter()
    outfile = checkpoint_dir / f'samples_{args.seed}_{args.num_samples}.npz'
    np.savez(outfile, samples)
    print(f'Saved {len(samples)} samples in {time.perf_counter() - ts:.2f} seconds')


if __name__ == '__main__':
    main()