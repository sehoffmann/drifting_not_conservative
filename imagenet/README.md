# Drifting Fields are not Conservative -- ImageNet

Code for the ImageNet experiments in "Drifting Fields are not Conservative"
(NeurIPS 2026). This is a fork of the JAX codebase for "Generative Modeling via Drifting"
(https://github.com/lambertae/drifting, Deng et al. 2026).

## What we changed

- New log-KDE objective in `drift_loss.py`: `multiscale_log_kde_loss`. The
  original `drift_loss` is left untouched as a baseline.
- Cuda/Slurm port: fixes to checkpoint loading, device placement, and FSDP/HSDP
  sharding for multi-node NVIDIA GPU clusters.

Everything else (architecture, training loop, data pipeline, inference,
evaluation) is unchanged from upstream.


## Setup

Set your paths in `utils/env.py` (or the matching env vars):

- `IMAGENET_PATH` -- ImageNet root (with `train/` and `val/`)
- `IMAGENET_CACHE_PATH` -- VAE latent cache root
- `IMAGENET_FID_NPZ` -- ImageNet-256 FID reference stats
- `IMAGENET_PR_NPZ` -- precision/recall reference stats
- `HF_ROOT` -- local HuggingFace cache dir

Download FID/PR reference stats from: https://drive.google.com/drive/folders/1Tr_6PXF2WMYkSlCbbkP_0FRhEjAXx5gb

## Data

Download ImageNet into the usual `train/` and `val/` class-subdir layout, then
pre-encode it through the VAE before training:

```bash
uv run -m dataset.latent \
  --data-path /path/to/imagenet \
  --target-path /path/to/latent_cache \
  --local-batch-size 128 --num-workers 8 --pin-memory
```

This writes per-image `.pt` files to `<target-path>/{train,val}/`; then set
`IMAGENET_CACHE_PATH` to it.

## Training

The codebase uses one process per node and uses all GPUs on the node. Do
not launch one task per GPU.

To run the original multi-bandwidth ablation run from Deng et al.:

```bash
uv run main.py --gen --config configs/gen/latent_ablation_h200.yaml --workdir runs/my_run
```

The configs for the single-bandwidth sweeps experiments from the paper can be found in [configs/gen](configs/gen):
- `width_sweep_drift_lapl/`: Deng et al. objective with Laplace kernel.
- `width_sweep_drift_rbf/`: Deng et al. objective with Gauss kernel.
- `width_sweep_laplsharp/`: log-KDE objective with Laplace-# kernel.
- `width_sweep_rbf/`: log-KDE objective with Gauss-# kernel.
- `width_sweep_naive_lapl/`: Corrected drifting objective (naive drifting) with Laplace kernel.
- `width_sweep_naive_rbf/`: Corrected drifting objective (naive drifting) with Gauss kernel.

Each config trains for 30k steps and has been tuned for one 8x H200 node.

To submit a whole sweep, then collect the best FID across CFG values:

```bash
uv run python slurm/submit.py configs/gen/width_sweep_rbf/
uv run python slurm/collect_metrics.py runs/width_sweep_rbf/
```

The script submits `slurm/ablation_h200.sbatch` which must be adjusted to your HPC setup.

If you need to scale to a different node count: Adjust `hsdp_dim` (should be GPUs
per node), `train.positive_bank_size` / `train.negative_bank_size` and `train.push_per_step` in the run configs.


## Evaluation

To run inference with a single CFG: 

```bash
uv run python inference.py --init-from runs/my_run --cfg-scale 1.5 \
  --num-samples 50000 --eval-batch-size 256 --json-out results.json
```

Sweep across multiple CFG values:

```bash
bash slurm/cfg_sweep_small.sh                 # CFG in {1.0,1.5,2.0,2.5,3.0,3.5,4.0}
uv run python slurm/collect_metrics.py runs/width_sweep_laplsharp/   # whole sweep
```

## Cite as

```bibtex
@inproceedings{franz2026drifting,
    title     = {Drifting Fields are not Conservative},
    author    = {Leonard T. Franz and Sebastian Hoffmann and Tim Weiland and Bernhard Sch{\"o}lkopf and Georg Martius},
    booktitle = {Advances in Neural Information Processing Systems},
    volume    = {39},
    year      = {2026},
}
```