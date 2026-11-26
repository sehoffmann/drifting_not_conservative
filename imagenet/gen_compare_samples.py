"""Generate decoded RGB samples from one or more checkpoints for qualitative
comparison plots.

Each run is sampled with the same class labels and the same RNG seed; with
``--per-class`` samples per class the labels are class-major
(``[c0,c0,...,c1,c1,...]``). Because the compared runs share an architecture,
the initial latent noise then matches across runs, so sample j of class c is the
same noise rendered by each model (apples-to-apples). ``--cfg-scales`` may be a
single value (broadcast) or one value per run.

Each run is written to ``<out-dir>/<name>.npz`` as:
    arr_0     -> uint8 (N, H, W, 3), N = len(classes) * per_class, class-major
    classes   -> int32 (len(classes),)
    per_class -> int
    cfg       -> float

Usage:
    uv run python gen_compare_samples.py \
        --runs /path/to/runA /path/to/runB /path/to/runC \
        --names lapl_sharp drift_lapl naive_drift_lapl \
        --classes 207,387,130,291,248,88 --per-class 6 \
        --cfg-scales 2.0 --seed 0 \
        --out-dir /abs/path/to/plots/figures/imagenet_classes
"""
from __future__ import annotations

import argparse
import gc
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from inference import _load_model
from utils.hsdp_util import set_global_mesh
from utils.logging import WandbLogger


#  1 goldfish, 90 lorikeet, 130 flamingo, 207 golden retriever, 248 husky,
#  279 arctic fox, 285 Egyptian cat, 291 lion, 323 monarch butterfly, 340 zebra,
#  387 red panda, 388 giant panda, 417 balloon, 437 lighthouse, 510 container ship,
#  817 sports car, 850 teddy bear, 933 cheeseburger, 949 strawberry, 980 volcano,
#  985 daisy, 282 tiger cat, 973 coral reef, 970 alp,
#  88 macaw, 145 king penguin, 292 tiger, 963 pizza, 483 castle, 950 orange.
DEFAULT_CLASSES = [1, 90, 130, 207, 248, 279, 285, 291, 323, 340,
                   387, 388, 417, 437, 510, 817, 850, 933, 949, 980,
                   985, 282, 973, 970,
                   88, 145, 292, 963, 483, 950]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True,
                    help="run workdirs (parent of params_ema/) or hf://<name>")
    ap.add_argument("--names", nargs="+", required=True,
                    help="output basename per run (must match --runs length)")
    ap.add_argument("--classes", type=str, default=None,
                    help="comma-separated ImageNet class ids (default: curated set)")
    ap.add_argument("--per-class", type=int, default=1,
                    help="samples generated per class (class-major in the output)")
    ap.add_argument("--cfg-scales", type=float, nargs="+", default=[2.0],
                    help="one value (broadcast to all runs) or one per run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--hsdp-dim", type=int, default=None)
    args = ap.parse_args()

    assert len(args.runs) == len(args.names), "--runs and --names must align"
    if len(args.cfg_scales) == 1:
        cfgs = args.cfg_scales * len(args.runs)
    elif len(args.cfg_scales) == len(args.runs):
        cfgs = args.cfg_scales
    else:
        ap.error("--cfg-scales must have 1 value or one per run")

    classes = [int(c) for c in args.classes.split(",")] if args.classes else DEFAULT_CLASSES
    # class-major labels: all samples of class 0, then class 1, ...
    labels_list = [c for c in classes for _ in range(args.per_class)]
    n = len(labels_list)

    hsdp = args.hsdp_dim or min(8, jax.local_device_count() * jax.process_count())
    set_global_mesh(hsdp)

    # Pad label batch to a multiple of device count for even sharding; trim after.
    ndev = jax.device_count()
    pad = (-n) % ndev
    labels = jnp.asarray(labels_list + labels_list[:pad], dtype=jnp.int32)
    dummy = jnp.zeros((labels.shape[0],), dtype=jnp.int32)  # unused image slot

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for run, name, cfg in zip(args.runs, args.names, cfgs):
        print(f"[gen] {name}: loading {run} (cfg={cfg:g})", flush=True)
        gen_step_fn, params, _ = _load_model(run)
        # Same seed for every run -> identical initial noise -> aligned content.
        rng = jax.random.PRNGKey(args.seed)
        samples = gen_step_fn((dummy, labels), params, rng, cfg_scale=cfg)
        samples = np.asarray(jax.device_get(samples))[:n]
        arr = WandbLogger._normalize_images(samples)  # (N, H, W, 3) uint8
        out = args.out_dir / f"{name}.npz"
        np.savez_compressed(out, arr_0=arr,
                            classes=np.asarray(classes, dtype=np.int32),
                            per_class=np.int32(args.per_class),
                            cfg=np.float32(cfg))
        print(f"[gen] {name}: saved {arr.shape} uint8 -> {out}", flush=True)
        del gen_step_fn, params, samples, arr
        gc.collect()


if __name__ == "__main__":
    main()
