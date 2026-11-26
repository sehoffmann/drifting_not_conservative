"""Global paths — set these for your cluster before running any script."""

from __future__ import annotations

import os

IMAGENET_PATH = os.environ.get("IMAGENET_PATH", "/path/to/imagenet")
IMAGENET_CACHE_PATH = os.environ.get("IMAGENET_CACHE_PATH", "/path/to/latent_cache")
IMAGENET_FID_NPZ = os.environ.get("IMAGENET_FID_NPZ", "/path/to/imagenet_256_fid_stats.npz")
IMAGENET_PR_NPZ = os.environ.get("IMAGENET_PR_NPZ", "/path/to/imagenet_val_prc_arr0.npz")

HF_REPO_ID = "Goodeat/drifting"
HF_ROOT = os.environ.get("HF_ROOT", "/path/to/hf_cache")
