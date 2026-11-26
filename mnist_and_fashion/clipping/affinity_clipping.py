"""
Affinity clipping in Deng et al.'s drifting field (Laplacian kernel).

The double normalisation takes the geometric mean of a row-softmax and a
column-softmax over the same logit matrix, flooring the product before the
square root:

    A = sqrt(clamp_min(A_row * A_col, eps))     # kscore/loss.py
    A = sqrt(clip(A_row * A_col, 1e-6))         # imagenet/drift_loss.py

Both softmaxes concentrate as sigma shrinks, so their product decays like
exp(-2 d / sigma) -- twice as fast as either factor -- while the floor stays a
fixed constant. The fraction of entries pushed below the floor therefore grows
as sigma falls; this script measures that fraction and the extra mass it adds.

Produces the numbers plotted in plots/fig10_weight_clipping.py.
Run: cd mnist_and_fashion && uv run python clipping/affinity_clipping.py
"""

import math
from pathlib import Path

import torch
from torchvision import datasets, transforms

REPO = Path(__file__).resolve().parents[1]      # mnist_and_fashion/

SIGMAS = [0.025, 0.05, 0.1, 0.2, 0.4]
EPS = {"MNIST code (1e-10)": 1e-10, "Deng ImageNet code (1e-6)": 1e-6}
N = 256
SEED = 0


def load(digit, n, seed):
    ds = datasets.MNIST(REPO / "data", train=True, download=False,
                        transform=transforms.ToTensor())
    idx = (ds.targets == digit).nonzero(as_tuple=True)[0]
    g = torch.Generator().manual_seed(seed)
    idx = idx[torch.randperm(len(idx), generator=g)[:n]]
    return ds.data[idx].float().div(255.0).reshape(n, -1)


def spacing(targets):
    d = torch.cdist(targets, targets)
    d.fill_diagonal_(float("inf"))
    return torch.topk(d, k=5, dim=-1, largest=False).values.mean()


def affinities(preds, targets, sigma):
    """Exactly DriftLaplLoss._compute_V up to the clamp, in float64."""
    n = preds.shape[0]
    dist_pos = torch.cdist(preds, targets)
    dist_neg = torch.cdist(preds, preds)
    dist_neg = dist_neg + torch.eye(n, dtype=preds.dtype) * 1e6
    logit = torch.cat([-dist_pos / sigma, -dist_neg / sigma], dim=1)
    return logit.softmax(dim=-1) * logit.softmax(dim=-2), logit


if __name__ == "__main__":
    targets = load(1, N, SEED)          # p = MNIST "1"  (data)
    preds = load(7, N, SEED + 1)        # q = MNIST "7"  (generations)
    s = spacing(targets)
    targets, preds = (targets / s).double(), (preds / s).double()

    prod0, _ = affinities(preds, targets, 1.0)
    n_entries = prod0.numel()
    n_diag = N                          # self-pairs, masked to -1e6 -> product 0

    print(f"p = MNIST '1', q = MNIST '7', N = {N} each -> affinity matrix "
          f"[{N}, {2*N}] = {n_entries} entries")
    print(f"({n_diag} of them are the masked self-pairs, whose true product is 0)\n")

    for label, eps in EPS.items():
        floor = eps ** 0.5
        print(f"--- clamp_min({eps:g}) -> affinity floor {floor:g}   [{label}] ---")
        print(f"{'sigma':>7} {'clipped':>9} {'% of all':>9} {'% off-diag':>11} "
              f"{'true mass':>11} {'floored mass':>13} {'inflation':>10} "
              f"{'unclipped/row':>14}")
        for sig in SIGMAS:
            prod, _ = affinities(preds, targets, sig)
            clipped = prod < eps
            A_true = prod.clamp_min(0).sqrt()
            A_used = prod.clamp_min(eps).sqrt()
            true_mass = A_true[clipped].sum().item()
            fake_mass = A_used[clipped].sum().item()
            total = A_used.sum().item()
            n_cl = clipped.sum().item()
            per_row = (~clipped).sum(dim=1).double().mean().item()
            print(f"{sig:>7} {n_cl:>9d} {100*n_cl/n_entries:>8.1f}% "
                  f"{100*(n_cl-n_diag)/(n_entries-n_diag):>10.1f}% "
                  f"{100*true_mass/total:>10.2f}% {100*fake_mass/total:>12.2f}% "
                  f"{fake_mass/max(true_mass,1e-300):>10.3g} {per_row:>14.1f}")
        print()

    # Where the clip bites, in distance units: entries are clipped once the pair
    # distance exceeds the nearest-neighbour distance by roughly (sigma/2)*log(1/eps).
    print("Predicted clip radius (excess distance over the row minimum), "
          "Delta d ~ (sigma/2) * log(1/eps):")
    for label, eps in EPS.items():
        print(f"  {label:>28}: " + "  ".join(
            f"sig={s}: {(s/2)*math.log(1/eps):.2f}" for s in SIGMAS))
