"""
This script measures the drift-field and parameter-gradient norms across sigma
(and the clip effect) on a real DiT + MNIST batch, and produces the numbers in
plots/fig9_gradient_norms.py.

Run (CPU, ~1 min): cd mnist_and_fashion && uv run python clipping/grad_clipping.py
"""

import os
import sys
import math

import torch
import einops

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kscore.model import DiT_S_2
from kscore.loss import RbfKdeKlLoss, NaiveDriftRbf

SIGMAS = [0.025, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5]
CLIP_MAX_NORM = 2.0
CLASS = 0
B = 96
MNIST_DATA_ROOT = os.environ.get("MNIST_DATA_ROOT", "./data")  # expects MNIST/raw/ underneath

torch.manual_seed(0)


def load_targets(device):
    try:
        from torchvision.datasets import MNIST
        from torchvision import transforms
        tf = transforms.Compose([transforms.ToTensor(),
                                 transforms.Normalize([0.5], [0.5])])
        ds = MNIST(root=MNIST_DATA_ROOT, train=True, download=False, transform=tf)
        ys = ds.targets
        idx = (ys == CLASS).nonzero(as_tuple=True)[0][:B]
        imgs = torch.stack([ds[i][0] for i in idx.tolist()])  # (B,1,28,28) in [-1,1]
        src = "real MNIST (class 0)"
    except Exception as e:  # pragma: no cover - offline fallback
        print(f"[warn] MNIST load failed ({e!r}); using synthetic targets.")
        imgs = torch.randn(B, 1, 28, 28) * 0.5
        src = "synthetic N(0, 0.5)"
    targets = einops.rearrange(imgs, "b c h w -> b h w c").contiguous().to(device)
    return targets, src


def topk_norm_factor(targets, k=5):
    """Replicates LossFunction.update(norm_type='topk'): mean of the k nearest
    neighbour distances among targets. This is what σ is measured relative to."""
    flat = einops.rearrange(targets, "b h w c -> b (h w c)")
    dist = torch.cdist(flat, flat, p=2.0)
    dist.fill_diagonal_(float("inf"))
    nearest = torch.topk(dist, k=k, dim=-1, largest=False).values
    return nearest.mean()


def grads_for_loss(model, loss_module, noise, labels, targets):
    """One train step: forward the model, run the loss, backward.
    Returns (drift_field ∂L/∂preds flattened, full parameter gradient flattened)."""
    model.zero_grad(set_to_none=True)
    out = model(noise, labels)                                   # (B,1,28,28)
    preds = einops.rearrange(out, "b c h w -> b h w c").contiguous()  # matches sample_train
    preds.retain_grad()                                          # capture the drift field
    loss = loss_module(preds, targets)["loss"]
    loss.backward()
    drift = preds.grad.detach().reshape(-1).clone()
    pgrad = torch.cat([p.grad.detach().reshape(-1)
                       for p in model.parameters() if p.grad is not None])
    return drift, pgrad


def cosine(a, b):
    return torch.dot(a, b).item() / (a.norm().item() * b.norm().item() + 1e-30)


def print_latex(rows):
    def sci(x):
        m, e = f"{x:.1e}".split("e")
        return f"${m}\\times10^{{{int(e)}}}$"
    print("Latex")
    print(r"\begin{center}")
    print(r"\begin{tabular}{c cc cc}")
    print(r"\toprule")
    print(r"$\sigma$ & drift log-KDE & drift naive & param log-KDE & param naive \\")
    print(r"\midrule")
    for r in rows:
        print(f"{r['sigma']:.3f} & {sci(r['drift_norm_logkde'])} & {sci(r['drift_norm_naive'])} "
              f"& {sci(r['pgrad_norm_logkde'])} & {sci(r['pgrad_norm_naive'])} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")
    print(r"\end{center}")


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}\n")

    # Fixed model + inputs so every σ sees identical preds/targets.
    model = DiT_S_2(input_size=28, in_channels=1, num_classes=10).to(device)
    model.eval()  # deterministic forward (no label dropout) + loss.update() skipped
    for p in model.parameters():
        p.requires_grad_(True)

    targets, src = load_targets(device)
    labels = torch.full((B,), CLASS, dtype=torch.long, device=device)
    torch.manual_seed(1234)
    noise = torch.randn(B, 1, 28, 28, device=device)  # noise_scale = 1.0

    D = targets[0].numel()
    nf = topk_norm_factor(targets).to(device)
    print(f"targets: {src}   B={B}   D={D}   norm_factor(topk5)={nf.item():.4f}\n")

    # Two losses that are identical up to scale. detach=True matches training default
    # (`not args.no_detach`) and matches how the naive field detaches negatives.
    logkde = RbfKdeKlLoss(scale=1.0, p=2.0, detach=True).to(device).eval()
    naive = NaiveDriftRbf(scale=1.0, p=2.0).to(device).eval()
    for m in (logkde, naive):
        m.norm_factor.data.fill_(nf.item())  # fixed relative-width normalization

    rows = []
    for sigma in SIGMAS:
        logkde.scale = sigma
        naive.scale = sigma

        drift_logkde, pgrad_logkde = grads_for_loss(model, logkde, noise, labels, targets)
        drift_naive, pgrad_naive = grads_for_loss(model, naive, noise, labels, targets)

        rows.append(dict(
            sigma=sigma,
            # drift field (output space, ∂L/∂preds)
            drift_norm_logkde=drift_logkde.norm().item(),
            drift_norm_naive=drift_naive.norm().item(),
            drift_cos=cosine(drift_logkde, drift_naive),
            # parameter gradient (what clip_grad_norm_ acts on)
            pgrad_norm_logkde=pgrad_logkde.norm().item(),
            pgrad_norm_naive=pgrad_naive.norm().item(),
            pgrad_cos=cosine(pgrad_logkde, pgrad_naive),
        ))

    # report
    print("DRIFT FIELD")
    print(f"{'sigma':>7} | {'||g|| log-KDE':>14} | {'||g|| naive':>12} | {'cosine':>9}")
    for r in rows:
        print(f"{r['sigma']:>7.3f} | {r['drift_norm_logkde']:>14.4e} | {r['drift_norm_naive']:>12.4e} | "
              f"{r['drift_cos']:>9.6f}")

    print("\nPARAMETER GRADIENT")
    print(f"{'sigma':>7} | {'||g|| log-KDE':>13} | {'||g|| naive':>11} | {'cos':>10}")
    for r in rows:
        star_logkde = "*" if r['pgrad_norm_logkde'] > CLIP_MAX_NORM else " "
        star_naive = "*" if r['pgrad_norm_naive'] > CLIP_MAX_NORM else " "
        print(f"{r['sigma']:>7.3f} | {r['pgrad_norm_logkde']:>12.4e}{star_logkde} | {r['pgrad_norm_naive']:>10.4e}{star_naive} | "
              f"{r['pgrad_cos']:>10.6f}")

    print_latex(rows)


if __name__ == "__main__":
    main()
