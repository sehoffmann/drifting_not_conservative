import math
import jax
import jax.numpy as jnp
from jax.scipy.special import logsumexp
from functools import partial
from einops import repeat


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def cdist(x, y, eps=1e-8):
    # [B, N, D] x [B, M, D] -> [B, N, M]
    xydot = jnp.einsum("bnd,bmd->bnm", x, y)
    xnorms = jnp.einsum("bnd,bnd->bn", x, x)
    ynorms = jnp.einsum("bmd,bmd->bm", y, y)
    sq_dist = xnorms[:, :, None] + ynorms[:, None, :] - 2 * xydot
    return jnp.sqrt(jnp.clip(sq_dist, a_min=eps))


def _default_weights(x):
    return jnp.ones_like(x[:, :, 0])


def _compute_scale(gen, targets, targets_w, S):
    dist = cdist(gen, targets)
    weighted_dist = dist * targets_w[:, None, :]
    scale = weighted_dist.mean() / targets_w.mean()
    scale_inputs = jnp.clip(scale / jnp.sqrt(S), a_min=1e-3)
    return dist, scale, scale_inputs


# ---------------------------------------------------------------------------
# Drift loss (original)
# ---------------------------------------------------------------------------

@partial(jax.jit, static_argnames=("R_list", "kernel_type"))
def drift_loss(
    gen,
    fixed_pos,
    fixed_neg=None,
    weight_gen=None,
    weight_pos=None,
    weight_neg=None,
    R_list=(0.02, 0.05, 0.2),
    kernel_type="lapl",
):
    '''
    Args:
        gen: [B, C_g, S]
        fixed_pos: [B, C_p, S]
        fixed_neg: [B, C_n, S] (optional, can be None)
        weight_gen: [B, C_g] (optional; if None: weight is 1)
        weight_pos: [B, C_p] (optional; if None: weight is 1)
        weight_neg: [B, C_n] (optional; if None: weight is 1)
        R_list: a list of R values to use for the kernel function
        kernel_type: "lapl" (base Laplacian, logit -d/sigma; the original/default,
            unchanged behavior) or "rbf" (Gaussian, logit -d^2/2 sigma^2). The
            bandwidth convention is IDENTICAL to `naive_drift_loss` and to
            `multiscale_log_kde_loss` (effective sigma = scale * R), so a given R
            means the same kernel width across the drift / naive / KDE variants.
    Returns:
        loss: [batch_size]
        (optional) info: a dict with entries:
            scale: the scale of the loss
            loss_R: the loss for each R value
    '''
    
    # 1. Defaults & Casting
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]
    
    if fixed_neg is None:
        fixed_neg = jnp.zeros_like(gen[:, :0, :])
    C_n = fixed_neg.shape[1]

    if weight_gen is None:
        weight_gen = _default_weights(gen)
    if weight_pos is None:
        weight_pos = _default_weights(fixed_pos)
    if weight_neg is None:
        weight_neg = _default_weights(fixed_neg)
    gen = gen.astype(jnp.float32)
    fixed_pos = fixed_pos.astype(jnp.float32)
    fixed_neg = fixed_neg.astype(jnp.float32)
    weight_gen = weight_gen.astype(jnp.float32)
    weight_pos = weight_pos.astype(jnp.float32)
    weight_neg = weight_neg.astype(jnp.float32)
    old_gen = jax.lax.stop_gradient(gen)
    targets = jnp.concatenate([old_gen, fixed_neg, fixed_pos], axis=1)
    targets_w = jnp.concatenate([weight_gen, weight_neg, weight_pos], axis=1)

    # 2. Core Logic (Wrapped for stop_gradient)
    def calculate_scaled_goal_and_factor(old_gen_in, targets_in, targets_w_in):
        info = {}
        dist, scale, scale_inputs = _compute_scale(old_gen_in, targets_in, targets_w_in, S)
        info["scale"] = scale

        old_gen_scaled = old_gen_in / scale_inputs
        targets_scaled = targets_in / scale_inputs
        dist_normed = dist / jnp.clip(scale, a_min=1e-3)
        
        # --- Masking ---
        mask_val = 100.0
        diag_mask = jnp.eye(C_g, dtype=jnp.float32)
        block_mask = jnp.pad(diag_mask, ((0, 0), (0, C_n + C_p))) 
        block_mask = jnp.expand_dims(block_mask, 0)
        dist_normed = dist_normed + block_mask * mask_val

        # --- Force Loop ---
        force_across_R = jnp.zeros_like(old_gen_scaled)
        
        for R in R_list:
            if kernel_type == "lapl":
                logits = -dist_normed / R
            elif kernel_type == "rbf":
                logits = -dist_normed ** 2 / (2 * R ** 2)
            else:
                raise ValueError(f"Unknown kernel_type: {kernel_type}")

            affinity = jax.nn.softmax(logits, axis=-1)
            aff_transpose = jax.nn.softmax(logits, axis=-2)
            affinity = jnp.sqrt(jnp.clip(affinity * aff_transpose, a_min=1e-6))

            affinity = affinity * targets_w_in[:, None, :]

            split_idx = C_g + C_n
            aff_neg = affinity[:, :, :split_idx]
            aff_pos = affinity[:, :, split_idx:]
            
            sum_pos = jnp.sum(aff_pos, axis=-1, keepdims=True)
            r_coeff_neg = -aff_neg * sum_pos 
            sum_neg = jnp.sum(aff_neg, axis=-1, keepdims=True)
            r_coeff_pos = aff_pos * sum_neg 
            
            R_coeff = jnp.concatenate([r_coeff_neg, r_coeff_pos], axis=2)

            total_force_R = jnp.einsum("biy,byx->bix", R_coeff, targets_scaled)

            total_coeffs = R_coeff.sum(axis=-1) # guaranteed to be 0, in no_repulsion case
            total_force_R = total_force_R - total_coeffs[..., None] * old_gen_scaled
            f_norm_val = (total_force_R ** 2).mean() # [B]

            info[f"loss_{R}"] = f_norm_val

            force_scale = jnp.sqrt(jnp.clip(f_norm_val, a_min=1e-8)) # normalize force of each temperature
            force_across_R = force_across_R + total_force_R / force_scale

        goal_scaled = old_gen_scaled + force_across_R
        
        return goal_scaled, scale_inputs, info

    # 3. Compute Goal (No Gradients)
    goal_scaled, scale_inputs, info = jax.lax.stop_gradient(
        calculate_scaled_goal_and_factor(old_gen, targets, targets_w)
    )
    gen_scaled = gen / scale_inputs
    diff = gen_scaled - goal_scaled
    loss = jnp.mean(diff ** 2, axis=(-1, -2))
    info = jax.tree.map(lambda x: x.mean(), info)

    return loss, info


# ---------------------------------------------------------------------------
# Naive drift loss (separable; "correct" un-normalized field)
# ---------------------------------------------------------------------------

def _weighted_softmax(logits, weights, axis=-1, eps=1e-20):
    """Numerically-stable weighted softmax: w_i e^{l_i} / sum_j w_j e^{l_j}.
    """
    safe_w = jnp.where(weights > 0, weights, 1.0)
    z = logits + jnp.where(weights > 0, jnp.log(safe_w), -jnp.inf)
    m = jnp.max(z, axis=axis, keepdims=True)
    m = jnp.where(jnp.isfinite(m), m, 0.0)  # guard a fully-masked row (should not occur)
    z = z - jax.lax.stop_gradient(m)
    a = jnp.exp(z)  # weight-0 entries -> exp(-inf) = 0 exactly
    return a / jnp.clip(jnp.sum(a, axis=axis, keepdims=True), a_min=eps)


def naive_drift_field_from_logits(logits, targets, weights, split_idx):
    """Naive drifting field V
    Args:
        logits:  [B, Q, split_idx + P]  kernel logits, query -> target (already
                 masked, e.g. gen self-similarity set to -inf via a large distance)
        targets: [B, split_idx + P, S]  target points, negative block first
        weights: [B, split_idx + P]     non-negative per-target weights
        split_idx: size of the negative (q) block; the positive (p) block follows
    Returns:
        V: [B, Q, S]
    """
    logits_neg = logits[:, :, :split_idx]
    logits_pos = logits[:, :, split_idx:]
    w_neg = weights[:, None, :split_idx]
    w_pos = weights[:, None, split_idx:]

    # Separate weighted softmax per block => naive (separable) field.
    A_neg = _weighted_softmax(logits_neg, w_neg, axis=-1)
    A_pos = _weighted_softmax(logits_pos, w_pos, axis=-1)

    neg = targets[:, :split_idx, :]
    pos = targets[:, split_idx:, :]
    drift_pos = jnp.einsum("bip,bps->bis", A_pos, pos)
    drift_neg = jnp.einsum("bin,bns->bis", A_neg, neg)
    return drift_pos - drift_neg


@partial(jax.jit, static_argnames=("R_list", "kernel_type"))
def naive_drift_loss(
    gen,
    fixed_pos,
    fixed_neg=None,
    weight_gen=None,
    weight_pos=None,
    weight_neg=None,
    R_list=(0.02, 0.05, 0.2),
    kernel_type="lapl",
):
    '''Naive drifting loss

    Args / Returns: same as `drift_loss`.

    kernel_type: "lapl" or "rbf" 
    '''

    # 1. Defaults & Casting (mirror drift_loss)
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]

    if fixed_neg is None:
        fixed_neg = jnp.zeros_like(gen[:, :0, :])
    C_n = fixed_neg.shape[1]

    if weight_gen is None:
        weight_gen = _default_weights(gen)
    if weight_pos is None:
        weight_pos = _default_weights(fixed_pos)
    if weight_neg is None:
        weight_neg = _default_weights(fixed_neg)
    gen = gen.astype(jnp.float32)
    fixed_pos = fixed_pos.astype(jnp.float32)
    fixed_neg = fixed_neg.astype(jnp.float32)
    weight_gen = weight_gen.astype(jnp.float32)
    weight_pos = weight_pos.astype(jnp.float32)
    weight_neg = weight_neg.astype(jnp.float32)
    old_gen = jax.lax.stop_gradient(gen)
    targets = jnp.concatenate([old_gen, fixed_neg, fixed_pos], axis=1)
    targets_w = jnp.concatenate([weight_gen, weight_neg, weight_pos], axis=1)

    # 2. Core Logic (Wrapped for stop_gradient)
    def calculate_scaled_goal_and_factor(old_gen_in, targets_in, targets_w_in):
        info = {}
        dist, scale, scale_inputs = _compute_scale(old_gen_in, targets_in, targets_w_in, S)
        info["scale"] = scale

        old_gen_scaled = old_gen_in / scale_inputs
        targets_scaled = targets_in / scale_inputs
        dist_normed = dist / jnp.clip(scale, a_min=1e-3)

        # --- Masking (exclude gen self-similarity on the q-side) ---
        mask_val = 100.0
        diag_mask = jnp.eye(C_g, dtype=jnp.float32)
        block_mask = jnp.pad(diag_mask, ((0, 0), (0, C_n + C_p)))
        block_mask = jnp.expand_dims(block_mask, 0)
        dist_normed = dist_normed + block_mask * mask_val

        # q-side (negative) block = [gen | neg]; p-side (positive) block = [pos].
        split_idx = C_g + C_n

        # --- Force Loop ---
        force_across_R = jnp.zeros_like(old_gen_scaled)

        for R in R_list:
            if kernel_type == "lapl":
                logits = -dist_normed / R
            elif kernel_type == "rbf":
                logits = -dist_normed ** 2 / (2 * R ** 2)
            else:
                raise ValueError(f"Unknown kernel_type: {kernel_type}")

            total_force_R = naive_drift_field_from_logits(
                logits, targets_scaled, targets_w_in, split_idx
            )

            f_norm_val = (total_force_R ** 2).mean()
            info[f"loss_{R}"] = f_norm_val

            force_scale = jnp.sqrt(jnp.clip(f_norm_val, a_min=1e-8))  # normalize force of each temperature
            force_across_R = force_across_R + total_force_R / force_scale

        goal_scaled = old_gen_scaled + force_across_R

        return goal_scaled, scale_inputs, info

    # 3. Compute Goal (No Gradients)
    goal_scaled, scale_inputs, info = jax.lax.stop_gradient(
        calculate_scaled_goal_and_factor(old_gen, targets, targets_w)
    )
    gen_scaled = gen / scale_inputs
    diff = gen_scaled - goal_scaled
    loss = jnp.mean(diff ** 2, axis=(-1, -2))
    info = jax.tree.map(lambda x: x.mean(), info)

    return loss, info


# ---------------------------------------------------------------------------
# KDE-KL loss
# ---------------------------------------------------------------------------

@jax.custom_vjp
def normalize_gradient(x):
    return x

def _normalize_gradient_fwd(x):
    return x, ()

def _normalize_gradient_bwd(_, g):
    norm = jnp.sqrt(jnp.mean(g ** 2) + 1e-8)
    return (g / norm,)

normalize_gradient.defvjp(_normalize_gradient_fwd, _normalize_gradient_bwd)


def log_kde(dist, weights, log_kernel_fn, exclude_diagonal=False):
    """Batched weighted KDE in log-space from precomputed distances.

    Weights are assumed to be pre-normalized (i.e. caller is responsible
    for dividing by the appropriate total).

    Args:
        dist:       [B, N, M]               precomputed distances from samples to eval_pts
        weights:    [B, N] or [B, N, M]     pre-normalized weights
        log_kernel_fn: (dist [B, N, M]) -> log-kernel [B, N, M]
    Returns:
        log_density: [B, M]
    """
    log_k = log_kernel_fn(dist)  # [B, N, M]

    if weights.ndim == 2:
        weights = weights[:, :, None]  # [B, N, 1]

    if exclude_diagonal:
        N = dist.shape[1]
        diag_mask = 1.0 - jnp.eye(N)  # [N, N]
        weights = weights * diag_mask[None, :, :]  # [B, N, M]

    return logsumexp(log_k, b=weights, axis=1)  # [B, M]


def _rbf_log_kernel(dist, scale):
    return -dist ** 2 / (2 * scale ** 2)


def _lapl_sharp_log_kernel(dist, scale):
    return jnp.log(scale) + jnp.log(dist + scale) - dist / scale


def log_kde_loss(gen_normed, pos_normed, neg_normed,
                 weight_gen, weight_pos, weight_neg, log_kernel):
    """KDE-KL divergence at a single kernel scale.

    Gradients flow only through gen_normed (via normalize_gradient).
    All other inputs are stop-gradiented internally.

    Returns:
        loss: [B]
    """
    N_gen = gen_normed.shape[1]

    weight_genneg = jnp.concatenate([weight_gen, weight_neg], axis=1)  # [B, C_g + C_n]
    weight_genneg = weight_genneg[:, :, None].repeat(N_gen, axis=-1)  # [B, C_g + C_n, C_g]

    # Mask out self-similarity in gen-gen KDE by zeroing out the diagonal entries.
    weight_genneg = weight_genneg.at[:, :N_gen, :].multiply(1.0 - jnp.eye(N_gen)[None, :, :])

    # Normalize weights, turns sum into an expectation.
    weight_pos_normed = weight_pos / weight_pos.sum(axis=1, keepdims=True)
    weight_genneg_normed = weight_genneg / weight_genneg.sum(axis=1, keepdims=True)

    # Calculate distances
    sg_pos = jax.lax.stop_gradient(pos_normed) # [B, C_p, S]
    sg_genneg = jax.lax.stop_gradient(jnp.concatenate([gen_normed, neg_normed], axis=1))  # [B, C_g + C_n, S]
    dist_pos_gen = cdist(sg_pos, gen_normed)  # [B, C_p, C_g]
    dist_genneg_gen = cdist(sg_genneg, gen_normed)   # [B, C_g + C_n, C_g]

    # Calculate log KDEs
    log_p = log_kde(dist_pos_gen, weight_pos_normed, log_kernel)  # [B, C_g]
    log_q = log_kde(dist_genneg_gen, weight_genneg_normed, log_kernel)  # [B, C_g]
    loss = (log_q - log_p).mean(axis=-1)  # [B]
    return loss


@partial(jax.jit, static_argnames=("R_list", "kernel_type"))
def multiscale_log_kde_loss(
    gen,
    fixed_pos,
    fixed_neg=None,
    weight_gen=None,
    weight_pos=None,
    weight_neg=None,
    R_list=(0.02, 0.05, 0.2),
    kernel_type="rbf",
):
    """Multi-scale KDE-KL loss with per-scale gradient normalization.

    Args:
        gen: [B, C_g, S]
        fixed_pos: [B, C_p, S]
        fixed_neg: [B, C_n, S] (optional)
        weight_gen: [B, C_g] (optional)
        weight_pos: [B, C_p] (optional)
        weight_neg: [B, C_n] (optional)
        R_list: kernel bandwidth(s), one KL computed per scale
        kernel_type: "rbf" or "lapl_sharp"
    Returns:
        loss: [B]
        info: dict of scalar metrics
    """
    B, C_g, S = gen.shape
    C_p = fixed_pos.shape[1]

    if fixed_neg is None:
        fixed_neg = jnp.zeros_like(gen[:, :0, :])
    C_n = fixed_neg.shape[1]

    if weight_gen is None:
        weight_gen = _default_weights(gen)
    if weight_pos is None:
        weight_pos = _default_weights(fixed_pos)
    if weight_neg is None:
        weight_neg = _default_weights(fixed_neg)

    gen = gen.astype(jnp.float32)
    fixed_pos = fixed_pos.astype(jnp.float32)
    fixed_neg = fixed_neg.astype(jnp.float32)
    weight_gen = weight_gen.astype(jnp.float32)
    weight_pos = weight_pos.astype(jnp.float32)
    weight_neg = weight_neg.astype(jnp.float32)

    # Scale computation (no gradients).
    targets = jnp.concatenate([gen, fixed_neg, fixed_pos], axis=1)
    targets_w = jnp.concatenate([weight_gen, weight_neg, weight_pos], axis=1)
    _, scale, scale_inputs = jax.lax.stop_gradient(
        _compute_scale(gen, targets, targets_w, S)
    )
    gen_normed = gen / scale_inputs
    sqrt_S = jnp.sqrt(S)

    if kernel_type == "rbf":
        make_kernel = _rbf_log_kernel
    elif kernel_type == "lapl_sharp":
        make_kernel = _lapl_sharp_log_kernel
    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    info = {"scale": scale}

    total_loss = jnp.zeros(B)

    for s in R_list:
        log_kernel = partial(make_kernel, scale=s * sqrt_S)
        gen_s = normalize_gradient(gen_normed)
        loss_s = log_kde_loss(
            gen_s, fixed_pos / scale_inputs, fixed_neg / scale_inputs,
            weight_gen, weight_pos, weight_neg, log_kernel,
        )
        total_loss = total_loss + loss_s

    info = jax.tree.map(lambda x: x.mean(), info)
    return total_loss, info