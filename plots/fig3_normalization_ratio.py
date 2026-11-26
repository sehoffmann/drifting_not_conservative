import numpy as np
import matplotlib.pyplot as plt
from scipy.special import logsumexp

import base
from base import PT_GREY

plt.rcParams['figure.figsize'] = (5.5, 0.3 * 3.399186938124422)
plt.rcParams['text.latex.preamble'] = plt.rcParams['text.latex.preamble'] +r'\usepackage{xcolor}\newcommand{\blueV}{{\color{blue}\mathbf{V}_p^+}}'
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['figure.autolayout'] = False

np.random.seed(42)
n_data = 10000

# Mixture of 3 Gaussians with different weights, means, and stds
mix_weights = np.array([0.5, 0.15, 0.3])
mix_weights = mix_weights / mix_weights.sum()  # renormalize
mix_means = np.array([-1.0, 0.5, 1.8])
mix_stds = np.array([1.2, 0.22, 0.35])

# Sample from mixture
components = np.random.choice(len(mix_weights), size=n_data, p=mix_weights)
data_1d = np.array([np.random.normal(mix_means[c], mix_stds[c]) for c in components])

x_eval = np.linspace(-9, 9, 600)

# True mixture density
p_density = sum(
    w * np.exp(-0.5 * ((x_eval - mu) / s)**2) / (s * np.sqrt(2 * np.pi))
    for w, mu, s in zip(mix_weights, mix_means, mix_stds)
)

dists = np.abs(x_eval[:, None] - data_1d[None, :])  # (n_eval, n_data)
displacements = data_1d[None, :] - x_eval[:, None]    # (n_eval, n_data)
dists_sq = dists**2

sigma = 1.0

def matern_q3(t):
    return 1 + t + (2 / 5) * t**2 + t**3 / 15

def matern_q4(t):
    return 1 + t + (3 / 7) * t**2 + (2 / 21) * t**3 + t**4 / 105

fig, axes = plt.subplots(1, 4, sharey=True)

kernel_panels = [
    ("Gaussian", "Gaussian"),
    ("Matern72", r"Mat\'ern $7/2$"),
    ("Laplacian", "Laplacian"),
    ("Rational Quadratic", "Rational Quadratic"),
]

for ax, (kernel_name, kernel_title) in zip(axes, kernel_panels):
    if kernel_name == "Gaussian":
        log_k = -dists_sq / (2 * sigma**2)
    elif kernel_name == "Matern72":
        t = np.sqrt(7) * dists / sigma
        log_k = np.log(matern_q3(t)) - t
    elif kernel_name == "Laplacian":
        log_k = -dists / sigma
    else:  # Rational Quadratic (alpha=2)
        log_k = -2 * np.log(1 + dists_sq / sigma**2)

    # Numerically stable computation via logsumexp
    log_Z_p = logsumexp(log_k, axis=1) - np.log(n_data)

    # N_p = mean(k * displacement)
    log_k_max = log_k.max(axis=1, keepdims=True)
    k_stable = np.exp(log_k - log_k_max)
    N_p = (k_stable * displacements).mean(axis=1) * np.exp(log_k_max.squeeze())

    # Z_p^# depends on kernel
    if kernel_name == "Gaussian":
        # k^# = sigma^2 * k
        log_Z_p_sharp = log_Z_p + np.log(sigma**2)
    elif kernel_name == "Matern72":
        # k^# = sigma^2 Q_4(sqrt(7) r / sigma) exp(-sqrt(7) r / sigma)
        t = np.sqrt(7) * dists / sigma
        log_k_sharp = np.log(sigma**2) + np.log(matern_q4(t)) - t
        log_Z_p_sharp = logsumexp(log_k_sharp, axis=1) - np.log(n_data)
    elif kernel_name == "Laplacian":
        # k^# = sigma * (||x-y|| + sigma) * k
        log_sharp_factor = np.log(sigma * (dists + sigma))
        log_Z_p_sharp = logsumexp(log_k + log_sharp_factor, axis=1) - np.log(n_data)
    else:  # Rational Quadratic
        # k^# = (sigma^2/2) * (1 + r^2/sigma^2)^{-1} = (sigma^2/2) * k^{1/2}
        log_k_sharp = np.log(sigma**2 / 2) - np.log(1 + dists_sq / sigma**2)
        log_Z_p_sharp = logsumexp(log_k_sharp, axis=1) - np.log(n_data)

    V_drift = N_p / np.exp(log_Z_p)
    V_logkde = N_p / np.exp(log_Z_p_sharp)
    V_mmd = N_p

    # Per-kernel scaling
    mmd_scale = {
        "Gaussian": 2,
        "Matern72": 2,
        "Laplacian": 3 * 0.88,
        "Rational Quadratic": 5 * 0.9 * 0.85 * 0.9 * 0.90 * 0.95,
    }
    sharp_scale = {
        "Gaussian": 1.0,
        "Matern72": 1.0,
        "Laplacian": 1.65,
        "Rational Quadratic": 0.9 * 0.9 * 0.95 * 0.95 * 0.95,
    }
    V_mmd = V_mmd * mmd_scale[kernel_name]
    V_logkde = V_logkde * sharp_scale[kernel_name]

    ax.plot(x_eval, np.abs(V_drift), color="black", label=r"$\|\blueV^{\text{drift}}\|$", clip_on=True)
    ax.plot(x_eval, np.abs(V_logkde), label=r"$\|\blueV^{\#}\|$",
            clip_on=True, linestyle="--")
    ax.plot(x_eval, np.abs(V_mmd), label=r"$\|\blueV^{\text{MMD}}\|$",
            clip_on=True, linestyle=(0, (5, 2, 1, 2)))

    # Overlay density on twin axis
    ax_twin = ax.twinx()
    ax_twin.fill_between(x_eval, 2.0*p_density, alpha=1.0, color="#D2D2D2", label="Data density", zorder=0)
    ax_twin.set_ylim(0, p_density.max() * 2.5)
    ax_twin.set_yticks([])
    ax_twin.set_zorder(ax.get_zorder() - 1)
    ax.set_facecolor("none")

    ax.set_xlabel(r"$x$")
    ax.set_title(kernel_title)
    ax.set_xlim(x_eval[0], x_eval[-1])
    ax.set_ylim(0, 3)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_axisbelow(True)

axes[0].set_ylabel("Field Magnitude")

# Collect handles from first axis and its twin for shared legend below
handles_main, labels_main = axes[0].get_legend_handles_labels()
ax_twin_first = axes[0].get_shared_x_axes().get_siblings(axes[0])
# Get twin axis handles from the last plotted axis
for child in fig.get_axes():
    h, l = child.get_legend_handles_labels()
    for hi, li in zip(h, l):
        if li == "Data density" and li not in labels_main:
            handles_main.append(hi)
            labels_main.append(li)
            break

fig.legend(handles_main, labels_main, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.25))

# Save
fig.savefig("figures/normalization_ratio_v2.pdf", bbox_inches="tight")
fig.savefig("figures/normalization_ratio_v2.png", bbox_inches="tight")
