import numpy as np
import matplotlib.pyplot as plt 

import base

#1.1330623127081405
plt.rcParams['figure.figsize'] = (5.5, 0.35 * 3.399186938124422)
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['figure.autolayout'] = False

# --- Kernel functions (as functions of r = ||x-y||) ---
sigma = 1.0

# Gaussian: phi(r^2) = exp(-r^2 / 2sigma^2)
def gaussian_k(r):
    return np.exp(-r**2 / (2 * sigma**2))

def gaussian_sharp(r):
    return sigma**2 * gaussian_k(r)

def gaussian_flat(r):
    return (1 / sigma**2) * gaussian_k(r)

# Laplacian: phi(r^2) = exp(-r / sigma)  (where r = ||x-y||)
def laplacian_k(r):
    return np.exp(-r / sigma)

def laplacian_sharp(r):
    return sigma * (r + sigma) * laplacian_k(r)

def laplacian_flat(r):
    with np.errstate(divide="ignore", invalid="ignore"):
        result = laplacian_k(r) / (sigma * r)
        result[r == 0] = np.nan
        return result

# Matern 7/2: Q_3(c r) exp(-c r), c = sqrt(7) / sigma
def matern_q2(t):
    return 1 + t + t**2 / 3

def matern_q3(t):
    return 1 + t + (2 / 5) * t**2 + t**3 / 15

def matern_q4(t):
    return 1 + t + (3 / 7) * t**2 + (2 / 21) * t**3 + t**4 / 105

def matern72_k(r):
    t = np.sqrt(7) * r / sigma
    return matern_q3(t) * np.exp(-t)

def matern72_sharp(r):
    t = np.sqrt(7) * r / sigma
    return sigma**2 * matern_q4(t) * np.exp(-t)

def matern72_flat(r):
    t = np.sqrt(7) * r / sigma
    return (7 / (5 * sigma**2)) * matern_q2(t) * np.exp(-t)

# Rational Quadratic alpha=2: phi(r^2) = (1 + r^2/sigma^2)^{-2}
def rq_k(r):
    return (1 + r**2 / sigma**2) ** (-2)

def rq_sharp(r):
    return (sigma**2 / 2) * (1 + r**2 / sigma**2) ** (-1)

def rq_flat(r):
    return (4 / sigma**2) * (1 + r**2 / sigma**2) ** (-3)

# --- Plot ---
r = np.linspace(0.01, 4.0, 500)

kernels = [
    ("Gaussian", gaussian_k, gaussian_sharp, gaussian_flat),
    (r"Mat\'ern $7/2$", matern72_k, matern72_sharp, matern72_flat),
    ("Laplacian", laplacian_k, laplacian_sharp, laplacian_flat),
    ("Rational Quadratic", rq_k, rq_sharp, rq_flat),
]

colors = {"k": "black", "sharp": "#EE6677", "flat": "#66CCEE"}

fig, axes = plt.subplots(1, 4, sharey="row")

for ax, (name, k_fn, s_fn, f_fn) in zip(axes, kernels):
    k_vals = k_fn(r)
    s_vals = s_fn(r)
    f_vals = f_fn(r)

    # Normalize each curve so its max is 1 (skip flat for Laplacian)
    k_vals = k_vals / np.nanmax(k_vals)
    s_vals = s_vals / np.nanmax(s_vals)
    if name != "Laplacian":
        f_vals = f_vals / np.nanmax(f_vals)
    else:
        f_vals = f_vals / np.nanmax(k_vals)  # normalize flat by max of k for Laplacian

    ax.plot(r, k_vals, label=r"$k$")
    ax.plot(r, s_vals, label=r"$k^\#$")  # linestyle="dashed"
    ax.plot(r, f_vals, label=r"$k^\flat$")  # linestyle="dotted"

    ax.set_title(name)
    ax.set_xlim(0, 3.5)
    ax.set_ylim(0, 1.2)
    #ax.set_xticks([])
    #ax.set_yticks([])

axes[0].set_ylabel("Value (norm.)")
for ax in axes:
    ax.set_xlabel(r"$\|x - y\|$")

# Shared legend — place inside the first axis (top right, where all curves are low)
axes[0].legend(loc="upper right")

# Save
fig.savefig("figures/sharp_flat_curves_v2.pdf", bbox_inches="tight")
fig.savefig("figures/sharp_flat_curves_v2.png", bbox_inches="tight")
