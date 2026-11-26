from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import FancyArrowPatch, Polygon
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.legend_handler import HandlerBase
from matplotlib.patches import ConnectionPatch


import base
from base import PT_RED, PT_CYAN, PT_PURPLE, PT_GREY, FIELD_BLUE, FIELD_ORANGE

plt.rcParams["axes.spines.top"] = True
plt.rcParams["axes.spines.right"] = True
plt.rcParams['legend.fontsize'] = 'x-small'
plt.rcParams['legend.frameon'] = True
plt.rcParams['figure.constrained_layout.use'] = True
plt.rcParams['figure.autolayout'] = False
plt.rcParams['figure.figsize'] = (5.5, 0.5 * 3.399186938124422)

SIGMA = 0.6
ARROW_MULTIP = 0.6
SHARP_MULTIP = 1.0
QUIVER_WIDTH = 0.007
QUIVER_HEADWIDTH = 3.2
QUIVER_HEADLENGTH = 2.5
QUIVER_HEADAXIS_LENGTH = 2
QUIVER_COLOR = "k"
QUIVER_ALPHA = 0.8

# --- Parameters ---
# Positive samples (upper right triangle) — spread out
pos_points = np.array([[2.8, 7.3], [7.1, 7.4], [8.0, 3.3]])
# pos_points = np.array([[4.9, 6.3], [6.4, 4.5], [4.1, 3.8]])
# Negative samples (lower left triangle) — spread out, close to positive cluster
neg_points = np.array([[3.1, 5.0], [6.9, 1.9], [2.2, 2.1]])
# neg_points = np.array([[1.9, 5.3], [7.1, 7.9], [6.9, 1.9]])
n_pos = len(pos_points)
n_neg = len(neg_points)
all_points = np.vstack([pos_points, neg_points])
# Signs: +1 for positive (attract), -1 for negative (repel)
signs = np.array([1.0] * n_pos + [-1.0] * n_neg)
extent = (0, 10, 0, 10)
arrow_n = 11

# --- Kernel helpers ---
def gaussian_kernel(dist_sq, sigma=SIGMA):
    return np.exp(-dist_sq / (2 * sigma**2))

def laplacian_sharp_kernel(dist_sq, sigma=SIGMA):
    """k^#(x,y) = sigma*(||x-y|| + sigma) * k(x,y)"""
    dist = np.sqrt(dist_sq)
    return sigma * (dist + sigma) * np.exp(-dist / sigma)

def laplacian_kernel(dist_sq, sigma=SIGMA):
    return np.exp(-np.sqrt(dist_sq) / sigma)

def rational_quadratic_kernel(dist_sq, sigma=SIGMA, alpha=2):
    return (1 + dist_sq / sigma**2) ** (-alpha)


# --- Vector field computation (with signed contributions) ---
def get_vector_field(points, grid_x, grid_y, direction_kernel, norm_kernel=None, s=None):
    """Compute signed drift field: positive samples attract, negative repel."""
    if s is None:
        s = signs
    # import pudb; pudb.set_trace()
    dx = points[:, 0][np.newaxis, :] - grid_x[:, np.newaxis]
    dy = points[:, 1][np.newaxis, :] - grid_y[:, np.newaxis]
    dist_sq = dx**2 + dy**2
    k = direction_kernel(dist_sq)
    vxp = np.sum(dx[:, s > 0] * k[:, s > 0], axis=1)
    vyp = np.sum(dy[:, s > 0] * k[:, s > 0], axis=1)
    vxn = np.sum(dx[:, s < 0] * k[:, s < 0], axis=1)
    vyn = np.sum(dy[:, s < 0] * k[:, s < 0], axis=1)
    Zp = np.sum(k[:, s > 0], axis=1)
    Zn = np.sum(k[:, s < 0], axis=1)
    if norm_kernel is not None:
        k = norm_kernel(dist_sq)
        Zp = np.sum(k[:, s > 0], axis=1)
        Zn = np.sum(k[:, s < 0], axis=1)
    vx = 1 / Zp * vxp - 1 / Zn * vxn
    vy = 1 / Zp * vyp - 1 / Zn * vyn
    return vx, vy

def drift_field(pts, gx, gy):
    return get_vector_field(pts, gx, gy, laplacian_kernel)

def sharp_field(pts, gx, gy, drift_field_norm=1):
    vx, vy = get_vector_field(pts, gx, gy, laplacian_kernel, laplacian_sharp_kernel)
    mean_norm = np.mean((vx ** 2 + vy ** 2) ** 0.5)
    scale = drift_field_norm / mean_norm * SHARP_MULTIP
    return vx * scale, vy * scale

# --- Rotation via finite differences ---
def compute_rotation_kernel(pts, kernel_fn, n=200):
    x0, x1, y0, y1 = extent
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    xx, yy = np.meshgrid(xs, ys)
    xf, yf = xx.ravel(), yy.ravel()
    h = (x1 - x0) / n * 0.5
    _, vy_r = get_vector_field(pts, xf + h, yf, kernel_fn)
    _, vy_l = get_vector_field(pts, xf - h, yf, kernel_fn)
    vx_u, _ = get_vector_field(pts, xf, yf + h, kernel_fn)
    vx_d, _ = get_vector_field(pts, xf, yf - h, kernel_fn)
    rot = (vy_r - vy_l) / (2 * h) - (vx_u - vx_d) / (2 * h)
    return xs, ys, rot.reshape(n, n)

def compute_rotation(field_fn, pts, n=200):
    x0, x1, y0, y1 = extent
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    xx, yy = np.meshgrid(xs, ys)
    xf, yf = xx.ravel(), yy.ravel()
    h = (x1 - x0) / n * 0.5
    _, vy_r = field_fn(pts, xf + h, yf)
    _, vy_l = field_fn(pts, xf - h, yf)
    vx_u, _ = field_fn(pts, xf, yf + h)
    vx_d, _ = field_fn(pts, xf, yf - h)
    rot = (vy_r - vy_l) / (2 * h) - (vx_u - vx_d) / (2 * h)
    return xs, ys, rot.reshape(n, n)

# --- Signed sharp KDE potential ---
def sharp_kde(n=200):
    """Potential with positive contribution from pos samples, negative from neg samples."""
    x0, x1, y0, y1 = extent
    xs = np.linspace(x0, x1, n)
    ys = np.linspace(y0, y1, n)
    xx, yy = np.meshgrid(xs, ys)
    xf, yf = xx.ravel(), yy.ravel()
    dx = all_points[:, 0][np.newaxis, :] - xf[:, np.newaxis]
    dy = all_points[:, 1][np.newaxis, :] - yf[:, np.newaxis]
    dist_sq = dx**2 + dy**2
    k_sharp = laplacian_sharp_kernel(dist_sq)
    # Signed sum: positive samples add, negative samples subtract
    pot = np.log(k_sharp[:, signs > 0].mean(axis=1)) - np.log(k_sharp[:, signs <= 0].mean(axis=1))
    return xs, ys, pot.reshape(n, n)

# --- Soft arrow clamping ---
def scale_arrows(vx, vy, pct=50):
    # mag = np.sqrt(vx**2 + vy**2)
    # max_mag = np.percentile(mag, pct) * 1.3
    # scaled = max_mag * (1 - np.exp(-mag / max_mag))
    # c = np.where(mag > 1e-12, scaled / mag, 0.0)
    c = 1
    return vx * c, vy * c

# --- Arrow grid ---
ax_pts = np.linspace(0.5, 9.5, arrow_n)
axx, ayy = np.meshgrid(ax_pts, ax_pts)
arrow_x, arrow_y = axx.ravel(), ayy.ravel()

# Sparse arrow grid for small panels (50% fewer arrows)
small_arrow_n = 8
small_ax_pts = np.linspace(0.5, 9.5, small_arrow_n)
small_axx, small_ayy = np.meshgrid(small_ax_pts, small_ax_pts)
small_arrow_x, small_arrow_y = small_axx.ravel(), small_ayy.ravel()

# --- Precompute main panels (Laplacian, using all_points) ---
xs_rot, ys_rot, rot_drift = compute_rotation(drift_field, all_points, n=200)
xs_s, ys_s, rot_sharp = compute_rotation(sharp_field, all_points, n=800)
rot_sharp = np.zeros_like(rot_sharp)  # analytically zero (conservative field)
xs_pot, ys_pot, potential = sharp_kde(n=200)

vx_drift, vy_drift = drift_field(all_points, arrow_x, arrow_y)
mean_norm = np.mean((vx_drift ** 2 + vy_drift ** 2) ** 0.5)
vx_sharp, vy_sharp = sharp_field(all_points, arrow_x, arrow_y, mean_norm)
quiver_scale = mean_norm * 10 / ARROW_MULTIP

vx_d_c, vy_d_c = scale_arrows(vx_drift, vy_drift)
vx_s_c, vy_s_c = scale_arrows(vx_sharp, vy_sharp)

# --- Precompute small panels (3 kernels) ---
kernels = [
    ("Gaussian", lambda d2: gaussian_kernel(d2, sigma=SIGMA)),
    ("Laplacian", lambda d2: laplacian_kernel(d2, sigma=SIGMA)),
    ("Rat. Quad.", lambda d2: rational_quadratic_kernel(d2, sigma=SIGMA, alpha=2)),
]

small_rotations = []
small_grid_data = []
small_arrows = []
for name, kernel_fn in kernels:
    xs, ys, rot = compute_rotation_kernel(all_points, kernel_fn, n=200)
    small_rotations.append(rot)
    small_grid_data.append((xs, ys))
    vx, vy = get_vector_field(all_points, small_arrow_x, small_arrow_y, kernel_fn)
    vx_c, vy_c = scale_arrows(vx, vy)
    small_arrows.append((vx_c, vy_c))



# --- Shared rotation color scale ---
all_rot = [rot_drift] + small_rotations
# Use 99th percentile to avoid outlier-driven compression
global_vmax = max(np.percentile(np.abs(r), 90) for r in all_rot)
global_vmax = max(global_vmax, 1e-6)
shared_norm = TwoSlopeNorm(vmin=-global_vmax, vcenter=0, vmax=global_vmax)
rstep = global_vmax / 10  # adaptive step size based on data range
pos_levels = np.arange(rstep, global_vmax + rstep / 2, rstep)
rot_levels = np.concatenate([-pos_levels[::-1], pos_levels])

# Custom rotation colormap: PT_BLUE (negative) -> white (zero) -> PT_YELLOW (positive)
from matplotlib.colors import to_rgba
_blue = np.array(to_rgba(PT_CYAN))
_yellow = np.array(to_rgba(PT_PURPLE))
_w = np.array([1.0, 1.0, 1.0, 1.0])
n_half = 128
_neg = np.array([(1 - t) * _blue + t * _w for t in np.linspace(0, 1, n_half)])
_pos = np.array([(1 - t) * _w + t * _yellow for t in np.linspace(0, 1, n_half)])
_rot_colors = np.vstack([_neg, _pos])
desat_cmap = ListedColormap(_rot_colors)

# =====================================================================
# Figure layout:  [small_col] [gap] [plot_L] [arrow_gap] [plot_R]
# =====================================================================
fig = plt.figure()
gs = gridspec.GridSpec(
    1, 7,
    width_ratios=[0.3, 0.5, 0.2, 1.0, 0.8, 1.0, 0.3],
    wspace=0.01,
    figure=fig,
)

# Small column: 3 rows with minimal spacing
gs_small = gs[0, 1].subgridspec(3, 1, hspace=0.2)
ax_small = [fig.add_subplot(gs_small[i, 0]) for i in range(3)]

ax_l = fig.add_subplot(gs[0, 3])
ax_r = fig.add_subplot(gs[0, 5])

# --- Helper to scatter points with correct colors ---
def scatter_points(ax, s=25, lw=0.5):
    ax.scatter(pos_points[:, 0], pos_points[:, 1], c=FIELD_BLUE, edgecolors="k",
               linewidths=lw, s=s, zorder=5)
    ax.scatter(neg_points[:, 0], neg_points[:, 1], c=FIELD_ORANGE, edgecolors="k",
               linewidths=lw, s=s, zorder=5)

# ---- Small panels: Gaussian, Laplacian, Rational Quadratic ----
for idx, (ax, (name, kernel_fn), (xs, ys), rot, (vxc, vyc)) in enumerate(
        zip(ax_small, kernels, small_grid_data, small_rotations, small_arrows)):
    # Gaussian rotation is analytically zero
    if idx == 0:
        rot = np.zeros_like(rot)

    ax.contourf(xs, ys, rot, levels=rot_levels, cmap=desat_cmap, norm=shared_norm, extend="both")


    ax.quiver(small_arrow_x, small_arrow_y, vxc, vyc, scale=quiver_scale, width=QUIVER_WIDTH,
              headwidth=QUIVER_HEADWIDTH, headlength=QUIVER_HEADLENGTH, headaxislength=QUIVER_HEADAXIS_LENGTH,
              color=QUIVER_COLOR, alpha=0.8)

    scatter_points(ax, s=8)

    ax.set_title(name, fontsize='x-small', pad=2.5)
    ax.set_xlim(extent[:2]); ax.set_ylim(extent[2:])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])

# ---- Left panel: Drifting — rotation background + drift arrows ----
im_l = ax_l.contourf(xs_rot, ys_rot, rot_drift, levels=rot_levels,
                      cmap=desat_cmap, norm=shared_norm, extend="both")


q_drift = ax_l.quiver(arrow_x, arrow_y, vx_d_c, vy_d_c,
                      scale=quiver_scale, width=QUIVER_WIDTH, headwidth=QUIVER_HEADWIDTH, headlength=QUIVER_HEADLENGTH,
                      headaxislength=QUIVER_HEADAXIS_LENGTH, color=QUIVER_COLOR, alpha=QUIVER_ALPHA)

scatter_points(ax_l, lw=1.0)

ax_l.set_title("Drifting")
ax_l.set_xlim(extent[:2]); ax_l.set_ylim(extent[2:])
ax_l.set_aspect("equal")
ax_l.set_xticks([]); ax_l.set_yticks([])

cax_l = inset_axes(ax_l, width="90%", height="4%", loc="lower center",
                    bbox_to_anchor=(0, -0.12, 1, 1), bbox_transform=ax_l.transAxes,
                    borderpad=0.2)
cb_l = fig.colorbar(im_l, cax=cax_l, orientation="horizontal")
cb_l.set_ticks([])
cb_l.set_label(r"Curl $\nabla \times \mathbf{V}$")

# ---- Right panel: log-KDE — rotation + potential contours + sharp arrows + faded drift ----
im_r = ax_r.contourf(xs_s, ys_s, rot_sharp, levels=rot_levels,
                      cmap=desat_cmap, norm=shared_norm, extend="both")


# Signed potential contours (positive near pos samples, negative near neg samples)
ax_r.contour(xs_pot, ys_pot, potential, levels=7,
             colors="0.5", linewidths=0.3, alpha=1.0, linestyles="solid")

ax_r.quiver(arrow_x, arrow_y, vx_d_c, vy_d_c,
            scale=quiver_scale, width=QUIVER_WIDTH, headwidth=QUIVER_HEADWIDTH, headlength=QUIVER_HEADLENGTH,
            headaxislength=QUIVER_HEADAXIS_LENGTH, color=QUIVER_COLOR, alpha=0.3)

q_sharp = ax_r.quiver(arrow_x, arrow_y, vx_s_c, vy_s_c,
                      scale=quiver_scale, width=QUIVER_WIDTH*1.0, headwidth=QUIVER_HEADWIDTH, headlength=QUIVER_HEADLENGTH,
                      headaxislength=QUIVER_HEADAXIS_LENGTH, color=PT_RED, alpha=1.0)

scatter_points(ax_r, lw=1.0)

ax_r.set_title(r"$\log$-KDE")
ax_r.set_xlim(extent[:2]); ax_r.set_ylim(extent[2:])
ax_r.set_aspect("equal")
ax_r.set_xticks([]); ax_r.set_yticks([])

cax_r = inset_axes(ax_r, width="90%", height="4%", loc="lower center",
                    bbox_to_anchor=(0, -0.12, 1, 1), bbox_transform=ax_r.transAxes,
                    borderpad=0.2)
cb_r = fig.colorbar(im_r, cax=cax_r, orientation="horizontal")
cb_r.set_ticks([])
cb_r.set_label(r"Curl $\nabla \times \mathbf{V}^\#$")

# ---- Connecting lines from Laplacian small panel to big left panel ----
fig.canvas.draw()
renderer = fig.canvas.get_renderer()

ax_lap = ax_small[1]  # Laplacian is middle panel

con_top = ConnectionPatch(
    xyA=(1, 1), coordsA=ax_lap.transAxes,
    xyB=(0, 1), coordsB=ax_l.transAxes,
    color=PT_GREY, linewidth=0.6, linestyle="--", alpha=0.7,
    clip_on=False, zorder=0,
)
fig.add_artist(con_top)

con_bot = ConnectionPatch(
    xyA=(1, 0), coordsA=ax_lap.transAxes,
    xyB=(0, 0), coordsB=ax_l.transAxes,
    color=PT_GREY, linewidth=0.6, linestyle="--", alpha=0.7,
    clip_on=False, zorder=0,
)
fig.add_artist(con_bot)

# ---- Block arrow between big panels ----
inv = fig.transFigure.inverted()

bbox_cbl_full = cax_l.get_tightbbox(renderer)
bbox_axr = ax_r.get_tightbbox(renderer)
bbox_axl = ax_l.get_position()

bcl = inv.transform(bbox_cbl_full)
bar = inv.transform(bbox_axr)

gap_left = bcl[1, 0] + 0.023
gap_right = bar[0, 0] - 0.01
arr_mid = (gap_left + gap_right) / 2
mid_y = bbox_axl.y0 + (bbox_axl.y1 - bbox_axl.y0) * 0.5

shaft_h = 0.1
head_h = 0.15
head_len = 0.03 
x0 = gap_left
x1 = gap_right - head_len
x2 = gap_right

arrow_verts = [
    (x0, mid_y - shaft_h),
    (x1, mid_y - shaft_h),
    (x1, mid_y - head_h),
    (x2, mid_y),
    (x1, mid_y + head_h),
    (x1, mid_y + shaft_h),
    (x0, mid_y + shaft_h),
]
block_arrow = Polygon(arrow_verts, closed=True, transform=fig.transFigure,
                      facecolor="#fce0e4", edgecolor="none", linewidth=0,
                      clip_on=False, zorder=10)
fig.patches.append(block_arrow)

fig.text(arr_mid - head_len * 0.3, mid_y, "\\textbf{Sharp}\n\\textbf{Normalization}",
         ha="center", va="center", fontweight="bold", color="black",
         linespacing=1.2, transform=fig.transFigure, zorder=11)

# ---- Shared legend below the figure ----
class ArrowHandler(HandlerBase):
    """Draw a FancyArrowPatch inside the legend."""
    def __init__(self, color, **kwargs):
        self._color = color
        super().__init__(**kwargs)

    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        arr = FancyArrowPatch(
            (xdescent, ydescent + height / 2),
            (xdescent + width, ydescent + height / 2),
            arrowstyle="-|>,head_width=1,head_length=2",
            fc=self._color, ec=self._color, lw=0.9, mutation_scale=1,
            transform=trans,
        )
        return [arr]

h_drift = Line2D([], [], label=r"Drift field $\mathbf{V}$")
h_sharp = Line2D([], [], label=r"Sharp field $\mathbf{V}^\#$")

legend_handles = [
    h_drift,
    h_sharp,
    Line2D([0], [0], color="0.5", linestyle="solid", linewidth=0.3, label=r"$\mathbf{V}^\#$ $\log$-KDE potential"),
    Line2D([0], [0], color=FIELD_BLUE, marker="o", lw=0, markeredgecolor="k",
           markeredgewidth=1.2, markersize=6, label="Positive samples"),
    Line2D([0], [0], color=FIELD_ORANGE, marker="o", lw=0, markeredgecolor="k",
           markeredgewidth=1.2, markersize=6, label="Negative samples"),
]


fig.legend(handles=legend_handles, loc="lower center", ncol=5,
        framealpha=0.85, columnspacing=1.1,
        bbox_to_anchor=(0.5, -0.22),
        handler_map={h_drift: ArrowHandler(color="k"),
                        h_sharp: ArrowHandler(color=PT_RED)})


fig.savefig("figures/main_figure_v4.pdf", bbox_inches='tight')
fig.savefig("figures/main_figure_v4.png", bbox_inches='tight')
