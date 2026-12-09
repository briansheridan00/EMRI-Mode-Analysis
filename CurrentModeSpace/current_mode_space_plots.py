### === Current mode space: plots ===
# Plotting functions for the current-mode-space analysis. The inputs are produced by the
# functions in current_mode_space_analysis.py. Global plot conventions (rcParams) and basic
# helpers live in src/AnalysisCode/plotting_functions.py.

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm, ListedColormap

from src.AnalysisCode.plotting_functions import PRD_COL_W, add_grid_borders, format_sci_label


### === Shared helpers ===
def level_colormap(n_levels, never_color):
    """Colormap for the mode-occurrence maps: white (N/A), grey (never), then viridis
    (one colour per visible level, up to full yellow). Returns (cmap, norm)."""
    colors = ["#ffffff", never_color] + [
        plt.get_cmap("viridis")(v) for v in np.linspace(0.2, 1.0, n_levels)
    ]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, n_levels + 2.5, 1), cmap.N)
    return cmap, norm


def format_mode_map_axes(ax, l_vals, y_vals, ylabel, y_tick_step):
    """Axis labels and ticks for a mode map with l on the x-axis and |m| or |n| on the y-axis."""
    ax.set_xlabel(r"$l$")
    ax.set_ylabel(ylabel)
    ax.set_xticks(np.arange(len(l_vals)))
    ax.set_xticklabels(l_vals)
    y_tick_indices = np.arange(0, len(y_vals), y_tick_step)
    ax.set_yticks(y_tick_indices)
    ax.set_yticklabels(y_vals[y_tick_indices])


### === Mode Number over Parameter Variation (a / e0 sweeps) ===
def plot_mode_space_sweeps(sweep_maps):
    """2x1 figure: (l, |m|) selected over the spin sweep (top) and (l, |n|) selected over the
    eccentricity sweep (bottom). sweep_maps is the output of build_sweep_maps()."""
    lm_map, ln_map = sweep_maps["lm_map"], sweep_maps["ln_map"]
    l_vals = sweep_maps["l_vals"]

    # --- Colormaps: white (N/A), grey (never), viridis (one colour per visible run, up to full yellow) ---
    n1 = len(sweep_maps["values_sec1"])
    cmap_sec1, norm_sec1 = level_colormap(n1, "#808080")
    labels_sec1 = ["N/A", "Never"] + sweep_maps["values_sec1"]

    n2 = len(sweep_maps["values_sec2"])
    cmap_sec2, norm_sec2 = level_colormap(n2, "#808080")
    labels_sec2 = ["N/A", "Never"] + sweep_maps["values_sec2"]

    # --- Plot ---
    fig, axes = plt.subplots(2, 1, figsize=(PRD_COL_W, 5.6), constrained_layout=True)

    # Top: (l, |m|) vs spin a
    im0 = axes[0].imshow(lm_map, origin="lower", cmap=cmap_sec1, norm=norm_sec1, aspect="auto")
    axes[0].set_box_aspect(1)
    add_grid_borders(axes[0], *lm_map.shape)
    format_mode_map_axes(axes[0], l_vals, sweep_maps["abs_m_vals"], r"$|m|$", y_tick_step=2)

    cbar0 = fig.colorbar(im0, ax=axes[0], ticks=np.arange(n1 + 2), fraction=0.05, pad=0.02)
    cbar0.set_ticklabels(labels_sec1)
    cbar0.set_label(r"$a$")
    cbar0.ax.tick_params(labelsize=9, width=0.5, length=2)

    # Bottom: (l, |n|) vs eccentricity e0
    im1 = axes[1].imshow(ln_map, origin="lower", cmap=cmap_sec2, norm=norm_sec2, aspect="auto")
    axes[1].set_box_aspect(1)
    add_grid_borders(axes[1], *ln_map.shape)
    format_mode_map_axes(axes[1], l_vals, sweep_maps["abs_n_vals"], r"$|n|$", y_tick_step=10)

    cbar1 = fig.colorbar(im1, ax=axes[1], ticks=np.arange(n2 + 2), fraction=0.05, pad=0.02)
    cbar1.set_ticklabels(labels_sec2)
    cbar1.set_label(r"$e_0$")
    cbar1.ax.tick_params(labelsize=9, width=0.5, length=2)

    return fig


### === Parameter Space Sweep - Analysis (random samples) ===
def plot_sample_diagnostics(P, containment_mask, names=(r"$a$", r"$e_0$", r"$\Delta p_0$", r"$\theta$")):
    """Diagnostics: parameters used over the sweep (run order). Returns a list of 3 figures:
    parameter vs run index, pairwise corner plot, and the (a, e0) points behind panel (c)."""
    figs = []

    # Parameter vs run index (shows the separate batches)
    fig, axs = plt.subplots(4, 1, figsize=(8, 7), sharex=True)
    for j in range(4):
        axs[j].plot(P[:, j], ".", ms=2)
        axs[j].set_ylabel(names[j])
    axs[-1].set_xlabel("run index")
    figs.append(fig)

    # Pairwise scatter (corner plot), colour = run index
    fig, axs = plt.subplots(4, 4, figsize=(10, 10))
    for i in range(4):
        for j in range(4):
            ax = axs[i, j]
            if i == j:
                ax.hist(P[:, j], bins=60)
            elif i > j:
                ax.scatter(P[:, j], P[:, i], s=2, c=np.arange(len(P)), cmap="viridis")
            else:
                ax.axis("off")
            if i == 3: ax.set_xlabel(names[j])
            if j == 0 and i > 0: ax.set_ylabel(names[i])
    fig.tight_layout()
    figs.append(fig)

    # (a, e0) points that pass the (dp0, theta, e0) filter used for the containment contour
    print("Runs used in panel (c):", containment_mask.sum())
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.scatter(P[containment_mask, 0], P[containment_mask, 1], s=4)
    ax.set_xlabel(r"$a$"); ax.set_ylabel(r"$e_0$"); ax.set_title("(a, e0) points behind the griddata interpolation")
    figs.append(fig)

    return figs


def containment_colormap(z_vals, threshold_list_asc):
    """Containment colormap restricted to the threshold indices actually present in z_vals."""
    valid_z = z_vals[~np.isnan(z_vals)].astype(int)
    min_idx, max_idx = int(np.min(valid_z)), int(np.max(valid_z))
    active_indices = np.arange(min_idx, max_idx + 1)
    active_thresholds = threshold_list_asc[active_indices]
    n_active = len(active_thresholds)
    cmap_containment = plt.get_cmap("viridis", n_active)
    containment_levels = np.arange(min_idx - 0.5, max_idx + 1.5, 1)
    norm_containment = BoundaryNorm(containment_levels, n_active)
    threshold_labels_containment = [format_sci_label(th) for th in active_thresholds]
    return {
        "min_idx": min_idx, "max_idx": max_idx, "n_active": n_active,
        "active_indices": active_indices, "levels": containment_levels,
        "cmap": cmap_containment, "norm": norm_containment,
        "labels": threshold_labels_containment,
    }


def plot_modal_space_clean(threshold_maps, A, E0, Z_interp, z_vals, threshold_list_asc):
    """3x1 figure: (a) (l, |m|) and (b) (l, |n|) mode occurrence coloured by threshold (shared
    colorbar), and (c) the minimum containment threshold over (a, e0).
    threshold_maps is the output of build_threshold_maps(); (A, E0, Z_interp) of
    interpolate_containment()."""
    lm_map, ln_map = threshold_maps["lm_map"], threshold_maps["ln_map"]
    l_vals = threshold_maps["l_vals"]
    threshold_labels = threshold_maps["threshold_labels"]
    n_thresh_shown = len(threshold_labels)

    cmap_lmn, norm_lmn = level_colormap(n_thresh_shown, "#8c8c8c")
    cont = containment_colormap(z_vals, threshold_list_asc)

    # --- Plot (3x1) ---
    fig, axes = plt.subplots(
        3, 1, figsize=(PRD_COL_W, 8.0), constrained_layout=True,
        gridspec_kw={"height_ratios": [0.92, 0.92, 0.9]},   # (a) 11 rows, (b) 56 rows, (c) contour
    )

    # (a): (l, |m|)
    axes[0].imshow(lm_map, origin="lower", cmap=cmap_lmn, norm=norm_lmn, aspect="auto")
    add_grid_borders(axes[0], *lm_map.shape, color="black")
    format_mode_map_axes(axes[0], l_vals, threshold_maps["abs_m_vals"], r"$|m|$", y_tick_step=2)

    # (b): (l, |n|)
    im1 = axes[1].imshow(ln_map, origin="lower", cmap=cmap_lmn, norm=norm_lmn, aspect="auto")
    add_grid_borders(axes[1], *ln_map.shape, color="black")
    format_mode_map_axes(axes[1], l_vals, threshold_maps["abs_n_vals"], r"$|n|$", y_tick_step=10)

    # Shared colorbar for (a) and (b)
    cbar_left = fig.colorbar(im1, ax=axes[:2], ticks=np.arange(n_thresh_shown + 2), fraction=0.05, pad=0.02)
    cbar_left.set_ticklabels(["N/A", "Never"] + threshold_labels)
    cbar_left.set_label(r"$\kappa$")
    cbar_left.ax.tick_params(labelsize=9, width=0.5, length=2)

    # (c): minimum containment threshold over (a, e0)
    cf = axes[2].contourf(A, E0, Z_interp, levels=cont["levels"], cmap=cont["cmap"], norm=cont["norm"])
    if cont["n_active"] > 1:
        axes[2].contour(
            A, E0, Z_interp, levels=np.arange(cont["min_idx"] + 0.5, cont["max_idx"], 1),
            colors="black", linewidths=0.5, linestyles="solid",
        )
    axes[2].set_xlabel(r"$a$")
    axes[2].set_ylabel(r"$e_0$")
    axes[2].set_xlim(0.0, 1.0)
    axes[2].set_ylim(0.0, 0.8)
    axes[2].grid(True, linestyle="--", alpha=0.4, lw=0.5)

    cbar_right = fig.colorbar(cf, ax=axes[2], ticks=cont["active_indices"], fraction=0.05, pad=0.02)
    cbar_right.set_ticklabels(cont["labels"])
    cbar_right.set_label(r"Min. sufficient threshold")
    cbar_right.ax.tick_params(labelsize=9, width=0.5, length=2)

    return fig
