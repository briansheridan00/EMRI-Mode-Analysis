### === Plotting functions ===
# Global plot conventions shared by all analysis folders (figure widths PRD_COL_W /
# PRD_TEXT_W and the rcParams styles in PLOT_STYLES, applied with apply_plot_style()), small
# plotting helpers, and plots of parameter samples (plot_parameter_grid) and of selected modes
# in (l, m) / (l, n) space (plot_selected_modes, plot_extended_mode_map, plot_lmn_summary_panel).

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors


### === Global plot settings ===
# Figure widths for the paper (PRD / revtex4-2)
PRD_COL_W = 3.375   # inches, \columnwidth in revtex4-2 two-column
PRD_TEXT_W = 7.0    # inches, \textwidth (figure*)

# Named plotting conventions. Each entry gives a base matplotlib style (used if available)
# and the rcParams applied on top of it. Add a new entry here if a figure needs different
# conventions, then select it with apply_plot_style("<name>").
PLOT_STYLES = {
    # --- Plot configuration (PRD / revtex4-2) ---
    "prd": {
        "base_style": "seaborn-v0_8-paper",
        "rcParams": {
            "hatch.linewidth": 0.35,
            "text.usetex": False,  # Let Matplotlib handle math internally
            "font.family": "serif",
            "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",        # Times-like math, matches revtex body text
            "axes.formatter.use_mathtext": True,  # also silences the cmr10 warning
            "axes.unicode_minus": False,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "axes.linewidth": 0.6,
            "xtick.major.width": 0.6, "ytick.major.width": 0.6,
            "xtick.major.size": 3,   "ytick.major.size": 3,
            "xtick.direction": "in", "ytick.direction": "in",
            "lines.linewidth": 1.0,
            "savefig.dpi": 600,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.02,
            "pdf.fonttype": 42,                # embed TrueType fonts (journals prefer this)
        },
    },
}


def apply_plot_style(style="prd"):
    """Apply one of the named plotting conventions in PLOT_STYLES to matplotlib globally."""
    if style not in PLOT_STYLES:
        raise ValueError(f"Unknown plot style '{style}'. Available: {list(PLOT_STYLES)}")
    settings = PLOT_STYLES[style]
    base_style = settings["base_style"]
    plt.style.use(base_style if base_style in plt.style.available else "default")
    mpl.rcParams.update(settings["rcParams"])


### === Basic plotting helpers ===
def add_grid_borders(ax, nrows, ncols, color="0.25", lw=0.15, alpha=0.6):
    # one line per boundary (no doubled edges), from cell edge to cell edge
    ax.hlines(np.arange(-0.5, nrows + 0.5, 1), -0.5, ncols - 0.5,
              colors=color, linewidths=lw, alpha=alpha)
    ax.vlines(np.arange(-0.5, ncols + 0.5, 1), -0.5, nrows - 0.5,
              colors=color, linewidths=lw, alpha=alpha)


def format_sci_label(val):
    r"""e.g. 1e-4 -> $10^{-4}$, 5e-3 -> $5 \times 10^{-3}$"""
    if val <= 0 or np.isnan(val):
        return rf"${val}$"
    exponent = int(np.floor(np.log10(val)))
    coeff = val / 10**exponent
    if np.isclose(coeff, 1.0):
        return rf"$10^{{{exponent}}}$"
    return rf"${coeff:.0f} \times 10^{{{exponent}}}$"


def get_param_label(p_name):
    """Formats parameter keys into LaTeX labels."""
    labels = {
        "a": r"$a$",
        "e0": r"$e_0$",
        "p0": r"$p_0$",
        "theta": r"$\theta$",
        "m1": r"$m_1$",
        "m2": r"$m_2$",
        "log10_m1": r"$\log_{10}(m_1/M_{\odot})$",
        "log10_m2": r"$\log_{10}(m_2/M_{\odot})$",
        "T_inspiral_sec": r"$T_{\text{inspiral}}$ (s)",
    }
    return labels.get(p_name, rf"${p_name}$")


def sampled_cmap(cmap_name, n):
    """Evenly sampled discrete colormap (replaces deprecated plt.cm.get_cmap(name, n))."""
    base = plt.get_cmap(cmap_name)
    if n <= 1:
        return ListedColormap([base(0.5)])
    return ListedColormap(base(np.linspace(0.0, 1.0, n)))


def add_panel_label(ax, text, loc=(0.03, 0.96), fontsize=8):
    """Small boxed panel label (e.g. '(a)') in the top-left corner of a panel."""
    if not text:
        return
    ax.text(
        loc[0], loc[1], text,
        transform=ax.transAxes, ha="left", va="top", fontsize=fontsize, zorder=20,
        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="0.4", lw=0.4, alpha=0.85),
    )


### Plot generated parameter sample points. 
def plot_parameter_grid(
    samples, 
    parameter_labels=None, 
    max_cols=3, 
    figsize_scalar=(5, 4), 
    max_display_points=100_000,
    seed=42,
    scatter_kwargs=None, 
    suptitle_append=None,
):
    """
    Plots a dynamic grid of scatter subplots, using the first column of the 
    samples array as the independent variable (X-axis) and plotting all 
    subsequent columns on the Y-axes.
    
    Parameters:
    -----------
    samples : array-like
        Shape (n_samples, n_dimensions). The first column is the X-variable.
    parameter_labels : list of str, optional
        Labels for each column. Must match n_dimensions.
    max_cols : int
        Maximum number of columns allowed in the subplot grid.
    figsize_scalar : tuple (width, height)
        The size allocated to each individual subplot.
    scatter_kwargs : dict, optional
        Custom arguments passed directly to plt.scatter (e.g. color, alpha, s).
    """
    samples = np.asarray(samples)
    n_samples, n_dims = samples.shape
    
    if n_dims < 2:
        raise ValueError("Samples array must have at least 2 columns to plot relationships.")

    # Resolve Parameter Labels
    if parameter_labels is None:
        parameter_labels = [f"Param {i}" for i in range(n_dims)]
    elif len(parameter_labels) != n_dims:
        raise ValueError(
            f"Length of parameter_labels ({len(parameter_labels)}) "
            f"must match the number of dimensions ({n_dims})."
        )

    # Subsample points (same index mask for both rows for consistency)
    n_total = np.shape(samples[:,0])[0]
    idx = np.arange(n_total)  # Default: plot all points
    if max_display_points is not None and n_total > max_display_points:
        np.random.seed(seed)
        idx = np.random.choice(n_total, size=max_display_points, replace=False)

    # The first column is our independent variable (X)
    x_data = samples[:, 0][idx]
    x_label = parameter_labels[0]

    # The rest of the columns are dependent variables (Y)
    y_data_matrix = samples[:, 1:][idx]
    y_labels = parameter_labels[1:]
    num_plots = y_data_matrix.shape[1]

    # Dynamically calculate grid geometry
    cols = min(num_plots, max_cols)
    rows = int(np.ceil(num_plots / cols))

    # Calculate overall figure size based on grid size and sub-plot scaling
    figsize = (cols * figsize_scalar[0], rows * figsize_scalar[1])
    
    fig, axes = plt.subplots(rows, cols, figsize=figsize, sharex=True)
    
    # Flatten axes array to easily iterate over it, handling 1D/2D cases safely
    if num_plots == 1:
        axes = np.array([axes])
    else:
        axes = axes.flatten()

    # Default styling parameters for the scatter plots
    default_scatter = {
        "alpha": 0.6,
        "color": "#1f77b4", # Dark/slate blue
        "edgecolor": "none",
        "s": 15
    }
    if scatter_kwargs:
        default_scatter.update(scatter_kwargs)

    # Plotting Loop
    for i in range(num_plots):
        ax = axes[i]
        ax.scatter(x_data, y_data_matrix[:, i], **default_scatter)
        
        ax.set_xlabel(x_label, fontsize=10)
        ax.set_ylabel(y_labels[i], fontsize=10)
        ax.grid(True, linestyle="--", alpha=0.5)
        ax.tick_params(labelsize=9)

    # Clean up any unused empty subplots in the grid 
    for j in range(num_plots, len(axes)):
        fig.delaxes(axes[j])

    # Add a main title & adjust spacing cleanly
    if suptitle_append:
        plt.suptitle(f"Parameter Samples vs. {x_label} - {suptitle_append}", fontsize=13, weight="bold", y=0.98)
    else: 
        plt.suptitle(f"Parameter Samples vs. {x_label}", fontsize=13, weight="bold", y=0.98)
    plt.tight_layout()
    #plt.show()

    return fig, axes  # Returned figure and axes handles 


### Plot the selected modes over threshold with reference to full extended modes 
#   and optionally the previous mode limits. 
def plot_selected_modes(
    full_modes, 
    modes_masks=None, 
    thresholds=None, 
    show_box=True, 
    figsize=(14, 6), 
    title_str="", 
    thresholds_arr_label="Thresholds",
    colour_map="viridis", 
    max_l_old=10.5, 
    max_n_old=55.5,
    save_file_location="modal_space_map.png", 
    savefig=False,
    show=True,
    ): 
    full_modes = np.asarray(full_modes)

    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError("full_modes must be a 2D array with shape (N,4)")

    # Extract coordinates: [l, m, k, n]
    l_vals = full_modes[:, 0].astype(int)
    m_vals = full_modes[:, 1].astype(int)
    n_vals = full_modes[:, 3].astype(int)

    l_min, l_max = l_vals.min(), l_vals.max()
    m_min, m_max = m_vals.min(), m_vals.max()
    n_min, n_max = n_vals.min(), n_vals.max()

    # Base masks for background modes
    mask_n = np.zeros((n_max - n_min + 1, l_max - l_min + 1), dtype=bool)
    mask_m = np.zeros((m_max - m_min + 1, l_max - l_min + 1), dtype=bool)

    mask_n[n_vals - n_min, l_vals - l_min] = True
    mask_m[m_vals - m_min, l_vals - l_min] = True

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, layout="constrained")

    extent_l = [l_min - 0.5, l_max + 0.5]
    extent_n = extent_l + [n_min - 0.5, n_max + 0.5]
    extent_m = extent_l + [m_min - 0.5, m_max + 0.5]

    alpha_val = 0.5 if modes_masks is not None else 0.95

    # Plot base available grid backgrounds
    ax1.imshow(
        mask_n, origin="lower", cmap="Greens", interpolation="none", 
        extent=extent_n, aspect="auto", alpha=alpha_val
    )
    ax2.imshow(
        mask_m, origin="lower", cmap="Greens", interpolation="none", 
        extent=extent_m, aspect="auto", alpha=alpha_val
    )

    cmap_values = {
        "plasma": plt.cm.plasma, 
        "viridis": plt.cm.viridis, 
        "yellow_red": plt.cm.YlOrRd,
    }

    # Overlay threshold layers
    if modes_masks is not None:
        modes_masks = np.asarray(modes_masks)

        if thresholds is None:
            thresholds = np.arange(len(modes_masks))

        cmap = cmap_values.get(colour_map, plt.cm.viridis)
        colors = cmap(np.linspace(0.15, 0.95, len(modes_masks)))

        for i, (mode_mask, th) in enumerate(zip(modes_masks, thresholds)):
            selected_modes = full_modes[mode_mask]
            
            overlay_n = np.zeros_like(mask_n, dtype=bool)
            overlay_m = np.zeros_like(mask_m, dtype=bool)

            if len(selected_modes):
                l_sel = selected_modes[:, 0].astype(int)
                m_sel = selected_modes[:, 1].astype(int)
                n_sel = selected_modes[:, 3].astype(int)

                overlay_n[n_sel - n_min, l_sel - l_min] = True
                overlay_m[m_sel - m_min, l_sel - l_min] = True

            cmap_single = ListedColormap([(0, 0, 0, 0), colors[i]])

            ax1.imshow(
                overlay_n.astype(int), 
                origin="lower", interpolation="none", 
                extent=extent_n, aspect="auto", 
                cmap=cmap_single, vmin=0, vmax=1
            )
            ax2.imshow(
                overlay_m.astype(int), 
                origin="lower", interpolation="none", 
                extent=extent_n if 'extent_m' not in locals() else extent_m, aspect="auto", 
                cmap=cmap_single, vmin=0, vmax=1
            )

        structure_handles = [
            patches.Patch(facecolor="green", alpha=alpha_val, label="Full Extent"),
        ]
        if show_box:
            structure_handles.append(
                patches.Patch(edgecolor="crimson", facecolor="none", hatch="///", label="Old Limits", linewidth=2.0)
            )

        def latex_float(f):
            float_str = "{0:.0e}".format(f)
            base, exponent = float_str.split("e")
            exponent = int(exponent)
            if float(base) == 1.0:
                return rf"$\epsilon = 10^{{{exponent}}}$"
            return rf"$\epsilon = {base} \times 10^{{{exponent}}}$"

        threshold_handles = [
            patches.Patch(facecolor=colors[i], label=latex_float(th))
            for i, th in enumerate(thresholds)
        ]

        legend_location = {ax1: "lower right", ax2: "lower right"}
        for ax in [ax1, ax2]:
            if ax == ax1:
                leg1 = ax.legend(handles=structure_handles, loc="lower left", title="Modal Extent")
                ax.add_artist(leg1)
                ax.legend(handles=threshold_handles, loc=legend_location[ax], title=thresholds_arr_label, ncol=2, fontsize=8)
            else:
                leg1 = ax.legend(handles=structure_handles, loc="upper left", title="Modal Extent")
                ax.add_artist(leg1)
                ax.legend(handles=threshold_handles, loc=legend_location[ax], title=thresholds_arr_label, ncol=2, fontsize=8)                


    if show_box:
        rect_n = patches.Rectangle(
            (0, -max_n_old), max_l_old, 2 * max_n_old, 
            fill=False, edgecolor="crimson", 
            linewidth=2.0, linestyle="-", hatch="///", zorder=5
        )
        ax1.add_patch(rect_n)

    ax1.set_xlabel(r"$l$")
    ax1.set_ylabel(r"$n$")
    ax2.set_xlabel(r"$l$")
    ax2.set_ylabel(r"$m$")

    ax1.set_title(r"Mode Selection in $(l, n)$ Space", pad=12)
    ax2.set_title(r"Mode Selection in $(l, m)$ Space", pad=12)

    if title_str:
        fig.suptitle(title_str, fontsize=14, fontweight='bold', y=1.02)

    l_ticks = np.arange(l_min, l_max + 1)
    if len(l_ticks) > 15: l_ticks = l_ticks[::len(l_ticks) // 15]
    
    n_ticks = np.arange(n_min, n_max + 1)
    if len(n_ticks) > 15: n_ticks = n_ticks[::len(n_ticks) // 15]

    m_ticks = np.arange(m_min, m_max + 1)
    if len(m_ticks) > 15: m_ticks = m_ticks[::len(m_ticks) // 15]

    ax1.set_xticks(l_ticks)
    ax1.set_yticks(n_ticks)
    ax1.set_xlim(extent_l)
    ax1.set_ylim(n_min - 0.5, n_max + 0.5)
    ax1.grid(False)

    ax2.set_xticks(l_ticks)
    ax2.set_yticks(m_ticks)
    ax2.set_xlim(extent_l)
    ax2.set_ylim(m_min - 0.5, m_max + 0.5)
    ax2.grid(False)

    if savefig:
        plt.savefig(save_file_location, dpi=300, bbox_inches="tight") 

    # Return the figure object directly to the caller
    return fig


### Plot selected modes, only a single array of mode values [l,m,k,n], not a multidimensional boolean 
#   array over thresholds, over full range of existing modes with extended subplot panels.
def plot_extended_mode_map(
    full_modes,
    selected_modes=None,
    extended_modes=None,
    max_delta=4,
    figsize=(12, 15),
    super_title="",
    xlim=None, 
    ylim=None,
):
    full_modes = np.asarray(full_modes)
    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError("full_modes must be a 2D array with shape (N, 4)")

    if selected_modes is not None and len(selected_modes) > 0:
        selected_modes = np.asarray(selected_modes)
        if selected_modes.ndim != 2 or selected_modes.shape[1] != 4:
            raise ValueError(
                "selected_modes must be a 2D array with shape (M, 4)"
            )
    else:
        selected_modes = np.empty((0, 4), dtype=int)

    if extended_modes is not None and len(extended_modes) > 0:
        extended_modes = np.asarray(extended_modes)
        if extended_modes.ndim != 2 or extended_modes.shape[1] != 4:
            raise ValueError(
                "extended_modes must be a 2D array with shape (K, 4)"
            )
    else:
        extended_modes = full_modes.copy()

    # Determine universal bounding limits across ALL modes
    all_modes_list = [full_modes, extended_modes]
    if selected_modes.size:
        all_modes_list.append(selected_modes)
    all_modes = np.vstack(all_modes_list)

    l_vals = full_modes[:, 0].astype(int)
    m_vals = full_modes[:, 1].astype(int)
    k_vals = full_modes[:, 2].astype(int)
    n_vals = full_modes[:, 3].astype(int)

    ext_l_vals = extended_modes[:, 0].astype(int)
    ext_m_vals = extended_modes[:, 1].astype(int)
    ext_k_vals = extended_modes[:, 2].astype(int)
    ext_n_vals = extended_modes[:, 3].astype(int)

    l_min, l_max = int(all_modes[:, 0].min()), int(all_modes[:, 0].max())
    m_min, m_max = int(all_modes[:, 1].min()), int(all_modes[:, 1].max())
    n_min, n_max = int(all_modes[:, 3].min()), int(all_modes[:, 3].max())

    def make_count_grid(x_vals, y_vals, x_min, x_max, y_min, y_max):
        """Computes mode counts per cell to preserve submode density across k."""
        grid = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=float)
        if x_vals.size > 0:
            x = x_vals.astype(int) - x_min
            y = y_vals.astype(int) - y_min
            np.add.at(grid, (y, x), 1)
        return grid

    def plot_mask(ax, full_grid, sel_grid, ext_grid, 
                  x_min, x_max, y_min, y_max,
                  xlabel, ylabel, title,
                  xlim=None, ylim=None,
                  ):
        extent = [x_min - 0.5, x_max + 0.5, y_min - 0.5, y_max + 0.5]

        # 1. Plot baseline reference modes in a solid, opaque dark grey
        full_mask = np.ma.masked_where(full_grid == 0, full_grid > 0)
        solid_grey = mcolors.ListedColormap(["#666666"])
        ax.imshow(
            full_mask,
            origin="lower",
            cmap=solid_grey,
            interpolation="none",
            extent=extent,
            aspect="auto",
            alpha=1.0,
        )

        # 2. Plot selected modes overlay in vibrant red/orange
        if sel_grid is not None and np.any(sel_grid > 0):
            sel_mask = np.ma.masked_where(sel_grid == 0, sel_grid)
            ax.imshow(
                sel_mask,
                origin="lower",
                cmap="Reds",
                interpolation="none",
                extent=extent,
                aspect="auto",
                alpha=0.85,
                vmin=0,
                vmax=np.max(sel_grid),
            )

        # 3. Plot extended modes hatching in the region not occupied by full_modes or selected_modes
        if ext_grid is not None and np.any(ext_grid > 0):
            ext_only_grid = (ext_grid > 0) & (full_grid == 0)
            if np.any(ext_only_grid):
                x_coords = np.arange(x_min, x_max + 1)
                y_coords = np.arange(y_min, y_max + 1)
                ax.contourf(
                    x_coords,
                    y_coords,
                    ext_only_grid.astype(int),
                    levels=[0.5, 1.5],
                    hatches=["xxx"], #['xx'], #['//'],
                    colors='none',
                    extend='neither',
                    zorder=2.5,
                )

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        # Smart tick placement
        if xlim is not None and ylim is not None:
            ax.set_xlim(xlim[0] - 0.5, xlim[1] + 0.5)
            ax.set_ylim(ylim[0] - 0.5, ylim[1] + 0.5)
            x_ticks = np.arange(xlim[0], xlim[1] + 1)
            y_ticks = np.arange(ylim[0], ylim[1] + 1)
        else:
            ax.set_xlim(x_min - 0.5, x_max + 0.5)
            ax.set_ylim(y_min - 0.5, y_max + 0.5)
            x_ticks = np.arange(x_min, x_max + 1)
            y_ticks = np.arange(y_min, y_max + 1)
        if len(x_ticks) > 20:
            x_ticks = x_ticks[:: max(1, len(x_ticks) // 20)]
        if len(y_ticks) > 20:
            y_ticks = y_ticks[:: max(1, len(y_ticks) // 20)]
        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)

        ax.grid(True, ls=":", alpha=0.3)

    # Dynamic subplot grid allocation based on max_delta
    total_plots = 1 + (max_delta + 1)
    n_cols = 2
    n_rows = int(np.ceil(total_plots / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, constrained_layout=True)
    axes = axes.flatten()

    # 1. Plot overall (l, m) space
    full_lm = make_count_grid(l_vals, m_vals, l_min, l_max, m_min, m_max)
    sel_lm = None
    if selected_modes.size:
        sel_lm = make_count_grid(
            selected_modes[:, 0],
            selected_modes[:, 1],
            l_min, l_max, m_min, m_max,
        )
    ext_lm = make_count_grid(ext_l_vals, ext_m_vals, l_min, l_max, m_min, m_max)

    plot_mask(axes[0], full_lm, sel_lm, ext_lm,
              l_min, l_max, m_min, m_max, 
              xlabel="$l$", ylabel="$m$",
              title="Existing modes in $(l, m)$ space",
              )

    # 2. Plot (l, n) slices for l - |m| = cond
    for idx, cond in enumerate(range(0, max_delta + 1), start=1):
        ax = axes[idx]

        full_sel = (l_vals - np.abs(m_vals)) == cond
        full_ln = make_count_grid(l_vals[full_sel], n_vals[full_sel], l_min, l_max, n_min, n_max)

        sel_ln = None
        if selected_modes.size:
            sel_l = selected_modes[:, 0].astype(int)
            sel_m = selected_modes[:, 1].astype(int)
            sel_n = selected_modes[:, 3].astype(int)
            sel_cond = (sel_l - np.abs(sel_m)) == cond
            sel_ln = make_count_grid(
                sel_l[sel_cond], sel_n[sel_cond], l_min, l_max, n_min, n_max
            )

        ext_sel = (ext_l_vals - np.abs(ext_m_vals)) == cond
        ext_ln = make_count_grid(ext_l_vals[ext_sel], ext_n_vals[ext_sel], l_min, l_max, n_min, n_max)

        plot_mask(
            ax, full_ln, sel_ln, ext_ln,
            l_min, l_max, n_min, n_max,
            xlabel="$l$", ylabel="$n$",
            title=f"Existing modes in $(l, n)$ for $l - |m| = {cond}$",
            xlim=xlim, ylim=ylim,
        )

    # Turn off unused subplots if total_plots < len(axes)
    for unused_ax in axes[total_plots:]:
        unused_ax.axis("off")

    fig.suptitle(super_title, fontsize=14)
    plt.show()





### Plot a condensed grid of a single array of modes of form [l,m,k,n], not 
#   a multidimensional boolean array over thresholds, 
#   showing the depth of n-modes and l-abs(m) values as the heatmap colour. 
def plot_lmn_summary_panel(
    full_modes,
    selected_modes=None,
    extended_modes=None,
    figsize=(13.5, 5.5),
    super_title="",
    cmap_lm="Reds",
    cmap_ln="YlOrRd",
    save_figure=True,
    save_filename="containment_modes.pdf",
    show=True,
):
    full_modes = np.asarray(full_modes)
    if full_modes.ndim != 2 or full_modes.shape[1] != 4:
        raise ValueError("full_modes must be a 2D array with shape (N, 4)")

    if selected_modes is not None and len(selected_modes) > 0:
        selected_modes = np.asarray(selected_modes)
        if selected_modes.ndim != 2 or selected_modes.shape[1] != 4:
            raise ValueError(
                "selected_modes must be a 2D array with shape (M, 4)"
            )
    else:
        selected_modes = np.empty((0, 4), dtype=int)

    if extended_modes is not None and len(extended_modes) > 0:
        extended_modes = np.asarray(extended_modes)
        if extended_modes.ndim != 2 or extended_modes.shape[1] != 4:
            raise ValueError(
                "extended_modes must be a 2D array with shape (K, 4)"
            )
    else:
        extended_modes = full_modes.copy()

    # Determine universal bounding limits across ALL modes
    all_modes_list = [full_modes, extended_modes]
    if selected_modes.size:
        all_modes_list.append(selected_modes)
    all_modes = np.vstack(all_modes_list)

    l_vals_full = full_modes[:, 0].astype(int)
    m_vals_full = full_modes[:, 1].astype(int)
    n_vals_full = full_modes[:, 3].astype(int)

    l_vals_ext = extended_modes[:, 0].astype(int)
    m_vals_ext = extended_modes[:, 1].astype(int)
    n_vals_ext = extended_modes[:, 3].astype(int)

    l_min, l_max = int(all_modes[:, 0].min()), int(all_modes[:, 0].max())
    m_min, m_max = int(all_modes[:, 1].min()), int(all_modes[:, 1].max())
    n_min, n_max = int(all_modes[:, 3].min()), int(all_modes[:, 3].max())

    def make_count_grid(x_vals, y_vals, x_min, x_max, y_min, y_max):
        grid = np.zeros((y_max - y_min + 1, x_max - x_min + 1), dtype=float)
        if x_vals.size > 0:
            x = x_vals.astype(int) - x_min
            y = y_vals.astype(int) - y_min
            np.add.at(grid, (y, x), 1)
        return grid

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=figsize, constrained_layout=True)
    solid_grey = mcolors.ListedColormap(["#666666"])

    # ==========================================
    # First Plot: (l, m) space
    # ==========================================
    extent_lm = [l_min - 0.5, l_max + 0.5, m_min - 0.5, m_max + 0.5]
    full_lm = make_count_grid(l_vals_full, m_vals_full, l_min, l_max, m_min, m_max)
    ext_lm = make_count_grid(l_vals_ext, m_vals_ext, l_min, l_max, m_min, m_max)

    im1 = None
    if selected_modes.size > 0:
        # 1. Baseline reference modes in solid grey (#666666)
        full_mask_lm = np.ma.masked_where(full_lm == 0, full_lm > 0)
        ax1.imshow(
            full_mask_lm,
            origin="lower",
            cmap=solid_grey,
            interpolation="none",
            extent=extent_lm,
            aspect="auto",
            alpha=1.0,
        )

        # 2. Overlay selected modes in Reds (or cmap_lm)
        sel_lm = make_count_grid(
            selected_modes[:, 0],
            selected_modes[:, 1],
            l_min,
            l_max,
            m_min,
            m_max,
        )
        if np.any(sel_lm > 0):
            sel_mask_lm = np.ma.masked_where(sel_lm == 0, sel_lm)
            vmax_lm = max(1, int(np.max(sel_lm)))
            im1 = ax1.imshow(
                sel_mask_lm,
                origin="lower",
                cmap=cmap_lm if cmap_lm else "Reds",
                interpolation="none",
                extent=extent_lm,
                aspect="auto",
                alpha=0.85,
                vmin=1,
                vmax=vmax_lm,
            )
    else:
        # No selected modes provided: full_modes takes on the mode density color scheme
        full_mask_lm = np.ma.masked_where(full_lm == 0, full_lm)
        vmax_lm = max(1, int(np.max(full_lm)))
        im1 = ax1.imshow(
            full_mask_lm,
            origin="lower",
            cmap=cmap_lm if cmap_lm else "Reds",
            interpolation="none",
            extent=extent_lm,
            aspect="auto",
            alpha=0.9,
            vmin=1,
            vmax=vmax_lm,
        )

    # 3. Overlay extended modes cross-hatching ('xx') in regions not in full_modes
    ext_only_lm = (ext_lm > 0) & (full_lm == 0)
    if np.any(ext_only_lm):
        x_coords_lm = np.arange(l_min, l_max + 1)
        y_coords_lm = np.arange(m_min, m_max + 1)
        ax1.contourf(
            x_coords_lm,
            y_coords_lm,
            ext_only_lm.astype(int),
            levels=[0.5, 1.5],
            hatches=['xxx'],
            colors='none',
            extend='neither',
            zorder=2.5,
        )

    # Colorbar for Plot 1
    if im1 is not None:
        cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.85, pad=0.03)
        cbar1.set_label(r"Number of $n$ modes")
        if vmax_lm <= 10:
            cbar1.set_ticks(np.arange(1, vmax_lm + 1))

    ax1.set_xlabel("$l$")
    ax1.set_ylabel("$m$")
    #ax1.set_title("Modes in $(l, m)$ space")

    x_ticks_lm = np.arange(l_min, l_max + 1)
    y_ticks_lm = np.arange(m_min, m_max + 1)
    if len(x_ticks_lm) > 20:
        x_ticks_lm = x_ticks_lm[:: max(1, len(x_ticks_lm) // 20)]
    if len(y_ticks_lm) > 20:
        y_ticks_lm = y_ticks_lm[:: max(1, len(y_ticks_lm) // 20)]

    ax1.set_xticks(x_ticks_lm)
    ax1.set_yticks(y_ticks_lm)
    ax1.set_xlim(l_min - 0.5, l_max + 0.5)
    ax1.set_ylim(m_min - 0.5, m_max + 0.5)
    ax1.grid(True, ls=":", alpha=0.75)

    # ==========================================
    # Second Plot: (l, n) space
    # ==========================================
    extent_ln = [l_min - 0.5, l_max + 0.5, n_min - 0.5, n_max + 0.5]
    full_ln_baseline = make_count_grid(l_vals_full, n_vals_full, l_min, l_max, n_min, n_max)
    ext_ln_baseline = make_count_grid(l_vals_ext, n_vals_ext, l_min, l_max, n_min, n_max)

    max_delta_grid = np.full((n_max - n_min + 1, l_max - l_min + 1), np.nan, dtype=float)

    if selected_modes.size > 0:
        # 1. Baseline existing modes in solid grey
        full_mask_ln = np.ma.masked_where(full_ln_baseline == 0, full_ln_baseline > 0)
        ax2.imshow(
            full_mask_ln,
            origin="lower",
            cmap=solid_grey,
            interpolation="none",
            extent=extent_ln,
            aspect="auto",
            alpha=1.0,
        )

        sel_l = selected_modes[:, 0].astype(int)
        sel_m = selected_modes[:, 1].astype(int)
        sel_n = selected_modes[:, 3].astype(int)
        sel_delta = sel_l - np.abs(sel_m)

        unique_ln, inv_idx = np.unique(
            np.column_stack([sel_l, sel_n]), axis=0, return_inverse=True
        )

        for i, (l_val, n_val) in enumerate(unique_ln):
            max_delta = np.max(sel_delta[inv_idx == i])
            r_idx, c_idx = n_val - n_min, l_val - l_min
            max_delta_grid[r_idx, c_idx] = max_delta
    else:
        # No selected modes provided: use full_modes to compute max containment depth ($l - |m|$)
        full_l = full_modes[:, 0].astype(int)
        full_m = full_modes[:, 1].astype(int)
        full_n = full_modes[:, 3].astype(int)
        full_delta = full_l - np.abs(full_m)

        unique_ln, inv_idx = np.unique(
            np.column_stack([full_l, full_n]), axis=0, return_inverse=True
        )

        for i, (l_val, n_val) in enumerate(unique_ln):
            max_delta = np.max(full_delta[inv_idx == i])
            r_idx, c_idx = n_val - n_min, l_val - l_min
            max_delta_grid[r_idx, c_idx] = max_delta

    # 2. Overlay max l - |m| with a discrete colormap (one colour per integer depth present)
    im2 = None
    if not np.all(np.isnan(max_delta_grid)):
        min_delta_val = int(np.nanmin(max_delta_grid))
        max_delta_val = int(np.nanmax(max_delta_grid))
        delta_levels = np.arange(min_delta_val, max_delta_val + 1)
        cmap_ln_discrete = plt.get_cmap(cmap_ln if cmap_ln else "YlOrRd", len(delta_levels))
        norm_ln = mcolors.BoundaryNorm(
            np.arange(min_delta_val - 0.5, max_delta_val + 1.5, 1), cmap_ln_discrete.N
        )
        active_mask = np.ma.masked_invalid(max_delta_grid)
        im2 = ax2.imshow(
            active_mask,
            origin="lower",
            cmap=cmap_ln_discrete,
            norm=norm_ln,
            interpolation="none",
            extent=extent_ln,
            aspect="auto",
            alpha=0.9,
        )
        cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.85, pad=0.03, ticks=delta_levels)
        cbar2.set_label(r"$l-\vert m \vert$")

    # 3. Overlay extended modes cross-hatching ('xx') in regions not in full_modes
    ext_only_ln = (ext_ln_baseline > 0) & (full_ln_baseline == 0)
    if np.any(ext_only_ln):
        x_coords_ln = np.arange(l_min, l_max + 1)
        y_coords_ln = np.arange(n_min, n_max + 1)
        ax2.contourf(
            x_coords_ln,
            y_coords_ln,
            ext_only_ln.astype(int),
            levels=[0.5, 1.5],
            hatches=['xxx'],
            colors='none',
            extend='neither',
            zorder=2.5,
        )

    ax2.set_xlabel("$l$")
    ax2.set_ylabel("$n$")
    #ax2.set_title("Max $(l - |m|)$ containment depth in $(l, n)$ space")
    #ax2.set_title("Containment depth in $(l, n)$ space")

    x_ticks_ln = np.arange(l_min, l_max + 1)
    y_ticks_ln = np.arange(n_min, n_max + 1)
    if len(x_ticks_ln) > 20:
        x_ticks_ln = x_ticks_ln[:: max(1, len(x_ticks_ln) // 20)]
    if len(y_ticks_ln) > 20:
        y_ticks_ln = y_ticks_ln[:: max(1, len(y_ticks_ln) // 20)]

    ax2.set_xticks(x_ticks_ln)
    ax2.set_yticks(y_ticks_ln)
    ax2.set_xlim(l_min - 0.5, l_max + 0.5)
    ax2.set_ylim(n_min - 0.5, n_max + 0.5)
    ax2.grid(True, ls=":", alpha=0.75)

    if super_title:
        fig.suptitle(super_title)

    if save_figure == True:
        plt.savefig(
            save_filename, #"containment_modes.pdf" / png
            dpi=300, 
            bbox_inches="tight"
            )        

    if show:
        plt.show()
    return fig, (ax1, ax2)