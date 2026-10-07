import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap
import matplotlib.colors as mcolors


### Plot geenrated parameter sample points. 
def plot_parameter_grid(
    samples, 
    parameter_labels=None, 
    max_cols=3, 
    figsize_scalar=(5, 4), 
    scatter_kwargs=None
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

    # The first column is our independent variable (X)
    x_data = samples[:, 0]
    x_label = parameter_labels[0]

    # The rest of the columns are dependent variables (Y)
    y_data_matrix = samples[:, 1:]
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
    max_delta=4,
    figsize=(12, 15),
    super_title="",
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

    # Determine universal bounding limits across ALL modes
    all_modes = (
        np.vstack([full_modes, selected_modes])
        if selected_modes.size
        else full_modes
    )

    l_vals = full_modes[:, 0].astype(int)
    m_vals = full_modes[:, 1].astype(int)
    k_vals = full_modes[:, 2].astype(int)
    n_vals = full_modes[:, 3].astype(int)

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

    def plot_mask(ax, full_grid, sel_grid, 
                  x_min, x_max, y_min, y_max,
                  xlabel, ylabel, title,
                  ):
        extent = [x_min - 0.5, x_max + 0.5, y_min - 0.5, y_max + 0.5]

        # Plot baseline reference modes in a solid, opaque dark grey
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

        # Plot selected modes overlay in vibrant red/orange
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

        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.set_title(title)

        # Smart tick placement
        x_ticks = np.arange(x_min, x_max + 1)
        y_ticks = np.arange(y_min, y_max + 1)
        if len(x_ticks) > 20:
            x_ticks = x_ticks[:: max(1, len(x_ticks) // 20)]
        if len(y_ticks) > 20:
            y_ticks = y_ticks[:: max(1, len(y_ticks) // 20)]

        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)
        ax.set_xlim(x_min - 0.5, x_max + 0.5)
        ax.set_ylim(y_min - 0.5, y_max + 0.5)
        ax.grid(True, ls=":", alpha=0.3)

    # Dynamic subplot grid allocation based on max_delta
    total_plots = 1 + (max_delta + 1)
    n_cols = 2
    n_rows = int(np.ceil(total_plots / n_cols))

    fig, axes = plt.subplots( n_rows, n_cols, figsize=figsize, constrained_layout=True )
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

    plot_mask(axes[0], full_lm, sel_lm,
              l_min, l_max, m_min, m_max, 
              xlabel="$l$", ylabel="$m$",
              title="Existing modes in $(l, m)$ space",
              )

    # 2. Plot (l, n) slices for l - |m| = cond
    for idx, cond in enumerate(range(0, max_delta + 1), start=1):
        ax = axes[idx]

        full_sel = (l_vals - np.abs(m_vals)) == cond
        full_ln = make_count_grid( l_vals[full_sel], n_vals[full_sel], l_min, l_max, n_min, n_max )

        sel_ln = None
        if selected_modes.size:
            sel_l = selected_modes[:, 0].astype(int)
            sel_m = selected_modes[:, 1].astype(int)
            sel_n = selected_modes[:, 3].astype(int)
            sel_cond = (sel_l - np.abs(sel_m)) == cond
            sel_ln = make_count_grid(
                sel_l[sel_cond], sel_n[sel_cond], l_min, l_max, n_min, n_max
            )

        plot_mask( ax, full_ln, sel_ln,
            l_min, l_max, n_min, n_max,
            xlabel="$l$", ylabel="$n$",
            title=f"Existing modes in $(l, n)$ for $l - |m| = {cond}$",
        )

    # Turn off unused subplots if total_plots < len(axes)
    for unused_ax in axes[total_plots:]:
        unused_ax.axis("off")

    # Verification to inspect the n=0 gap at l=2, m=0
    #axes[3].set_ylim(-5, 5)  # Zooms in around n=0 for l - |m| = 2

    fig.suptitle(super_title, fontsize=14)
    plt.show()



### Plot a condensed 1x2 heatmap grid of a single array of modes of form [l,m,k,n], not 
#   a multidimensional boolean array over thresholds, 
#   showing the depth of n-modes and l-abs(m) values as the heatmap colour. 
def plot_lmn_summary_panel(
    full_modes,
    selected_modes=None,
    figsize=(13.5, 5.5),
    super_title="",
    cmap_lm="Reds",
    cmap_ln="YlOrRd",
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

    # Determine universal bounding limits across ALL modes
    all_modes = (
        np.vstack([full_modes, selected_modes])
        if selected_modes.size
        else full_modes
    )

    l_vals_full = full_modes[:, 0].astype(int)
    m_vals_full = full_modes[:, 1].astype(int)
    n_vals_full = full_modes[:, 3].astype(int)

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

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, constrained_layout=True)

    # First Plot: (l, m) space
    extent_lm = [l_min - 0.5, l_max + 0.5, m_min - 0.5, m_max + 0.5]
    full_lm = make_count_grid(l_vals_full, m_vals_full, l_min, l_max, m_min, m_max)

    # Baseline reference modes in solid grey (#666666)
    full_mask_lm = np.ma.masked_where(full_lm == 0, full_lm > 0)
    solid_grey = mcolors.ListedColormap(["#666666"])
    ax1.imshow(
        full_mask_lm,
        origin="lower",
        cmap=solid_grey,
        interpolation="none",
        extent=extent_lm,
        aspect="auto",
        alpha=1.0,
    )

    # Overlay selected modes in Reds
    im1 = None
    if selected_modes.size:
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

    # Colorbar for Plot 1
    if im1 is not None:
        cbar1 = fig.colorbar(im1, ax=ax1, shrink=0.85, pad=0.03)
        cbar1.set_label("Selected mode density")#, fontsize=11)
        if vmax_lm <= 10:
            cbar1.set_ticks(np.arange(1, vmax_lm + 1))
    else:
        norm_cat = mcolors.BoundaryNorm([0, 0.5, 1], solid_grey.N)
        sm1 = plt.cm.ScalarMappable(cmap=solid_grey, norm=norm_cat)
        sm1.set_array([])
        cbar1 = fig.colorbar(sm1, ax=ax1, shrink=0.85, pad=0.03, ticks=[0.25])
        cbar1.ax.set_yticklabels(["Unselected"])

    ax1.set_xlabel("$l$")#, fontsize=12)
    ax1.set_ylabel("$m$")#, fontsize=12)
    ax1.set_title("Modes in $(l, m)$ space")#, fontsize=13)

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
    ax1.grid(True, ls=":", alpha=0.3)

    
    # Second Plot: (l, n) space
    extent_ln = [l_min - 0.5, l_max + 0.5, n_min - 0.5, n_max + 0.5]

    # Baseline existing modes in solid grey
    full_ln_baseline = make_count_grid(l_vals_full, n_vals_full, l_min, l_max, n_min, n_max)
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

    # Initialize grid with NaN so unselected modes defer to grey baseline
    max_delta_grid = np.full((n_max - n_min + 1, l_max - l_min + 1), np.nan, dtype=float)

    if selected_modes.size > 0:
        sel_l = selected_modes[:, 0].astype(int)
        sel_m = selected_modes[:, 1].astype(int)
        sel_n = selected_modes[:, 3].astype(int)
        sel_delta = sel_l - np.abs(sel_m)

        # Iterate over unique (l, n) modes present in selected_modes
        unique_ln, inv_idx = np.unique(
            np.column_stack([sel_l, sel_n]), axis=0, return_inverse=True
        )

        for i, (l_val, n_val) in enumerate(unique_ln):
            max_delta = np.max(sel_delta[inv_idx == i])
            r_idx, c_idx = n_val - n_min, l_val - l_min
            max_delta_grid[r_idx, c_idx] = max_delta

    # Overlay max l - |m| colormap starting at vmin=0
    if not np.all(np.isnan(max_delta_grid)):
        max_delta_val = int(np.nanmax(max_delta_grid))
        active_mask = np.ma.masked_invalid(max_delta_grid)
        im2 = ax2.imshow(
            active_mask,
            origin="lower",
            cmap=cmap_ln if cmap_ln else "YlOrRd",
            interpolation="none",
            extent=extent_ln,
            aspect="auto",
            alpha=0.9,
            vmin=0,
            vmax=max_delta_val,
        )
        cbar2 = fig.colorbar(im2, ax=ax2, shrink=0.85, pad=0.03)
        cbar2.set_label(r"Max containment depth ($l - |m|$)")#, fontsize=11)
        if max_delta_val <= 10:
            cbar2.set_ticks(np.arange(0, max_delta_val + 1))
    else:
        norm_cat = mcolors.BoundaryNorm([0, 0.5, 1], solid_grey.N)
        sm2 = plt.cm.ScalarMappable(cmap=solid_grey, norm=norm_cat)
        sm2.set_array([])
        cbar2 = fig.colorbar(sm2, ax=ax2, shrink=0.85, pad=0.03, ticks=[0.25])
        cbar2.ax.set_yticklabels(["Unselected"])

    ax2.set_xlabel("$l$")#, fontsize=12)
    ax2.set_ylabel("$n$")#, fontsize=12)
    ax2.set_title("Max $(l - |m|)$ containment depth in $(l, n)$ space")#, fontsize=13)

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
    ax2.grid(True, ls=":", alpha=0.3)

    if super_title:
        fig.suptitle(super_title)#, fontsize=14)

    plt.show()    