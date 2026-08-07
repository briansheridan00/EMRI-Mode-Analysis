import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as patches
from matplotlib.colors import ListedColormap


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

        legend_location = {ax1: "upper left", ax2: "lower right"}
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