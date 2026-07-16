import matplotlib.pyplot as plt
import numpy as np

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
    plt.show()